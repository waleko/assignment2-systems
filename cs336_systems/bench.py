import json
import logging
import os
import sys
from pathlib import Path

import hydra
import numpy as np
import torch
import torch.cuda.nvtx as nvtx
import torch.distributed as dist
import torch.multiprocessing as mp
from hydra.core.hydra_config import HydraConfig

import cs336_basics.model
from cs336_basics.optimizer import AdamW
from cs336_systems.model import annotated_scaled_dot_product_attention
scaled_dot_product_attention = cs336_basics.model.scaled_dot_product_attention
# cs336_basics.model.scaled_dot_product_attention = annotated_scaled_dot_product_attention  # noqa

log = logging.getLogger(__name__)

device = "cuda"

def init_model(model, batch_size, do_fuse=False, wrapper=None, optimizer=None):
    model = model.to(device)
    batch = torch.randint(0, model.token_embeddings.weight.shape[0], (batch_size, model.context_length)).to(device)
    if do_fuse:
        model = torch.compile(model, fullgraph=True)
    if wrapper is not None:
        model = wrapper(model)
    if optimizer is None:
        optimizer = AdamW
    opt = optimizer(model.parameters())
    return {
        "model": model,
        "batch": batch,
        "opt": opt,
    }

def init_attention(batch_size, d_model, seq_len, do_fuse=False):
    attention = scaled_dot_product_attention
    if do_fuse:
        attention = torch.compile(attention, fullgraph=True)
    Q, K, V = [torch.randn(batch_size, seq_len, d_model, device=device, requires_grad=True) for _ in range(3)]
    return {
        "attention": attention,
        "tensors": (Q, K, V),
    }


def setup(rank, world_size, port):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world_size, device_id=torch.device("cuda", rank))


def bench_fn(name, fn, inputs, cfg, out_dir, rank, distributed):
    timings = []
    oom = False
    peak_allocated = 0
    torch.cuda.reset_peak_memory_stats()
    try:
        for _ in range(cfg.warmup):
            fn(**inputs)

        torch.cuda.memory._record_memory_history(max_entries=1000000)
        with nvtx.range("measure"):
            for _ in range(cfg.steps):
                if distributed:
                    dist.barrier()
                timings.append(fn(**inputs))
        suffix = f"_rank{rank}" if distributed else ""
        torch.cuda.memory._dump_snapshot(str(out_dir / f"{name}{suffix}_snapshot.pickle"))
    except torch.cuda.OutOfMemoryError:
        oom = True
    finally:
        peak_allocated = torch.cuda.max_memory_allocated()
        torch.cuda.memory._record_memory_history(enabled=None)
        torch.cuda.empty_cache()

    return {"timings": timings, "oom": oom, "peak_allocated": peak_allocated}


def summarize(name, per_rank, cfg):
    peak_allocated = max(r["peak_allocated"] for r in per_rank)
    peak_mib = peak_allocated / 1024**2
    if any(r["oom"] for r in per_rank):
        log.warning("%s OOM (peak allocated %.1f MiB)", name, peak_mib)
        print(f"{name} = OOM (peak {peak_mib:.1f} MiB)", file=sys.stderr)
        return {
            "oom": True,
            "peak_allocated": peak_allocated,
            "per_rank_oom": [r["oom"] for r in per_rank],
        }

    # each step is as slow as its slowest rank
    timings = np.max([r["timings"] for r in per_rank], axis=0)
    display = f"{np.mean(timings):.2e}+-{np.std(timings):.2e}"
    log.info("%s = %s (peak allocated %.1f MiB)", name, display, peak_mib)
    print(f"{name} = {display} (peak {peak_mib:.1f} MiB)", file=sys.stderr)
    return {
        "mean": np.mean(timings).item(),
        "std": np.std(timings).item(),
        "display": display,
        "n": cfg.steps,
        "warmup": cfg.warmup,
        "peak_allocated": peak_allocated,
        "world_size": len(per_rank),
        "per_rank_mean": [float(np.mean(r["timings"])) for r in per_rank],
        "per_rank_peak_allocated": [r["peak_allocated"] for r in per_rank],
    }


def run(rank, cfg, out_dir):
    world_size = int(cfg.world_size)
    distributed = world_size > 1
    if distributed:
        setup(rank, world_size, cfg.get("master_port", 29500))

    out_dir = Path(out_dir)
    inputs = hydra.utils.instantiate(cfg.init)

    res = {}
    for name, fn_loc in cfg.funcs.items():
        fn = hydra.utils.get_method(fn_loc)
        stats = bench_fn(name, fn, inputs, cfg, out_dir, rank, distributed)

        if distributed:
            per_rank = [None] * world_size if rank == 0 else None
            dist.gather_object(stats, per_rank, dst=0)
            dist.barrier()
        else:
            per_rank = [stats]

        if rank == 0:
            res[name] = summarize(name, per_rank, cfg)

    if rank == 0:
        payload = {
            "timings": res,
        }
        (out_dir / "results.json").write_text(json.dumps(payload, indent=2))
        print(res)

    if distributed:
        dist.destroy_process_group()


@hydra.main("conf", "base")
def main(cfg):
    out_dir = HydraConfig.get().runtime.output_dir
    world_size = int(cfg.world_size)
    if world_size == 1:
        run(0, cfg, out_dir)
    else:
        mp.spawn(fn=run, args=(cfg, out_dir), nprocs=world_size, join=True)

if __name__ == "__main__":
    main()
