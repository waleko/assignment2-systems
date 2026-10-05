import json
import os
from pathlib import Path

import hydra
import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import timeit
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf

def setup(rank, world_size):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29500"
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world_size)


def allreduce_once(data):
    dist.all_reduce(data, async_op=False)
    torch.cuda.synchronize()


def distributed_demo(rank, cfg):
    world_size = int(cfg["world_size"])
    setup(rank, world_size)

    n = int(cfg["mem"] // 4)
    data = torch.randn(n, dtype=torch.float32, device=f"cuda:{rank}")

    warmup = int(cfg.get("warmup", 10))
    steps = int(cfg.get("steps", 20))
    for _ in range(warmup):
        allreduce_once(data)

    times = []
    for _ in range(steps):
        dist.barrier()
        torch.cuda.synchronize()
        t1 = timeit.default_timer()
        allreduce_once(data)
        t2 = timeit.default_timer()
        times.append(t2 - t1)

    local = float(np.mean(times))
    gathered = [None] * world_size
    dist.all_gather_object(gathered, local)

    if rank == 0:
        res = float(np.max(gathered))
        print(res)
        out = Path(cfg["out_dir"])
        (out / "results.json").write_text(
            json.dumps(
                {
                    "world_size": world_size,
                    "mem": float(cfg["mem"]),
                    "time": res,
                    "per_rank": gathered,
                    "warmup": warmup,
                    "steps": steps,
                },
                indent=2,
            )
        )

    dist.destroy_process_group()


@hydra.main("conf", "ddp_bench")
def main(cfg):
    OmegaConf.set_struct(cfg, False)
    cfg.out_dir = HydraConfig.get().runtime.output_dir
    mp.spawn(fn=distributed_demo, args=(cfg,), nprocs=cfg["world_size"], join=True)

if __name__ == "__main__":
    main()
