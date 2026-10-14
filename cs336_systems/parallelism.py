from PIL.features import modules
import torch
import torch.distributed as dist
import torch.nn as nn

import typing

import cs336_basics.model

class DDP(nn.Module):
    def __init__(self, module: nn.Module):
        super().__init__()
        
        self.module = module
        futures = []
        for param in self.module.parameters():
            # sync weights from master
            with torch.no_grad():
                futures.append(dist.broadcast(param, src=0, async_op=True))
            # register backward hooks for grad reduction
            if param.requires_grad:
                param.register_post_accumulate_grad_hook(self._sync_grad)
        
        # finish master weights sync
        for future in futures:
            future.wait()
            
        self.grad_futures = []
        self.world_size = dist.get_world_size()
    
    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)
    
    def _sync_grad(self, param: torch.Tensor):
        self.grad_futures.append((param, dist.all_reduce(param.grad, async_op=True)))

    def finish_gradient_synchronization(self):
        for param, future in self.grad_futures:
            future.wait()
            param.grad /= self.world_size
        self.grad_futures.clear()


class DDPBucketed(DDP):
    def __init__(self, module: nn.Module, bucket_bytes: int = 100_000_000):
        super().__init__(module)
        
        # bucketing (reverse)
        params = [p for p in module.parameters() if p.requires_grad]
        buckets, cur, nbytes = [], [], 0
        for p in reversed(params):
            cur.append(p)
            nbytes += p.nbytes
            if nbytes >= bucket_bytes:
                buckets.append([0, cur])
                cur, nbytes = [], 0
        if cur:
            buckets.append([0, cur])
        self.buckets = buckets
        self.param_to_bucket = {}
        for i, (_, bucket) in enumerate(self.buckets):
            for p in bucket:
                self.param_to_bucket[p] = i
    
    def _sync_grad(self, param: torch.Tensor):
        # schedule for bucket is ready!
        bucket_idx = self.param_to_bucket[param]
        self.buckets[bucket_idx][0] += 1
        num_ready, bucket = self.buckets[bucket_idx]
        # check if all params are ready
        if num_ready == len(bucket):
            future = dist.all_reduce_coalesced([p.grad for p in bucket], op=dist.ReduceOp.AVG, async_op=True)
            self.grad_futures.append((bucket_idx, future))
    
    def finish_gradient_synchronization(self):
        for bucket_idx, future in self.grad_futures:
            future.wait()
            self.buckets[bucket_idx][0] = 0
        self.grad_futures.clear()

class ShardedOptimizer(torch.optim.Optimizer):
    def __init__(self, params: typing.Sequence[nn.Parameter], optimizer_cls: type[torch.optim.Optimizer], **kwargs):
        self.full_params = []
        self.world_size = dist.get_world_size()
        self.rank = dist.get_rank()
        self.shard_optimizer = optimizer_cls([nn.Parameter(torch.empty([0]))], **kwargs)
        super().__init__(params, kwargs)
        
    
    def step(self, closure = None, **kwargs):
        self.shard_optimizer.step(closure, **kwargs)
        # sync params
        works = []
        for i, p in enumerate(self.full_params):
            work = dist.broadcast(p.detach(), i % self.world_size, async_op=True)
            works.append(work)
        
        for work in works:
            work.wait()
        
    def add_param_group(self, param_group: dict[str, typing.Any]):
        super().add_param_group(param_group)
        
        shard_param_group = param_group.copy()
        shard_param_group["params"] = []
        for param in param_group["params"]:
            counter = len(self.full_params)
            self.full_params.append(param)
            # add to shard every 1/N
            if counter % self.world_size == self.rank:
                shard_param_group["params"].append(param)

        # add to shard optimizer
        self.shard_optimizer.add_param_group(shard_param_group)

shardable_types = cs336_basics.model.Linear | cs336_basics.model.Embedding

class ShardingHelper:
    def __init__(self, module: shardable_types, compute_dtype: torch.dtype | None):
        self.param: nn.Parameter = module.weight
        
        # shard
        self.master_shape = self.param.shape
        t_list: list[torch.Tensor] = list(self.param.data.chunk(dist.get_world_size(), dim=0))
        assert min(t.numel() for t in t_list) == max(t.numel() for t in t_list), "world_size doesn't divide dim=0"
        
        # keep only master shard in the weight, assume broadcast
        self.master_shard = t_list[dist.get_rank()].contiguous()
        self.param.data = self.master_shard
        self.param.grad_dtype = torch.float32
        
        self.grad_buffer = None
        
        self.param.is_sharded = True  # noqa
        
        self.ag_work: dist.Work | None = None
        self.compute_dtype: torch.dtype = compute_dtype or self.master_shard.dtype
        
        # register hooks
        module.register_forward_pre_hook(self.pre_fwd_hook)
        module.register_forward_hook(self.fwd_hook)
        module.register_full_backward_pre_hook(self.pre_bwd_hook)
        self.param.register_post_accumulate_grad_hook(self.post_grad_hook)
    
    def schedule_allgather(self, compute_dtype=None) -> dist.Work:
        if compute_dtype is None:
            compute_dtype = self.compute_dtype
        
        if self.ag_work is None:
            # proceed to gather
            self.param.data = torch.empty(self.master_shape, dtype=compute_dtype, device=self.master_shard.device)
            self.ag_work = dist.all_gather_into_tensor(self.param.data, self.master_shard.to(compute_dtype), async_op=True)
        return self.ag_work
    
    def reshard(self):
        self.param.data = self.master_shard
        self.ag_work = None 
    
    def pre_fwd_hook(self, module, args):
        # all gather
        self.schedule_allgather().wait()
        # TODO: allgather of the next for speed
        # ...
    
    def fwd_hook(self, module, args, output):
        # shard back
        self.reshard()

    def pre_bwd_hook(self, module, grad_out):
        # ag grad and data
        
        # all gather data
        work1 = self.schedule_allgather()
        self.grad_buffer = self.param.grad
        self.param.grad = None
        
        work1.wait()
    
    def post_grad_hook(self, param):
        # shard back
        self.reshard()
        
        rs_result = torch.empty_like(self.master_shard)
        work = dist.reduce_scatter_tensor(rs_result, self.param.grad.to(torch.float32), async_op=True, op=dist.ReduceOp.AVG)
        work.wait()
        
        if self.grad_buffer is not None:
            rs_result += self.grad_buffer
            self.grad_buffer = None
        
        self.param.grad = rs_result


class FSDP(nn.Module):
    
    def __init__(self, module: nn.Module, compute_dtype: torch.dtype | None = None):
        super().__init__()
        
        self.module = module
        self.compute_dtype = compute_dtype
        
        # broadcast
        works = []
        for param in self.module.parameters():
            # sync weights from master
            with torch.no_grad():
                works.append(dist.broadcast(param, src=0, async_op=True))
                # self.module.register_hook
        for future in works:
            future.wait()
            
        # sharding
        works = []
        for submodule in self.module.modules():
            if isinstance(submodule, shardable_types):
                # shard the weight
                submodule.weight.sharder = ShardingHelper(submodule, compute_dtype)
        
        for param in self.module.parameters():
            # register backward hooks for grad reduction
            if param.requires_grad and not getattr(param, 'is_sharded', False):
                param.register_post_accumulate_grad_hook(self._sync_grad)
            
        self.grad_works = []
        self.world_size = dist.get_world_size()
    
    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)
    
    def _sync_grad(self, param: torch.Tensor):
        self.grad_works.append(dist.all_reduce(param.grad, async_op=True, op=dist.ReduceOp.AVG))

    def finish_gradient_synchronization(self):
        for work in self.grad_works:
            work.wait()
        self.grad_works.clear()
    
    def gather_full_params(self):
        res = {}
        for name, param in self.module.named_parameters():
            is_sharded = getattr(param, 'is_sharded', False) 
            if is_sharded:
                param.sharder.schedule_allgather(torch.float32).wait()
            res[name] = param.clone()
            if is_sharded:
                param.sharder.reshard()
            
        return res
