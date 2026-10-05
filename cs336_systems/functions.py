from contextlib import nullcontext
import timeit
import torch

import torch.cuda.nvtx as nvtx

from cs336_basics.nn_utils import cross_entropy

def forward(model, batch, **kwargs):
    t1 = timeit.default_timer()
    with torch.no_grad(), nvtx.range("forward"):
        model.forward(batch)
        torch.cuda.synchronize()
    t2 = timeit.default_timer()
    return t2 - t1
    
def backward(model, batch, opt, **kwargs):
    out = model.forward(batch)
    targets = torch.zeros(batch.shape[0], model.context_length).cuda().long()
    loss = cross_entropy(out, targets)
    
    torch.cuda.synchronize()
    
    with nvtx.range("backward"):
        t1 = timeit.default_timer()
        loss.backward()
        torch.cuda.synchronize()
        t2 = timeit.default_timer()
    opt.zero_grad()
    return t2 - t1

def opt_step(model, batch, opt, **kwargs):
    with nvtx.range("forward"):
        out = model.forward(batch)
    targets = torch.zeros(batch.shape[0], model.context_length).cuda().long()
    with nvtx.range("backward"):
        loss = cross_entropy(out, targets)
        loss.backward()
    
    torch.cuda.synchronize()    
    
    with nvtx.range("opt_step"):
        t1 = timeit.default_timer()
        opt.step()
        torch.cuda.synchronize()
        t2 = timeit.default_timer()
    opt.zero_grad()
    return t2 - t1


def ddp_backward(model, batch, opt, **kwargs):
    out = model.forward(batch)
    targets = torch.zeros_like(batch)
    loss = cross_entropy(out, targets)

    torch.cuda.synchronize()

    with nvtx.range("backward"):
        t1 = timeit.default_timer()
        loss.backward()
        model.finish_gradient_synchronization()
        torch.cuda.synchronize()
        t2 = timeit.default_timer()
    opt.zero_grad()
    return t2 - t1

def ddp_opt_step(model, batch, opt, **kwargs):
    with nvtx.range("forward"):
        out = model.forward(batch)
    targets = torch.zeros_like(batch)
    with nvtx.range("backward"):
        loss = cross_entropy(out, targets)
        loss.backward()
        model.finish_gradient_synchronization()

    torch.cuda.synchronize()

    with nvtx.range("opt_step"):
        t1 = timeit.default_timer()
        opt.step()
        torch.cuda.synchronize()
        t2 = timeit.default_timer()
    opt.zero_grad()
    return t2 - t1


def mixed_forward(model, batch, **kwargs):
    t1 = timeit.default_timer()
    with torch.no_grad(), nvtx.range("mixed_forward"), torch.autocast("cuda", torch.bfloat16):
        model.forward(batch)
        torch.cuda.synchronize()
    t2 = timeit.default_timer()
    return t2 - t1

def mixed_backward(model, batch, opt, **kwargs):
    targets = torch.zeros(batch.shape[0], model.context_length).cuda().long()
    out = model.forward(batch)
    
    with torch.autocast("cuda", torch.bfloat16):
        loss = cross_entropy(out, targets)
        
        torch.cuda.synchronize()
        
        with nvtx.range("mixed_backward"):
            t1 = timeit.default_timer()
            loss.backward()
            torch.cuda.synchronize()
            t2 = timeit.default_timer()
    opt.zero_grad()
    return t2 - t1
    
# attention
def attention_forward(attention, tensors):
    t1 = timeit.default_timer()
    # with nvtx.range("forward"):
    with nullcontext():
        attention(*tensors)
        torch.cuda.synchronize()
    t2 = timeit.default_timer()
    return t2 - t1

def attention_backward(attention, tensors):
    out = attention(*tensors)
    loss = out.sum()
    torch.cuda.synchronize()
    
    with nullcontext():
        t1 = timeit.default_timer()
        loss.backward()
        torch.cuda.synchronize()
        t2 = timeit.default_timer()
        
    for t in tensors:
        t.grad = None
    return t2 - t1
