import torch
from torch import nn


def tag(t, name):
    t._name = name
    return t


def tensor_name(t):
    if getattr(t, "_name", None):
        return t._name
    if isinstance(t, nn.Parameter):
        return "Parameter"
    if t.grad_fn is None:
        return "leaf"
    return type(t.grad_fn).__name__


x = tag(torch.randn((4, 512, 2560), requires_grad=True), "x")


class RMSNorm(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-5,
        device=None,
    ):
        super().__init__()
        self.weight = tag(nn.Parameter(torch.ones(hidden_size, device=device)), "weight")
        self.eps = eps

    def forward(self, x):
        x_sq = tag(x.pow(2), "x.pow(2)")
        mean = tag(x_sq.mean(-1, keepdim=True), "mean")
        rms = tag(torch.rsqrt(mean + self.eps), "rms")
        x_normed = tag(x * rms, "x * rms")
        return tag(self.weight * x_normed, "weight * x")


def pack_hook(t):
    shape, dtype, grad_fn = t.shape, t.dtype, t.grad_fn
    print(f"Saving residual: name={tensor_name(t)!r}, {shape=}, {dtype=}, {grad_fn=}")
    return t


def unpack_hook(t):
    shape, dtype, grad_fn = t.shape, t.dtype, t.grad_fn
    print(f"Loading residual: name={tensor_name(t)!r}, {shape=}, {dtype=}, {grad_fn=}")
    return t


ln = torch.compile(RMSNorm(x.shape[-1]))
with torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook):
    y = ln(x)
y.sum().backward()
