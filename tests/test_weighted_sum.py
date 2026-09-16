import math

import pytest
import torch
import triton.testing

from cs336_systems.weighted_sum import golden_weighted_sum, weighted_sum_fast


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="weighted_sum_fast requires CUDA",
)


@pytest.mark.parametrize("shape", [(1, 16), (3, 5, 31), (17, 257)])
def test_weighted_sum_forward_correctness(shape):
    torch.manual_seed(0)
    x = torch.randn(*shape, device="cuda")
    weight = torch.randn(shape[-1], device="cuda")

    actual = weighted_sum_fast(x, weight)
    expected = golden_weighted_sum(x, weight)

    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)


def test_weighted_sum_backward_correctness():
    torch.manual_seed(0)
    x = torch.randn(4, 32, device="cuda", requires_grad=True)
    weight = torch.randn(32, device="cuda", requires_grad=True)
    grad_output = torch.randn(4, device="cuda")

    expected = golden_weighted_sum(x, weight)
    expected.backward(grad_output)
    assert x.grad is not None
    assert weight.grad is not None
    expected_x_grad = x.grad.clone()
    expected_weight_grad = weight.grad.clone()

    x.grad = None
    weight.grad = None
    weighted_sum_fast(x, weight).backward(grad_output)

    torch.testing.assert_close(x.grad, expected_x_grad)
    torch.testing.assert_close(weight.grad, expected_weight_grad)


def test_weighted_sum_forward_speed():
    torch.manual_seed(0)
    x = torch.randn(4096, 4096, device="cuda")
    weight = torch.randn(4096, device="cuda")

    fast_ms = triton.testing.do_bench(lambda: weighted_sum_fast(x, weight))
    torch_ms = triton.testing.do_bench(lambda: golden_weighted_sum(x, weight))

    assert math.isfinite(fast_ms) and fast_ms > 0
    assert math.isfinite(torch_ms) and torch_ms > 0
    print(f"\nweighted_sum_fast: {fast_ms:.3f} ms; torch: {torch_ms:.3f} ms; speedup: {torch_ms / fast_ms:.2f}x")


def test_weighted_sum_backward_speed():
    torch.manual_seed(0)
    x = torch.randn(2048, 2048, device="cuda", requires_grad=True)
    weight = torch.randn(2048, device="cuda", requires_grad=True)
    grad_output = torch.randn(2048, device="cuda")
    fast_output = weighted_sum_fast(x, weight)
    torch_output = golden_weighted_sum(x, weight)

    def backward(output):
        return torch.autograd.grad(output, (x, weight), grad_output, retain_graph=True)

    fast_ms = triton.testing.do_bench(lambda: backward(fast_output))
    torch_ms = triton.testing.do_bench(lambda: backward(torch_output))

    assert math.isfinite(fast_ms) and fast_ms > 0
    assert math.isfinite(torch_ms) and torch_ms > 0
    print(f"\nweighted_sum_fast backward: {fast_ms:.3f} ms; torch: {torch_ms:.3f} ms; speedup: {torch_ms / fast_ms:.2f}x")
