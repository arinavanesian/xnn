"""Recompute blocks form the gradients a backward pass reaches, to second order."""
import torch

from xnn.common.models.recompute import recompute


def _block(seen):
    def fn(x, w):
        seen.append((x.requires_grad, w.requires_grad))
        return torch.sin(x * w) * x
    return fn


def test_a_backward_forms_only_the_gradients_it_reaches():
    """A gradient in the positions alone leaves the parameter out of the recomputed block; a full backward and a
    second derivative through the first reach it, with the plain values."""
    torch.manual_seed(0)
    x = torch.randn(6, dtype=torch.float64, requires_grad=True)
    w = torch.randn(6, dtype=torch.float64, requires_grad=True)
    seen = []
    fn = _block(seen)
    plain = fn(x, w)
    gx_plain, = torch.autograd.grad(plain.sum(), x, create_graph=True)
    gw2_plain, = torch.autograd.grad(gx_plain.square().sum(), w)
    seen.clear()
    gx, = torch.autograd.grad(recompute(fn, x, w).sum(), x)
    assert seen[-1] == (True, False)
    assert torch.allclose(gx, gx_plain.detach(), rtol=0, atol=1e-15)
    gx, = torch.autograd.grad(recompute(fn, x, w).sum(), x, create_graph=True)
    gw2, = torch.autograd.grad(gx.square().sum(), w)
    assert torch.allclose(gw2, gw2_plain, rtol=0, atol=1e-14)
    x.grad = w.grad = None
    recompute(fn, x, w).sum().backward()
    assert seen[-1] == (True, True) and x.grad is not None and w.grad is not None
    out = recompute(fn, x.detach(), w.detach())
    assert not out.requires_grad


def test_blocks_independent_of_an_input_give_zero_gradients():
    """A block that ignores its inputs, or one of them, gives zero first and second gradients."""
    x = torch.randn(4, dtype=torch.float64, requires_grad=True)
    w = torch.randn(4, dtype=torch.float64, requires_grad=True)
    gx, = torch.autograd.grad(recompute(lambda a: torch.ones(3, dtype=a.dtype), x).sum(), x)
    assert torch.equal(gx, torch.zeros_like(x))
    gx, = torch.autograd.grad(recompute(lambda a, b: 2 * b, x, w).sum(), x, create_graph=True)
    assert torch.equal(gx, torch.zeros_like(x))
    gw, = torch.autograd.grad(gx.sum(), w, allow_unused=True)
    assert gw is None or torch.equal(gw, torch.zeros_like(w))
