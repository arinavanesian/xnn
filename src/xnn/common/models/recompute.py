"""Recomputation blocks whose memory stays bounded through a double backward.

:func:`torch.utils.checkpoint.checkpoint` drops a block's intermediates after
the forward pass and recomputes them in the backward pass. That bounds memory
for a single backward. Under ``create_graph=True`` -- which
:class:`~xnn.common.models.outputs.ForceStressOutput` uses in training mode so
that a force loss can be differentiated -- the recomputation is recorded and
the intermediates of every block are retained again until the second
backward; the same happens when the backward is wrapped in a checkpoint,
because the autograd engine evaluates the derivative formulas on its own
thread, outside the checkpoint's saved-tensor hooks. On a 1500-atom cell the
checkpointed three-body term needed 1.6 GB in eval mode and 47 GB in training
mode either way.

:func:`recompute` closes that gap with two explicit autograd functions:

* :class:`_RecomputeBlock` evaluates the block without recording and saves
  only its inputs. Its backward is the second function.
* :class:`_RecomputeGrad` computes the block's gradient in a *local* autograd
  graph that is freed on exit (forward), and, when a second backward asks for
  it, re-runs block and gradient once more with ``create_graph=True`` and
  contracts with the incoming cotangents, again locally (backward).

Memory is one block at every stage; the price is one extra evaluation of the
block per order of differentiation. Third derivatives are not supported.
Eager only: custom autograd functions do not script.

A backward pass forms the gradients of the inputs it reaches only: the forces
of a model in evaluation ask for the positions' gradients, not those of the
parameters, although the parameters require gradients.
"""
from __future__ import annotations

from typing import Callable, Sequence

import torch
from torch import Tensor, nn


def _nodes(tensors: Sequence[Tensor]) -> list:
    """The autograd node of every input that requires a gradient (its gradient accumulator for a leaf)."""
    return [torch.autograd.graph.get_gradient_edge(t).node if t.requires_grad else None for t in tensors]


def _reached(nodes: Sequence, needs: Sequence[bool]) -> list:
    """Which inputs the running backward pass asks a gradient of: those that need one and whose node it executes
    (all of them where the engine does not tell)."""
    out = []
    for node, need in zip(nodes, needs):
        if need:
            try:
                need = bool(torch._C._will_engine_execute_node(node))
            except (AttributeError, RuntimeError):
                pass
        out.append(need)
    return out


def _expand(grads: Sequence, needs: Sequence[bool]):
    """Place gradients of the needed inputs at their positions, ``None`` elsewhere."""
    out, k = [], 0
    for need in needs:
        if need:
            out.append(grads[k])
            k += 1
        else:
            out.append(None)
    return out


def _block_grads(fn, grad_fn, needs, g, live, create_graph):
    """Gradients of ``fn(*live)`` contracted with ``g`` for the inputs that need them."""
    wrt = [t for t, need in zip(live, needs) if need]
    if grad_fn is not None:
        # analytic: grad_fn returns one entry per input (None where not needed)
        full = grad_fn(g, *live)
        return [full[i] for i, need in enumerate(needs) if need], wrt
    y = fn(*live)
    if not y.requires_grad:
        # the block does not depend on its inputs here (no triangle left, say): zero gradients
        return [None] * len(wrt), wrt
    grads = torch.autograd.grad(y, wrt, g, create_graph=create_graph, allow_unused=True)
    return list(grads), wrt


class _RecomputeGrad(torch.autograd.Function):
    """``d fn(*tensors) / d tensors`` contracted with ``grad_out``, recomputed on demand.

    With an analytic ``grad_fn`` the gradient is evaluated in closed form
    (one pass, no autograd graph of the block); its own derivative, for the
    second backward, comes from autograd over the analytic expressions.
    """

    @staticmethod
    def forward(ctx, fn: Callable[..., Tensor], grad_fn, needs: Sequence[bool], nodes: Sequence,
                grad_out: Tensor, *tensors: Tensor):
        ctx.fn, ctx.grad_fn, ctx.needs, ctx.nodes = fn, grad_fn, needs, nodes
        ctx.save_for_backward(grad_out, *tensors)
        if grad_fn is not None:
            with torch.no_grad():
                grads, wrt = _block_grads(fn, grad_fn, needs, grad_out, list(tensors), False)
        else:
            with torch.enable_grad():
                live = [t.detach().requires_grad_(need) for t, need in zip(tensors, needs)]
                grads, wrt = _block_grads(fn, None, needs, grad_out.detach(), live, False)
        return tuple(torch.zeros_like(t) if g is None else g.detach() for g, t in zip(grads, wrt))

    @staticmethod
    def backward(ctx, *cotangents: Tensor):
        grad_out, *tensors = ctx.saved_tensors
        fn, grad_fn, needs = ctx.fn, ctx.grad_fn, ctx.needs
        # the inputs of this second backward: every input that requires a gradient and that it reaches (the
        # parameters of a force loss, say), not only those of the first
        reached = _reached(ctx.nodes, [t.requires_grad for t in tensors])
        with torch.enable_grad():
            live = [t.detach().requires_grad_(need or more) for t, need, more in zip(tensors, needs, reached)]
            g_live = grad_out.detach().requires_grad_(True)
            grads, _ = _block_grads(fn, grad_fn, needs, g_live, live, True)
            total = sum((g * c).sum() for g, c in zip(grads, cotangents) if g is not None)
            wrt = [t for t, more in zip(live, reached) if more]
            if not torch.is_tensor(total) or not total.requires_grad:
                second = [None] * (1 + len(wrt))
            else:
                second = torch.autograd.grad(total, [g_live] + wrt, allow_unused=True)
        g_grad_out = second[0] if second[0] is not None else torch.zeros_like(grad_out)
        g_inputs = [torch.zeros_like(t) if g is None else g for g, t in zip(second[1:], wrt)]
        return (None, None, None, None, g_grad_out, *_expand(g_inputs, reached))


class _RecomputeBlock(torch.autograd.Function):
    """``fn(*tensors)`` evaluated without recording; gradients via :class:`_RecomputeGrad`."""

    @staticmethod
    def forward(ctx, fn: Callable[..., Tensor], grad_fn, nodes: Sequence, *tensors: Tensor) -> Tensor:
        ctx.fn, ctx.grad_fn, ctx.nodes = fn, grad_fn, nodes
        ctx.needs = [bool(t.requires_grad) for t in tensors]
        ctx.save_for_backward(*tensors)
        with torch.no_grad():
            return fn(*tensors)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        needs = _reached(ctx.nodes, ctx.needs)
        grads = _RecomputeGrad.apply(ctx.fn, ctx.grad_fn, needs, ctx.nodes, grad_out, *ctx.saved_tensors)
        return (None, None, None, *_expand(grads, needs))


def recompute(fn: Callable[..., Tensor], *tensors: Tensor, grad_fn=None) -> Tensor:
    """Evaluate ``fn(*tensors)`` as a block that is recomputed rather than stored.

    Parameters
    ----------
    fn : callable
        A function of tensors only (bind other arguments with a closure or
        :func:`functools.partial`) returning one tensor.
    *tensors : Tensor
        Its inputs; gradients flow to those with ``requires_grad``.
    grad_fn : callable, optional
        Analytic gradient ``grad_fn(grad_out, *tensors) -> tuple`` with one
        entry per input (``None`` for inputs without gradient), written in
        differentiable torch ops. Used in place of autograd through ``fn``
        for the first derivative; the second derivative is autograd over it.

    Returns
    -------
    Tensor
        ``fn(*tensors)``, with first and second derivatives evaluated by
        re-running the block, so the retained memory is its inputs only.
    """
    if not torch.is_grad_enabled() or not any(t.requires_grad for t in tensors):
        with torch.no_grad():
            return fn(*tensors)
    return _RecomputeBlock.apply(fn, grad_fn, _nodes(tensors), *tensors)


def set_recompute_radial(model: nn.Module, recompute="auto") -> nn.Module:
    """Choose when the radial networks of ``model`` recompute their hidden layers.

    Parameters
    ----------
    model : torch.nn.Module
        Any model; every module in it that declares ``radial_recompute`` is set
        (the radial networks of MACE, NequIP and Allegro, the TensorNet filter
        networks, the PaiNN filters, the pair sums of the ET layers).
    recompute : bool or str
        ``"auto"`` (default), ``True`` (whenever a gradient is needed) or
        ``False`` (never); see :class:`~xnn.gnn.models.RadialNet`.

    Returns
    -------
    torch.nn.Module
        ``model``.
    """
    modes = {"auto": "auto", True: "on", False: "off"}
    if recompute not in modes:
        raise ValueError(f"recompute must be 'auto', True or False, got {recompute!r}")
    for module in model.modules():
        if getattr(type(module), "radial_recompute", False):
            module.recompute = modes[recompute]
    return model
