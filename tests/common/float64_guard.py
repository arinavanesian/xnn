"""Find the operations that produce tensors of an unwanted precision while a function runs.

A pure float32 model computes every step in float32; :func:`float64_ops` runs a
function (forward and backward passes alike) under a dispatch mode that records
every ATen operation with a float64 output, and :func:`assert_no_float64` fails
on any. A float64 model computes every step in float64; :func:`float32_ops` and
:func:`assert_no_float32` do the same for the outputs narrower than float64
(float32, float16 and bfloat16). :func:`dtype_ops` takes any set of dtypes.
"""
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

#: The floating dtypes narrower than float64.
NARROW = (torch.float32, torch.float16, torch.bfloat16)


class DtypeRecorder(TorchDispatchMode):
    """Record the operations whose outputs include a tensor of one of ``dtypes`` with values (an empty placeholder
    output, such as the distances a neighbor search was not asked for, holds no arithmetic)."""

    def __init__(self, dtypes, allow=()):
        super().__init__()
        self.dtypes = tuple(dtypes)
        self.allow = tuple(allow)
        self.found = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        name = str(func)
        if not name.startswith(self.allow):
            for t in tree_flatten(out)[0]:
                if isinstance(t, torch.Tensor) and t.dtype in self.dtypes and t.numel() > 0:
                    self.found.append(name)
                    break
        return out


class Float64Recorder(DtypeRecorder):
    """Record the operations whose outputs include a float64 tensor with values."""

    def __init__(self, allow=()):
        super().__init__((torch.float64,), allow)


def dtype_ops(dtypes, fn, *args, allow=(), **kwargs):
    """Run ``fn(*args, **kwargs)`` and return its result and the sorted names of the ops with an output of one of
    ``dtypes``.

    ``allow`` holds op-name prefixes (e.g. ``"aten._to_copy"``) to pass over.
    """
    with DtypeRecorder(dtypes, allow) as rec:
        result = fn(*args, **kwargs)
    return result, sorted(set(rec.found))


def float64_ops(fn, *args, allow=(), **kwargs):
    """Run ``fn(*args, **kwargs)`` and return its result and the sorted names of the float64-producing ops.

    ``allow`` holds op-name prefixes (e.g. ``"aten._to_copy"``) to pass over.
    """
    return dtype_ops((torch.float64,), fn, *args, allow=allow, **kwargs)


def assert_no_float64(fn, *args, allow=(), **kwargs):
    """Run ``fn(*args, **kwargs)``, fail if any op produced a float64 tensor, and return its result."""
    result, found = float64_ops(fn, *args, allow=allow, **kwargs)
    assert not found, f"float64 operations: {found}"
    return result


def float32_ops(fn, *args, allow=(), **kwargs):
    """Run ``fn(*args, **kwargs)`` and return its result and the sorted names of the ops with an output narrower
    than float64 (:data:`NARROW`).

    ``allow`` holds op-name prefixes to pass over.
    """
    return dtype_ops(NARROW, fn, *args, allow=allow, **kwargs)


def assert_no_float32(fn, *args, allow=(), **kwargs):
    """Run ``fn(*args, **kwargs)``, fail if any op produced a float32, float16 or bfloat16 tensor, and return its
    result."""
    result, found = float32_ops(fn, *args, allow=allow, **kwargs)
    assert not found, f"float32 operations: {found}"
    return result
