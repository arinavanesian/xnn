"""ET, the equivariant transformer of TorchMD-Net (Thoelke & De Fabritiis, ICLR 2022).

An implementation of

* P. Thoelke, G. De Fabritiis, "TorchMD-NET: Equivariant Transformers for
  Neural Network based Molecular Potentials", ICLR 2022 (arXiv:2202.02541),
* with the cutoff fix of TorchMD-Net 2.0 (Pelaez *et al.*, *J. Chem. Theory
  Comput.* **20**, 4076 (2024), section 2.1.2),

written from the papers on the xnn abstractions
(:class:`~xnn.common.featurizers.ExpNormalSmearing`,
:class:`~xnn.common.featurizers.CosineCutoff`,
:class:`~xnn.common.models.blocks.GatedEquivariantBlock`,
:func:`~xnn.common.models.ops.scatter_sum`) and consistent with the
conventions of the authors' code (torchmd/torchmd-net: feature layout,
initialization, self-interaction, the ``vector_cutoff`` option), without
copying it. Parameter names follow the reference so that weights transplant.

Representation. Every atom carries ``F`` scalar features ``x_i`` and ``F``
Cartesian vector features ``v_i`` (zero at the start). The embedding layer
(eq 1 to 4) combines an intrinsic embedding of ``Z_i`` with a neighborhood
embedding, a distance-filtered sum of the neighbors' type embeddings::

    x_i = W^C [embed(Z_i), sum_j embed_nbh(Z_j) o (W^F e_rbf(d_ij) + b) phi(d_ij)] + b^C

with the exponential-normal basis ``e_rbf`` of eq 1 and the cosine cutoff
``phi`` of eq 2. ``T`` residual update layers follow (eq 5 to 11): a
layer-normed multi-head attention whose logits include a distance filter
``D^K`` and whose values are filtered by ``D^V``::

    A_ij = SiLU(sum_k Q_k(x_i) K_k(x_j) D^K_k(d_ij)) phi(d_ij)
    s^1_ij, s^2_ij, s^3_ij = split(V(x_j) o D^V(d_ij))
    y_i = O(sum_j A_ij s^3_ij),  split into q^1_i, q^2_i, q^3_i
    dx_i = q^1_i + q^2_i o <U_1 v_i, U_2 v_i>
    dv_i = sum_j (s^1_ij o v_j + s^2_ij o r_ij / |r_ij|) + q^3_i o U_3 v_i

The sums over ``j`` include ``j = i`` (the reference neighbor list carries
self pairs at ``d_ii = 0``); the model appends one self pair per atom to the
pairs of the update layers (zero distance and direction, cutoff one). A final
layer norm and two gated equivariant blocks (``F -> F/2 -> 1``) give the
per-atom energy, standardized by ``energy_scale`` / ``energy_shift`` and
shifted by the per-element reference ``atom_ref``.

Conventions worth knowing:

* ``r_ij = r_j - r_i`` points from the center atom to its neighbor, the
  negative of the xnn edge vector ``pos[dst] - pos[src]``; the sign is only
  visible in ``node_vectors``, not in the energy.
* ``vector_cutoff=True`` (the default) applies the cutoff to the whole value
  pathway, ``split(phi(d_ij) V(x_j) o D^V(d_ij))``, as TorchMD-Net 2.0 does,
  so that the energy is continuous at the cutoff. ``False`` is the original
  ICLR 2022 model, whose vector residuals are not weighted by the cutoff
  (the ``ET_old`` of the 2024 paper).
* The reference standardizes with the dataset mean per *structure* and the
  standard deviation per atom; xnn applies both per atom.

Memory. Every layer forms tensors of 128 to 384 numbers per pair, which the
backward pass of the forces keeps. With ``recompute`` (see :class:`EquivariantTransformer`) the pair
sums run in recompute blocks (:func:`~xnn.common.models.recompute.recompute`):
each block forms its radial basis, cutoff and filters from the pair
distances, and the backward pass keeps the distances, directions and indices
of the pairs only.
"""
# NOTE: no `from __future__ import annotations` here -- PEP 563 stringifies
# the annotations that TorchScript needs to resolve.
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as tnf
from torch import Tensor, nn

from xnn.common.data import AtomicGraph
from xnn.common.featurizers import CosineCutoff, make_radial_basis
from xnn.common.models.blocks import GatedEquivariantBlock
from xnn.common.models.fast import FastPathModule
from xnn.common.models.ops import gather_rows, make_activation, scatter_sum
from xnn.common.models.recompute import recompute
from xnn.common.models.registry import register_model

from .base import TransformerPotential

_INFLUENCES = ("both", "keys", "values", "none")

#: Pairs (self pairs included) from which an ET in evaluation mode, or without gradients, runs the pair sums of
#: the embedding and the update layers in recompute blocks (``recompute="auto"``, see
#: :func:`~xnn.gnn.models.set_recompute_radial`).
RECOMPUTE_MIN_PAIRS = 1 << 15
#: Pairs per recompute block: large enough that a block's atom-sized inputs and outputs stay small next to its pair
#: work, small enough that its per-pair tensors stay small allocations on a CPU.
PAIR_BLOCK = 1 << 14


def _xavier_zero_bias_(module: nn.Module) -> None:
    """Xavier-uniform weights and zero biases for every linear layer (the reference init)."""
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


class _NeighborEmbedding(nn.Module):
    """The neighborhood embedding of eq 3 and 4.

    Parameters
    ----------
    n_features : int
        Feature width ``F``.
    n_rbf : int
        Number of radial basis functions.
    n_elements : int
        Size of the type embedding table (indexed by ``Z``).
    """

    def __init__(self, n_features: int, n_rbf: int, n_elements: int):
        super().__init__()
        self.embedding = nn.Embedding(n_elements, n_features)
        self.distance_proj = nn.Linear(n_rbf, n_features)
        self.combine = nn.Linear(2 * n_features, n_features)
        _xavier_zero_bias_(self)

    def forward(self, atomic_numbers: Tensor, x: Tensor, src: Tensor, dst: Tensor,
                envelope: Tensor, rbf: Tensor) -> Tensor:
        """Combine the intrinsic embedding ``x`` with the filtered neighbor types."""
        neighborhood = self.neighborhood(self.embedding(atomic_numbers), src, dst, envelope,
                                         self.distance_proj(rbf), x.shape[0])
        return self.combine(torch.cat([x, neighborhood], dim=-1))

    def neighborhood(self, types: Tensor, src: Tensor, dst: Tensor, envelope: Tensor,
                     filters: Tensor, n: int) -> Tensor:
        """The sum over the pairs given of the neighbor type embeddings ``types`` (per atom) weighed by the
        distance ``filters`` (per pair) and the cutoff, ``(n, F)``."""
        w = filters * envelope.unsqueeze(-1)
        return scatter_sum(w * gather_rows(types, src), dst, n)


class _AttentionLayer(nn.Module, FastPathModule):
    """One update layer: the modified attention of eq 5 to 9 and the update of eq 10 and 11.

    The pair sums run in fused kernels when :attr:`fast_active` is set (see
    :meth:`EquivariantTransformer.set_use_fast`).

    Parameters
    ----------
    n_features : int
        Feature width ``F`` (divisible by ``num_heads``).
    n_rbf : int
        Number of radial basis functions.
    num_heads : int
        Attention heads.
    activation : str
        Nonlinearity of the distance filters ``D^K`` and ``D^V``.
    attn_activation : str
        Nonlinearity of the attention logits (SiLU in the paper).
    distance_influence : str
        Where the distance filters enter: ``"both"``, ``"keys"``,
        ``"values"`` or ``"none"``.
    vector_cutoff : bool
        Weight the value pathway (instead of the attention weight alone) by
        the cutoff.
    """

    def __init__(self, n_features: int, n_rbf: int, num_heads: int, activation: str,
                 attn_activation: str, distance_influence: str, vector_cutoff: bool):
        super().__init__()
        self.n_features = n_features
        self.num_heads = num_heads
        self.head_dim = n_features // num_heads
        self.vector_cutoff = vector_cutoff
        self.layernorm = nn.LayerNorm(n_features)
        self.act = make_activation(activation)
        self.attn_act = make_activation(attn_activation)
        self.q_proj = nn.Linear(n_features, n_features)
        self.k_proj = nn.Linear(n_features, n_features)
        self.v_proj = nn.Linear(n_features, 3 * n_features)
        self.o_proj = nn.Linear(n_features, 3 * n_features)
        self.vec_proj = nn.Linear(n_features, 3 * n_features, bias=False)
        self.dk_proj: Optional[nn.Linear] = None
        if distance_influence in ("keys", "both"):
            self.dk_proj = nn.Linear(n_rbf, n_features)
        self.dv_proj: Optional[nn.Linear] = None
        if distance_influence in ("values", "both"):
            self.dv_proj = nn.Linear(n_rbf, 3 * n_features)
        _xavier_zero_bias_(self)
        self.fast_active = False

    def fast_supported(self, device: torch.device, dtype: torch.dtype) -> bool:
        """Triton on ``device``."""
        from xnn.trfnn.fast.et import supported
        return supported(device, dtype)

    def forward(self, x: Tensor, vec: Tensor, src: Tensor, dst: Tensor, envelope: Tensor,
                rbf: Tensor, direction: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """Compute the residuals ``dx``, ``dv`` and the attention weights.

        Parameters
        ----------
        x : Tensor
            Scalar features ``(N, F)``.
        vec : Tensor
            Vector features ``(N, 3, F)``.
        src, dst : Tensor
            Neighbor ``j`` and center ``i`` of every pair, ``(P,)`` each,
            self pairs included.
        envelope : Tensor
            Cosine cutoff of the pair distances ``(P,)`` (one for a self pair).
        rbf : Tensor
            Radial basis of the pair distances ``(P, n_rbf)``.
        direction : Tensor
            Unit vectors ``r_ij / |r_ij|`` with ``r_ij = r_j - r_i``, ``(P, 3)``
            (zero for a self pair).

        Returns
        -------
        tuple of Tensor
            ``dx`` of shape ``(N, F)``, ``dv`` of shape ``(N, 3, F)`` and the
            attention weights ``A_ij`` of shape ``(P, num_heads)``.
        """
        if self.fast_active and not torch.jit.is_scripting():
            return self._forward_fast(x, vec, src, dst, envelope, rbf, direction)
        q, k, v, vec_dot, vec3 = self.project(x, vec)
        dk = self.act(self.dk_proj(rbf)) if self.dk_proj is not None else None
        dv = self.act(self.dv_proj(rbf)) if self.dv_proj is not None else None
        dx, dvec, attn = self.messages(q, k, v, vec, src, dst, envelope, dk, dv, direction)
        dx_out, dvec_out = self.update(dx, dvec, vec_dot, vec3)
        return dx_out, dvec_out, attn

    def project(self, x: Tensor, vec: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """The atom-wise part before the pair sums: queries, keys and values of the layer-normed scalars
        ``(N, H, d)``, ``(N, H, d)``, ``(N, H, 3d)``, and ``<U_1 v, U_2 v>`` with ``U_3 v``."""
        n, F, H, d = x.shape[0], self.n_features, self.num_heads, self.head_dim
        x = self.layernorm(x)
        q = self.q_proj(x).reshape(n, H, d)
        k = self.k_proj(x).reshape(n, H, d)
        v = self.v_proj(x).reshape(n, H, 3 * d)
        parts = torch.split(self.vec_proj(vec), F, dim=-1)
        vec_dot = (parts[0] * parts[1]).sum(dim=1)                 # <U_1 v, U_2 v>
        return q, k, v, vec_dot, parts[2]

    def messages(self, q: Tensor, k: Tensor, v: Tensor, vec: Tensor, src: Tensor, dst: Tensor,
                 envelope: Tensor, dk: Optional[Tensor], dv: Optional[Tensor],
                 direction: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """The pair sums of eq 7 to 9 over the pairs given (filters ``dk`` ``(P, F)`` and ``dv`` ``(P, 3F)``):
        ``sum_j A_ij s^3_ij`` ``(N, F)``, the vector messages ``(N, 3, F)`` and the attention ``(P, H)``."""
        n, F, H, d = q.shape[0], self.n_features, self.num_heads, self.head_dim
        # eq 7 and 8: the distance-filtered dot product of queries and keys
        logits = gather_rows(q, dst) * gather_rows(k, src)
        if dk is not None:
            logits = logits * dk.reshape(-1, H, d)
        attn = self.attn_act(logits.sum(dim=-1))                  # (P, H)
        values = gather_rows(v, src)
        if self.vector_cutoff:
            values = values * envelope[:, None, None]
        else:
            attn = attn * envelope[:, None]
        if dv is not None:
            values = values * dv.reshape(-1, H, 3 * d)
        val = torch.split(values, d, dim=-1)                       # s^3, s^1, s^2
        msg_x = val[0] * attn.unsqueeze(-1)
        msg_vec = (gather_rows(vec.reshape(n, 3, H, d), src) * val[1].unsqueeze(1)
                   + val[2].unsqueeze(1) * direction[:, :, None, None])
        dx = scatter_sum(msg_x, dst, n)
        dvec = scatter_sum(msg_vec, dst, n)
        return dx.reshape(n, F), dvec.reshape(n, 3, F), attn

    def update(self, dx: Tensor, dvec: Tensor, vec_dot: Tensor, vec3: Tensor) -> Tuple[Tensor, Tensor]:
        """Eq 10 and 11: the residuals of the scalars and the vectors from the pair sums."""
        F = self.n_features
        outputs = torch.split(self.o_proj(dx), F, dim=-1)
        dx_out = vec_dot * outputs[1] + outputs[2]
        dvec_out = vec3 * outputs[0].unsqueeze(1) + dvec
        return dx_out, dvec_out

    @torch.jit.unused
    def _forward_fast(self, x: Tensor, vec: Tensor, src: Tensor, dst: Tensor, envelope: Tensor,
                      rbf: Tensor, direction: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """The layer with the logits and messages of the pairs in fused kernels."""
        from xnn.trfnn.fast.et_kernels import attention_logits, attention_messages
        F, H = self.n_features, self.num_heads
        x = self.layernorm(x)
        parts = torch.split(self.vec_proj(vec), F, dim=-1)
        vec_dot = (parts[0] * parts[1]).sum(dim=1)
        dk = self.act(self.dk_proj(rbf)) if self.dk_proj is not None else None
        logits = attention_logits(self.q_proj(x), self.k_proj(x), dk, src, dst, H)
        attn = self.attn_act(logits)
        if not self.vector_cutoff:
            attn = attn * envelope[:, None]
        dv = self.act(self.dv_proj(rbf)) if self.dv_proj is not None else None
        rows = attention_messages(attn, self.v_proj(x), dv, envelope if self.vector_cutoff else None,
                                  vec, direction, src, dst, H)
        outputs = torch.split(self.o_proj(rows[:, 0]), F, dim=-1)
        dx_out = vec_dot * outputs[1] + outputs[2]
        dvec_out = parts[2] * outputs[0].unsqueeze(1) + rows[:, 1:]
        return dx_out, dvec_out, attn


class _EquivariantScalar(nn.Module):
    """The output network: two gated equivariant blocks ``F -> F/2 -> 1``.

    Parameters
    ----------
    n_features : int
        Input width ``F``.
    activation : str
        Nonlinearity of the blocks.
    """

    def __init__(self, n_features: int, activation: str):
        super().__init__()
        half = n_features // 2
        self.blocks = nn.ModuleList([
            GatedEquivariantBlock(n_features, n_features, half, half, n_hidden=n_features,
                                  scalar_activation=True, n_norm=n_features,
                                  activation=activation),
            GatedEquivariantBlock(half, half, 1, 1, n_hidden=half, scalar_activation=False,
                                  n_norm=half, activation=activation)])
        _xavier_zero_bias_(self)

    def forward(self, x: Tensor, vec: Tensor) -> Tensor:
        """Map the representation to one scalar per atom, shape ``(N,)``."""
        for block in self.blocks:
            x, vec = block(x, vec)
        return x.squeeze(-1)


@register_model("et")
class EquivariantTransformer(TransformerPotential):
    """The TorchMD-Net equivariant transformer (ET).

    See the module docstring for the equations. The defaults are the MD17 /
    ANI-1 architecture of the paper (Table 4): ``F = 128``, six update layers,
    eight heads, 32 exponential-normal radial functions with a cosine cutoff
    at 5 Angstrom (1.34 M parameters); the QM9 model has ``F = 256``, eight
    layers and 64 radial functions.

    Parameters
    ----------
    n_features : int, optional
        Width ``F`` of the scalar and vector features, by default 128.
    n_interactions : int, optional
        Number of update layers, by default 6.
    n_rbf : int, optional
        Number of radial basis functions, by default 32.
    cutoff : float, optional
        Neighbor-list radius and cosine cutoff (Angstrom), by default 5.0.
    num_heads : int, optional
        Attention heads (``n_features`` must be divisible by it), by default 8.
    radial_basis : str, optional
        Any basis of :func:`~xnn.common.featurizers.make_radial_basis`:
        ``"expnorm"`` (default, eq 1), ``"gaussian"`` or ``"bessel"``.
    trainable_rbf : bool, optional
        Learn the parameters of the basis (the exponential-normal centers and
        widths, the Bessel frequencies), by default ``False``.
    activation : str, optional
        Nonlinearity of the distance filters and the output network, by
        default ``"silu"``.
    attn_activation : str, optional
        Nonlinearity of the attention logits (eq 8), by default ``"silu"``.
    neighbor_embedding : bool, optional
        Use the neighborhood embedding of eq 3 and 4 (the ablation of
        section 3.2 drops it), by default ``True``.
    distance_influence : str, optional
        Where the distance filters enter the attention: ``"both"`` (default),
        ``"keys"``, ``"values"`` or ``"none"``.
    vector_cutoff : bool, optional
        Apply the cutoff to the whole value pathway (TorchMD-Net 2.0, a
        continuous energy at the cutoff), by default ``True``; ``False`` is
        the original ICLR 2022 model.
    n_elements : int, optional
        Size of the embedding tables, indexed by ``Z``, by default 100.
    energy_shift : float, optional
        Additive per-atom energy standardization, by default 0.0.
    energy_scale : float, optional
        Multiplicative per-atom energy standardization, by default 1.0.
    species : list of int or None, optional
        Only used to interpret ``atomic_energies``; the model handles every
        element below ``n_elements``.
    atomic_energies : array-like or None, optional
        Per-species reference energies loaded into ``atom_ref``.

    Attributes
    ----------
    cutoff : float
        Neighbor-list cutoff radius.
    embedding : torch.nn.Embedding
        The intrinsic type embedding.
    rbf : torch.nn.Module
        The radial basis.
    neighbor_embedding : torch.nn.Module or None
        The neighborhood embedding of eq 3 and 4.
    layers : torch.nn.ModuleList
        The update layers.
    out_norm : torch.nn.LayerNorm
        The layer norm before the output network.
    readout : torch.nn.Module
        The gated equivariant output network.
    atom_ref : torch.nn.Embedding
        Learnable per-element energy reference, initialized to zero.
    recompute : str
        ``"auto"`` (default): in evaluation mode or without gradients, from
        :data:`RECOMPUTE_MIN_PAIRS` pairs, the pair sums run in blocks that keep
        only their inputs for the backward pass and evaluate the block again
        there (the same values), so no per-pair tensor of the layers is stored;
        ``"on"``: always, training included; ``"off"``: never. Set with
        :func:`~xnn.gnn.models.set_recompute_radial`.
    """

    fast_path = "xnn.trfnn.fast.et"
    head_modules = ("readout", "energy_scale", "energy_shift", "atom_ref")
    recompute: str
    #: recomputes its pair sums on request (see set_recompute_radial)
    radial_recompute = True

    def __init__(self, n_features: int = 128, n_interactions: int = 6, n_rbf: int = 32,
                 cutoff: float = 5.0, num_heads: int = 8, radial_basis: str = "expnorm",
                 trainable_rbf: bool = False, activation: str = "silu",
                 attn_activation: str = "silu", neighbor_embedding: bool = True,
                 distance_influence: str = "both", vector_cutoff: bool = True,
                 n_elements: int = 100, energy_shift: float = 0.0,
                 energy_scale: float = 1.0, species=None, atomic_energies=None):
        super().__init__()
        if n_features % num_heads != 0:
            raise ValueError(f"n_features ({n_features}) must be divisible by "
                             f"num_heads ({num_heads})")
        if distance_influence not in _INFLUENCES:
            raise ValueError(f"distance_influence must be one of {_INFLUENCES}, "
                             f"got {distance_influence!r}")
        self.cutoff = float(cutoff)
        if species is not None:
            self.species = [int(z) for z in species]
        self.recompute = "auto"
        self.n_features = n_features
        self.node_feature_dim = n_features
        self.n_interactions = n_interactions
        self.num_heads = num_heads
        self.distance_influence = distance_influence
        self.vector_cutoff = vector_cutoff
        self.embedding = nn.Embedding(n_elements, n_features)
        self.rbf = make_radial_basis(radial_basis, n_rbf, cutoff, trainable_rbf)
        self.cutoff_fn = CosineCutoff(cutoff)
        self.neighbor_embedding: Optional[_NeighborEmbedding] = None
        if neighbor_embedding:
            self.neighbor_embedding = _NeighborEmbedding(n_features, n_rbf, n_elements)
        self.layers = nn.ModuleList([
            _AttentionLayer(n_features, n_rbf, num_heads, activation, attn_activation,
                            distance_influence, vector_cutoff)
            for _ in range(n_interactions)])
        self.out_norm = nn.LayerNorm(n_features)
        self.readout = _EquivariantScalar(n_features, activation)
        self._init_energy_terms(n_elements, energy_scale, energy_shift, species,
                                atomic_energies)

    def _pairs(self, edge_index: Tensor, edge_vec: Tensor, n: int
               ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """The pairs of the update layers: the edges followed by one self pair per atom.

        Returns ``src``, ``dst``, the distances and the unit vectors ``r_ij / |r_ij|``
        of every pair; a self pair has zero distance (cutoff one) and no direction.
        The first ``E`` rows are the edges.
        """
        r = torch.linalg.norm(edge_vec, dim=-1)
        # the paper's r_ij = r_j - r_i is the negative of the xnn edge vector
        direction = -edge_vec / r.clamp(min=1e-12).unsqueeze(-1)
        loops = torch.arange(n, dtype=edge_index.dtype, device=edge_index.device)
        src = torch.cat([edge_index[0], loops])
        dst = torch.cat([edge_index[1], loops])
        r = torch.cat([r, r.new_zeros((n,))])
        direction = torch.cat([direction, direction.new_zeros((n, 3))])
        return src, dst, r, direction

    def _embed(self, atomic_numbers: Tensor, edge_index: Tensor, envelope: Tensor,
               rbf: Tensor) -> Tensor:
        """The embedding layer (the neighborhood sum runs over the edges, no self pairs)."""
        x = self.embedding(atomic_numbers)
        if self.neighbor_embedding is not None:
            e = edge_index.shape[1]
            x = self.neighbor_embedding(atomic_numbers, x, edge_index[0], edge_index[1],
                                        envelope[:e], rbf[:e])
        return x

    @torch.jit.export
    def representation(self, atomic_numbers: Tensor, edge_index: Tensor,
                       edge_vec: Tensor) -> Tuple[Tensor, Tensor]:
        """TorchScript-compatible trunk: the scalar and vector features of every atom.

        Parameters
        ----------
        atomic_numbers : Tensor
            Per-atom atomic numbers ``(N,)``.
        edge_index : Tensor
            Edge index ``(2, E)``; row 0 the neighbor ``j``, row 1 the
            center ``i``.
        edge_vec : Tensor
            Edge vectors ``pos[i] - pos[j]`` of shape ``(E, 3)`` (with any
            periodic image shift applied).

        Returns
        -------
        tuple of Tensor
            The layer-normed scalars ``x`` of shape ``(N, F)`` and the
            vectors ``v`` of shape ``(N, 3, F)``.
        """
        src, dst, r, direction = self._pairs(edge_index, edge_vec, atomic_numbers.shape[0])
        if not torch.jit.is_scripting() and self._use_blocks(int(src.shape[0])):
            return self._representation_blocks(atomic_numbers, edge_index, src, dst, r, direction)
        envelope, rbf = self.cutoff_fn(r), self.rbf(r)
        x = self._embed(atomic_numbers, edge_index, envelope, rbf)
        vec = torch.zeros((x.shape[0], 3, x.shape[1]), dtype=x.dtype, device=x.device)
        for layer in self.layers:
            dx, dvec, _ = layer(x, vec, src, dst, envelope, rbf, direction)
            x = x + dx
            vec = vec + dvec
        return self.out_norm(x), vec

    @torch.jit.unused
    def _use_blocks(self, n_pairs: int) -> bool:
        """Whether :meth:`representation` runs its pair sums in recompute blocks (the reference layers only)."""
        if self.recompute == "off" or any(layer.fast_active for layer in self.layers):
            return False
        if self.recompute == "on":
            return True
        return (not self.training or not torch.is_grad_enabled()) and n_pairs >= RECOMPUTE_MIN_PAIRS

    @torch.jit.unused
    def _representation_blocks(self, atomic_numbers: Tensor, edge_index: Tensor, src: Tensor, dst: Tensor,
                               r: Tensor, direction: Tensor) -> Tuple[Tensor, Tensor]:
        """:meth:`representation` with the pair sums in recompute blocks of pairs: each block forms the radial
        basis, the cutoff and the distance filters of its pairs, and the backward passes keep its inputs only
        (the module parameters among them, so that their gradients flow)."""
        n, e, F = int(atomic_numbers.shape[0]), int(edge_index.shape[1]), self.n_features
        size = PAIR_BLOCK
        names = [name for name, _ in self.rbf.named_parameters()]
        basis = [t for _, t in self.rbf.named_parameters()]
        n_basis = len(basis)

        def radial(r_b: Tensor, params) -> Tuple[Tensor, Tensor]:
            rbf = torch.func.functional_call(self.rbf, dict(zip(names, params)), (r_b,))
            return self.cutoff_fn(r_b), rbf

        def sums(fn, n_rows: int, sliced: Tuple[int, ...], *tensors) -> Tensor:
            """The sum of ``fn`` over the blocks of rows (the inputs at positions ``sliced`` per row)."""
            out = None
            for a in range(0, max(n_rows, 1), size):
                part = recompute(fn, *(t[a:a + size] if i in sliced else t for i, t in enumerate(tensors)))
                out = part if out is None else out + part
            return out

        x = self.embedding(atomic_numbers)
        nbh = self.neighbor_embedding
        if nbh is not None:
            types = nbh.embedding(atomic_numbers)

            def neighborhood(types, s, d, r_b, w, b, *params):
                envelope, rbf = radial(r_b, params)
                return nbh.neighborhood(types, s, d, envelope, tnf.linear(rbf, w, b), n)

            hood = sums(neighborhood, e, (1, 2, 3), types, edge_index[0], edge_index[1], r[:e],
                        nbh.distance_proj.weight, nbh.distance_proj.bias, *basis)
            x = nbh.combine(torch.cat([x, hood], dim=-1))
        vec = torch.zeros((n, 3, F), dtype=x.dtype, device=x.device)
        for layer in self.layers:
            q, k, v, vec_dot, vec3 = layer.project(x, vec)
            filters = [t for m in (layer.dk_proj, layer.dv_proj) if m is not None for t in (m.weight, m.bias)]

            def messages(q, k, v, vec, s, d, r_b, direction, *params, layer=layer):
                envelope, rbf = radial(r_b, params[len(params) - n_basis:])
                it = iter(params)
                dk = layer.act(tnf.linear(rbf, next(it), next(it))) if layer.dk_proj is not None else None
                dv = layer.act(tnf.linear(rbf, next(it), next(it))) if layer.dv_proj is not None else None
                dx, dvec, _ = layer.messages(q, k, v, vec, s, d, envelope, dk, dv, direction)
                return torch.cat([dx, dvec.reshape(n, 3 * F)], dim=-1)

            rows = sums(messages, int(src.shape[0]), (4, 5, 6, 7), q, k, v, vec, src, dst, r, direction, *filters,
                        *basis)
            dx_out, dvec_out = layer.update(rows[:, :F], rows[:, F:].reshape(n, 3, F), vec_dot, vec3)
            x = x + dx_out
            vec = vec + dvec_out
        return self.out_norm(x), vec

    @torch.jit.ignore
    def attention_weights(self, data: AtomicGraph) -> List[Tensor]:
        """The attention weights ``A_ij`` of every update layer.

        Parameters
        ----------
        data : AtomicGraph
            The graph (the weights refer to its ``edge_index``; the
            self-interaction terms are not included).

        Returns
        -------
        list of Tensor
            One ``(E, num_heads)`` tensor per layer.
        """
        e = data.edge_index.shape[1]
        src, dst, r, direction = self._pairs(data.edge_index, data.edge_vectors(),
                                             data.atomic_numbers.shape[0])
        envelope, rbf = self.cutoff_fn(r), self.rbf(r)
        x = self._embed(data.atomic_numbers, data.edge_index, envelope, rbf)
        vec = torch.zeros((x.shape[0], 3, x.shape[1]), dtype=x.dtype, device=x.device)
        weights = []
        for layer in self.layers:
            dx, dvec, attn = layer(x, vec, src, dst, envelope, rbf, direction)
            x, vec = x + dx, vec + dvec
            weights.append(attn[:e])
        return weights

    def _energy(self, x: Tensor, vec: Tensor, atomic_numbers: Tensor) -> Tensor:
        """Per-atom energies from the representation."""
        return (self.energy_scale * self.readout(x, vec) + self.energy_shift
                + self.atom_ref(atomic_numbers).squeeze(-1))

    @torch.jit.export
    def node_features_energy(self, atomic_numbers: Tensor, edge_index: Tensor,
                             edge_vec: Tensor) -> Tuple[Tensor, Tensor]:
        """TorchScript-compatible core: scalar features and per-atom energies.

        Parameters
        ----------
        atomic_numbers : Tensor
            Per-atom atomic numbers ``(N,)``.
        edge_index : Tensor
            Edge index ``(2, E)``.
        edge_vec : Tensor
            Edge vectors ``(E, 3)``.

        Returns
        -------
        tuple of Tensor
            The scalar features ``(N, F)`` and the per-atom energy ``(N,)``.
        """
        x, vec = self.representation(atomic_numbers, edge_index, edge_vec)
        return x, self._energy(x, vec, atomic_numbers)

    @torch.jit.export
    def node_energy(self, atomic_numbers: Tensor, edge_index: Tensor,
                    edge_vec: Tensor) -> Tensor:
        """Per-atom energy ``(N,)`` (the LAMMPS / TorchScript entry point)."""
        return self.node_features_energy(atomic_numbers, edge_index, edge_vec)[1]

    @torch.jit.ignore
    def forward(self, data: AtomicGraph) -> Dict[str, Tensor]:
        """Energies of a batched graph.

        Parameters
        ----------
        data : AtomicGraph
            Batched atomic graph.

        Returns
        -------
        dict of str to Tensor
            ``"node_energy"`` ``(N,)``, ``"energy"`` ``(B,)``,
            ``"node_features"`` (the layer-normed scalars, ``(N, F)``) and
            ``"node_vectors"`` (``(N, 3, F)``).
        """
        if not torch.jit.is_scripting():
            self._select_fast(int(data.edge_index.shape[1]))
        x, vec = self.representation(data.atomic_numbers, data.edge_index,
                                     data.edge_vectors())
        node_energy = self._energy(x, vec, data.atomic_numbers)
        return {"node_energy": node_energy,
                "energy": self.aggregate_energy(node_energy, data),
                "node_features": x, "node_vectors": vec}

    @classmethod
    def from_config(cls, cfg) -> "EquivariantTransformer":
        """Build an :class:`EquivariantTransformer` from a configuration object.

        Core fields: ``cfg.n_features``, ``cfg.n_interactions``, ``cfg.n_rbf``,
        ``cfg.cutoff``. Everything else is read from ``cfg.extra``
        (``num_heads``, ``radial_basis``, ``trainable_rbf``, ``activation``,
        ``attn_activation``, ``neighbor_embedding``, ``distance_influence``,
        ``vector_cutoff``, ``n_elements``, ``energy_shift``, ``energy_scale``,
        ``species``, ``atomic_energies``); the reference code's key spellings
        are translated by :mod:`xnn.common.config.translate`.

        Parameters
        ----------
        cfg : xnn.common.config.schema.ModelConfig
            The core model config.

        Returns
        -------
        EquivariantTransformer
            Instantiated model.
        """
        from xnn.common.config.coerce import coerce_per_species, coerce_species
        from xnn.common.config.options import model_options

        extra = model_options(cfg)
        species = (coerce_species(extra.get("species"))
                   if extra.get("species") is not None else None)
        return cls(
            n_features=cfg.n_features,
            n_interactions=cfg.n_interactions,
            n_rbf=cfg.n_rbf,
            cutoff=cfg.cutoff,
            num_heads=int(extra.get("num_heads", 8)),
            radial_basis=str(extra.get("radial_basis", "expnorm")),
            trainable_rbf=bool(extra.get("trainable_rbf", False)),
            activation=str(extra.get("activation", "silu")),
            attn_activation=str(extra.get("attn_activation", "silu")),
            neighbor_embedding=bool(extra.get("neighbor_embedding", True)),
            distance_influence=str(extra.get("distance_influence", "both")),
            vector_cutoff=bool(extra.get("vector_cutoff", True)),
            n_elements=int(extra.get("n_elements", 100)),
            energy_shift=float(extra.get("energy_shift", 0.0)),
            energy_scale=float(extra.get("energy_scale", 1.0)),
            species=species,
            atomic_energies=coerce_per_species(
                extra.get("atomic_energies"), species or [], "atomic_energies"),
        )
