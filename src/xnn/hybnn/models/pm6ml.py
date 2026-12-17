"""PM6-ML: PM6 with D3 dispersion and a machine-learned correction.

Novacek and Rezac, J. Chem. Theory Comput. 21, 678 (2025). The energy is the sum::

    E = E_PM6 + E_D3 + E_ML

* ``E_PM6``: the PM6 heat of formation (:class:`~xnn.sqmnn.models.methods.PM6`);
* ``E_D3``: D3 with rational damping and the three-body term, with the parameters of
  wB97M-D3BJ (``s8 = 0.3908``, ``a1 = 0.566``, ``a2 = 3.128``, ``s9 = 1``);
* ``E_ML``: an equivariant transformer (:class:`~xnn.trfnn.models.et.EquivariantTransformer`)
  with a 5 Angstrom cutoff, trained on the difference between the wB97M-D3BJ and the PM6-D3
  energies and forces.

The correction sees the elements only; the total charge and the spin enter through PM6.
The published correction covers H, Li, C, N, O, F, Na, Mg, P, S, Cl, K, Ca, Br and I.

A periodic cell is evaluated at the Gamma point: PM6 with its lattice sums (``lattice_sum`` and
``lattice_cutoff`` of :class:`~xnn.sqmnn.models.methods.PM6`), D3 and the correction over the
periodic images within their cutoffs.

The authors distribute the published correction under the Academic Software License (no
commercial use). xnn does not ship it: ``PM6ML.from_pretrained("pm6-ml")`` downloads it on
first use and states the terms. :func:`correction_from_checkpoint` reads such a TorchMD-Net
checkpoint into an :class:`~xnn.trfnn.models.et.EquivariantTransformer`.
"""
import re
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import torch
from torch import Tensor, nn

from xnn.common.data import AtomicGraph
from xnn.common.models.base import InteratomicPotential
from xnn.common.models.d3 import DFTD3, d3_options_from_extra
from xnn.common.models.dispersion import DispersionCorrection
from xnn.common.models.hub import ModelFormat, register_format
from xnn.common.models.registry import register_model
from xnn.sqmnn.common.constants import EV_TO_KCAL
from xnn.sqmnn.models.methods import PM6
from xnn.trfnn.models.et import EquivariantTransformer

#: The D3 parameters of PM6-ML (those of wB97M-D3BJ, with the three-body term).
D3_PARAMETERS = {"damping": "bj", "s6": 1.0, "s8": 0.3908, "a1": 0.566, "a2": 3.128, "s9": 1.0}
#: The elements of the published correction and the rows of its atom-type embedding.
ATOM_TYPES = {1: 10, 3: 14, 6: 3, 7: 17, 8: 21, 9: 9, 11: 19, 12: 15, 15: 23, 16: 26, 17: 7, 19: 13, 20: 5,
              35: 1, 53: 12}
#: The elements of the published correction.
ELEMENTS = tuple(sorted(ATOM_TYPES))
#: The architecture of the published correction.
CORRECTION_ARCHITECTURE = {"n_features": 128, "n_interactions": 6, "n_rbf": 64, "cutoff": 5.0, "num_heads": 8,
                           "trainable_rbf": True}
#: eV per kJ/mol, the unit of the published correction's output.
KJ_MOL_TO_EV = 1.0 / (4.184 * EV_TO_KCAL)


def _floating_dtype(module: nn.Module) -> torch.dtype:
    """The dtype of the first floating parameter or buffer of ``module`` (float64 without one)."""
    for t in list(module.parameters()) + list(module.buffers()):
        if t.is_floating_point():
            return t.dtype
    return torch.float64


class _CorrectedPM6(InteratomicPotential):
    """PM6 plus the machine-learned correction (times ``scale``, to eV), which sees the edges within its cutoff.
    PM6 computes in float64, or with ``pure_float32`` in the dtype of the correction."""

    def __init__(self, pm6: PM6, correction: InteratomicPotential, scale: float = 1.0):
        super().__init__()
        self.pm6 = pm6
        self.correction = correction
        self.scale = float(scale)
        self.cutoff = float(correction.cutoff)
        self.node_feature_dim = int(getattr(correction, "node_feature_dim", 0))
        self._pm6()

    def _pm6(self) -> PM6:
        """PM6, told the dtype of the model (which may keep the tables of PM6 in float64: see
        :attr:`~xnn.sqmnn.models.nddo.NDDO.model_dtype`)."""
        self.pm6.model_dtype = _floating_dtype(self.correction)
        return self.pm6

    def forward(self, data: AtomicGraph) -> Dict[str, Tensor]:
        out = dict(self._pm6()(data))
        ml = self.correction(data)
        energy_ml = ml["energy"] * self.scale
        out["energy_pm6"] = out["energy"]
        out["energy_ml"] = energy_ml
        out["energy"] = out["energy"] + energy_ml
        out["node_energy"] = out["node_energy"] + ml["node_energy"] * self.scale
        out["heat_of_formation"] = out["heat_of_formation"] + energy_ml * EV_TO_KCAL
        out["node_features"] = ml["node_features"]
        return out

    def export_core(self) -> nn.Module:
        """The scriptable core of :func:`~xnn.common.deploy.export_torchscript_potential`: PM6's
        (:class:`~xnn.sqmnn.models.export.NDDOExport`) and the correction's, one molecule per call."""
        return _CorrectedPM6Export(self)


class _CorrectedPM6Export(nn.Module):
    """``node_features_energy_charges`` of PM6 plus the correction for one molecule: the correction's
    features, the per-atom energies (eV) and PM6's Mulliken charges. PM6 computes in float64 and the energies
    per atom are float64 (with ``pure_float32`` both in the correction's dtype), the correction in the exported
    potential's dtype; the neighbor list reaches the correction's cutoff."""

    scale: float
    cutoff: float
    pm6_double: bool

    def __init__(self, model: _CorrectedPM6):
        super().__init__()
        # the correction first: the exported potential reads its working dtype from the first parameter
        self.correction = model.correction
        self.pm6 = model._pm6().export_core()
        self.pm6_double = model.pm6.work_dtype() == torch.float64
        self.scale = float(model.scale)
        self.cutoff = float(model.cutoff)
        species = getattr(model.correction, "species", None) or ELEMENTS
        covered = torch.zeros(max(int(z) for z in species) + 1, dtype=torch.bool)
        covered[torch.tensor([int(z) for z in species])] = True
        self.register_buffer("covered", covered.to(model.pm6.element_table.device))

    def node_features_energy_charges(self, atomic_numbers: Tensor, edge_index: Tensor, edge_vec: Tensor,
                                     pos: Tensor, cell: Tensor, pbc: Tensor, total_charge: float,
                                     spin_multiplicity: float) -> Tuple[Tensor, Tensor, Tensor]:
        """The correction's features, the per-atom energies (eV) and the Mulliken charges of one molecule."""
        z = atomic_numbers.long()
        n = self.covered.shape[0]
        if bool((z >= n).any()) or bool((~self.covered[z.clamp(max=n - 1)]).any()):
            raise ValueError("the PM6-ML correction does not cover an element of the structure")
        dtype = edge_vec.dtype
        work = torch.float64 if self.pm6_double else dtype
        _, e_pm6, charges = self.pm6.node_features_energy_charges(
            z, edge_index, edge_vec.to(work), pos.to(work), cell.to(work), pbc, total_charge, spin_multiplicity)
        features, e_ml = self.correction.node_features_energy(z, edge_index, edge_vec)
        return features, e_pm6 + (e_ml * self.scale).to(work), charges.to(dtype)


@register_model("pm6_ml")
class PM6ML(DispersionCorrection):
    """PM6-ML (Novacek & Rezac, J. Chem. Theory Comput. 21, 678, 2025); see the module docstring.

    ``energy`` is the PM6-ML heat of formation in eV and ``heat_of_formation`` the same in
    kcal/mol. The parts are returned as ``energy_pm6``, ``energy_disp`` and ``energy_ml`` (eV),
    beside the outputs of PM6 (charges, dipole, ...) and of the D3 term. PM6 computes in
    float64 whatever the dtype of the model, which is that of the correction and of D3; with
    ``pure_float32`` (see :func:`~xnn.common.models.base.set_pure_float32`) a float32 model computes
    PM6 in float32 as well, with the SCF thresholds of :class:`~xnn.sqmnn.models.nddo.NDDO`. A cast made
    with the option on moves the tables of PM6 to float32 with the model. Set on a model already cast, the
    option leaves them stored in float64 and casts them for every evaluation (the same numbers); a trained
    PM6 parameter then has a float64 gradient, like the parameter.

    Parameters
    ----------
    correction : InteratomicPotential, optional
        The machine-learned correction; by default an untrained
        :class:`~xnn.trfnn.models.et.EquivariantTransformer` with the published architecture
        (128 features, 6 layers, 8 heads, 64 trainable radial functions, 5 Angstrom cutoff).
    pm6 : PM6, optional
        The semiempirical model, by default ``PM6()`` with the published parameters.
    correction_scale : float, optional
        eV per unit of the correction's output, by default 1; the published correction
        predicts kJ/mol (:data:`KJ_MOL_TO_EV`).
    **d3_options
        Options of :class:`~xnn.common.models.d3.DFTD3`; by default :data:`D3_PARAMETERS`.

    Attributes
    ----------
    elements : tuple of int
        The atomic numbers the correction covers.
    """

    def __init__(self, correction: Optional[InteratomicPotential] = None, pm6: Optional[PM6] = None,
                 correction_scale: float = 1.0, **d3_options):
        if correction is None:
            correction = EquivariantTransformer(**CORRECTION_ARCHITECTURE, n_elements=max(ELEMENTS) + 1,
                                                species=ELEMENTS)
        options = dict(D3_PARAMETERS)
        options.update(d3_options)
        super().__init__(DFTD3(**options),
                         _CorrectedPM6(pm6 if pm6 is not None else PM6(), correction, correction_scale))
        self.elements = tuple(getattr(correction, "species", None) or ELEMENTS)

    @property
    def pm6(self) -> PM6:
        """The semiempirical model."""
        return self.model.pm6

    @property
    def correction(self) -> InteratomicPotential:
        """The machine-learned correction."""
        return self.model.correction

    @property
    def d3(self) -> DFTD3:
        """The dispersion term."""
        return self.term

    def forward(self, data: AtomicGraph) -> Dict[str, Tensor]:
        """PM6-ML energies of a batch of molecules or periodic cells; see the class docstring for the outputs."""
        if not torch.jit.is_scripting():
            missing = sorted(set(torch.unique(data.atomic_numbers).tolist()) - set(self.elements))
            if missing:
                raise ValueError(f"the PM6-ML correction does not cover Z = {missing}")
        out = super().forward(data)
        out["heat_of_formation"] = out["heat_of_formation"] + out["energy_disp"] * EV_TO_KCAL
        return out

    def evaluation_scope(self, data: AtomicGraph):
        """The context of an evaluation, its forces included: that of the PM6 part."""
        return self.model.pm6.evaluation_scope(data)

    def _apply(self, fn, recurse=True):
        # PM6 computes in float64 whatever the model's dtype: a cast moves its tables, keeping their values.
        # With pure_float32 it computes in the model's dtype, and its tables are cast like the rest
        kept = [] if self.model.pm6.pure_float32 else [
            (m, name, t.detach().clone()) for m in self.model.pm6.modules()
            for store in (m._parameters, m._buffers) for name, t in store.items()
            if t is not None and t.dtype == torch.float64]
        super()._apply(fn, recurse)
        for m, name, value in kept:
            store = m._parameters if name in m._parameters else m._buffers
            now = store[name]
            if now.dtype != torch.float64:
                now.data = value.to(now.device)
        self.model._pm6()
        return self

    @classmethod
    def from_config(cls, cfg) -> "PM6ML":
        """Build from a :class:`~xnn.common.config.schema.ModelConfig`.

        ``cfg.cutoff``, ``cfg.n_features``, ``cfg.n_interactions``, ``cfg.n_rbf`` and the
        options in ``cfg.extra`` describe the correction (see
        :meth:`~xnn.trfnn.models.et.EquivariantTransformer.from_config`; ``trainable_rbf``,
        ``n_elements`` and ``species`` default to the published correction's). ``extra["pm6"]``
        holds options of :class:`~xnn.sqmnn.models.methods.PM6`, ``extra["d3"]`` options of
        :class:`~xnn.common.models.d3.DFTD3` and ``extra["correction_scale"]`` the unit of the
        correction's output in eV.
        """
        from xnn.common.config import ModelConfig
        from xnn.common.config.options import ModelOptions, model_options, warn_ignored

        extra = model_options(cfg)
        pm6_options = ModelOptions(extra.get("pm6") or {})
        pm6 = PM6.from_config(ModelConfig(name="pm6", extra=pm6_options))
        warn_ignored("model 'pm6_ml', option 'pm6'", pm6_options.unread())
        d3 = dict(extra.get("d3") or {})
        d3_options = d3_options_from_extra(d3)
        warn_ignored("model 'pm6_ml', option 'd3'", set(d3) - set(d3_options))
        for key, default in (("trainable_rbf", True), ("n_elements", max(ELEMENTS) + 1),
                             ("species", list(ELEMENTS))):
            extra[key] = extra.get(key, default)
        correction = EquivariantTransformer.from_config(ModelConfig(
            name="et", cutoff=cfg.cutoff, n_features=cfg.n_features, n_interactions=cfg.n_interactions,
            n_rbf=cfg.n_rbf, extra=extra))
        return cls(correction, pm6, float(extra.get("correction_scale", 1.0)), **d3_options)


def _hyperparameters(hp: dict) -> dict:
    """The :class:`~xnn.trfnn.models.et.EquivariantTransformer` options of a TorchMD-Net checkpoint."""
    if hp.get("model") != "equivariant-transformer":
        raise ValueError(f"expected an equivariant-transformer checkpoint, got {hp.get('model')!r}")
    if hp.get("output_model", "Scalar") not in ("Scalar", "EquivariantScalar"):
        raise ValueError(f"unsupported output model {hp.get('output_model')!r}")
    if hp.get("prior_model") or hp.get("charge") or hp.get("spin"):
        raise ValueError("checkpoints with priors, charges or spins are not PM6-ML corrections")
    if float(hp.get("cutoff_lower", 0.0)) != 0.0:
        raise ValueError("a nonzero lower cutoff is not supported")
    return {"n_features": int(hp["embedding_dimension"]), "n_interactions": int(hp["num_layers"]),
            "n_rbf": int(hp["num_rbf"]), "cutoff": float(hp["cutoff_upper"]), "num_heads": int(hp["num_heads"]),
            "radial_basis": str(hp.get("rbf_type", "expnorm")), "trainable_rbf": bool(hp["trainable_rbf"]),
            "activation": str(hp.get("activation", "silu")),
            "attn_activation": str(hp.get("attn_activation", "silu")),
            "neighbor_embedding": bool(hp.get("neighbor_embedding", True)),
            "distance_influence": str(hp.get("distance_influence", "both")),
            "vector_cutoff": bool(hp.get("vector_cutoff", True))}


def convert_state_dict(state: Dict[str, Tensor], n_elements: int) -> Dict[str, Tensor]:
    """Map the weights of a TorchMD-Net PM6-ML correction onto the xnn equivariant transformer.

    The atom-type rows of the two embeddings move to the rows of the atomic numbers
    (:data:`ATOM_TYPES`); the readout's two vector projections of each gated block are stacked.

    Parameters
    ----------
    state : dict of str to Tensor
        The checkpoint's ``state_dict``.
    n_elements : int
        Rows of the xnn embeddings (largest atomic number plus one).

    Returns
    -------
    dict of str to Tensor
        The xnn names and tensors (without the energy scale, shift and references).
    """
    out: Dict[str, Tensor] = {}
    vec: Dict[int, Dict[str, Tensor]] = {}
    for key, value in state.items():
        k = key[len("model."):] if key.startswith("model.") else key
        if k.startswith("representation_model."):
            k = k[len("representation_model."):]
            if k.startswith("distance."):
                continue
            k = k.replace("distance_expansion.", "rbf.").replace("attention_layers.", "layers.")
            if k in ("embedding.weight", "neighbor_embedding.embedding.weight"):
                rows = value.new_zeros((n_elements, value.shape[1]))
                for z, t in ATOM_TYPES.items():
                    rows[z] = value[t]
                value = rows
            out[k] = value
            continue
        m = re.fullmatch(r"output_model\.output_network\.(\d+)\.(vec[12])_proj\.weight", k)
        if m:
            vec.setdefault(int(m.group(1)), {})[m.group(2)] = value
            continue
        m = re.fullmatch(r"output_model\.output_network\.(\d+)\.update_net\.(?:layers\.)?(\d+)\.(weight|bias)", k)
        if m:
            out[f"readout.blocks.{m.group(1)}.net.{m.group(2)}.{m.group(3)}"] = value
            continue
        if k not in ("mean", "std"):
            raise KeyError(f"unexpected checkpoint entry {key!r}")
    for i, pair in vec.items():
        out[f"readout.blocks.{i}.lin_v.weight"] = torch.cat([pair["vec1"], pair["vec2"]])
    return out


def correction_from_checkpoint(path: Union[str, Path]) -> EquivariantTransformer:
    """Read a TorchMD-Net PM6-ML correction (a Lightning checkpoint) into xnn.

    The weights keep their stored dtype. The correction predicts kJ/mol (see
    :data:`KJ_MOL_TO_EV`).

    Parameters
    ----------
    path : str or Path
        The checkpoint file.

    Returns
    -------
    EquivariantTransformer
        The correction in evaluation mode.
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    state = ckpt["state_dict"]
    mean = float(state.get("model.mean", torch.zeros(())).sum())
    std = float(state.get("model.std", torch.ones(())).sum())
    if mean != 0.0:
        raise ValueError("checkpoints with a nonzero mean are not supported")
    n_elements = max(ELEMENTS) + 1
    model = EquivariantTransformer(**_hyperparameters(ckpt["hyper_parameters"]), n_elements=n_elements,
                                   energy_scale=std, species=ELEMENTS)
    weights = convert_state_dict(state, n_elements)
    target = model.state_dict()
    unknown = sorted(set(weights) - set(target))
    if unknown:
        raise KeyError(f"checkpoint weights without an xnn counterpart: {unknown}")
    for name, value in weights.items():
        if value.shape != target[name].shape:
            raise ValueError(f"{name}: shape {tuple(value.shape)} != {tuple(target[name].shape)}")
    dtype = next(iter(weights.values())).dtype
    target.update(weights)
    model.load_state_dict(target)
    return model.to(dtype).eval()


def _config(correction: EquivariantTransformer):
    from xnn.common.config import ModelConfig
    rbf = correction.rbf
    return ModelConfig(name="pm6_ml", cutoff=correction.cutoff, n_features=correction.n_features,
                       n_interactions=correction.n_interactions, n_rbf=rbf.n_rbf,
                       extra={"num_heads": correction.num_heads,
                              "trainable_rbf": isinstance(rbf.means, torch.nn.Parameter),
                              "neighbor_embedding": correction.neighbor_embedding is not None,
                              "distance_influence": correction.distance_influence,
                              "vector_cutoff": correction.vector_cutoff,
                              "n_elements": correction.embedding.num_embeddings,
                              "energy_scale": float(correction.energy_scale), "species": list(ELEMENTS),
                              "correction_scale": KJ_MOL_TO_EV})


def _convert_file(path: Path, head: Optional[str]) -> tuple:
    """The model hub's ``pm6ml`` converter: a published correction -> (PM6-ML model, config)."""
    correction = correction_from_checkpoint(path)
    return PM6ML(correction, correction_scale=KJ_MOL_TO_EV), _config(correction)


def _detect(path: Path) -> bool:
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        return ckpt.get("hyper_parameters", {}).get("model") == "equivariant-transformer"
    except Exception:
        return False


register_format(ModelFormat(name="pm6ml", suffixes=(), convert=_convert_file, detect=_detect))


__all__ = ["PM6ML", "ATOM_TYPES", "ELEMENTS", "D3_PARAMETERS", "CORRECTION_ARCHITECTURE", "KJ_MOL_TO_EV",
           "convert_state_dict", "correction_from_checkpoint"]
