"""Standalone four-head spectrum inference and candidate-ranking submission.

The neural definitions intentionally reproduce the current transformer_v1
checkpoint contract without importing any project module or RDKit. Model weights,
Fourier precision, monotone count heads and fusion semantics match training.
"""

from collections import defaultdict
from collections.abc import Mapping
from contextlib import nullcontext
from copy import deepcopy
from functools import lru_cache
import hashlib
from itertools import islice
import json
import math
from numbers import Integral, Real
from pathlib import Path
import re

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from tqdm.auto import tqdm


_MODEL_HEAD_NAMES = (
    "fingerprint_morgan2048", "fingerprint_morgan_r0_2",
    "fingerprint_morgan_r3", "fingerprint_atom_pair",
)
_MODEL_THRESHOLDS = {
    "fingerprint_morgan_r0_2": (1, 2, 4),
    "fingerprint_morgan_r3": (1, 2),
    "fingerprint_atom_pair": (1, 2, 4, 8),
}
_MODEL_DEFAULTS = {
    "d_model": 1024, "nhead": 16, "num_layers": 16,
    "dim_feedforward": 4096, "dropout": 0.1,
    "fourier_num_periods": 64, "fourier_min_period": 0.01,
    "fourier_max_period": 2000.0, "adduct_embedding_dim": 32,
    "mode_embedding_dim": 8, "relation_dim": 64,
    "fusion_layers": 2, "head_hidden_dim": 1024,
    "max_peaks": 255, "attention_chunk_size": 32,
    "activation_checkpointing": True,
}


def _validated_model_config(model_config):
    """Resolve architecture settings without accepting silently unused options."""
    if model_config is not None and not isinstance(model_config, dict):
        raise TypeError("model_config must be a dictionary or None.")
    supplied = {} if model_config is None else model_config
    unknown = set(supplied).difference(_MODEL_DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown model_config settings: {sorted(unknown)}.")
    result = {**_MODEL_DEFAULTS, **supplied}
    integer_names = set(_MODEL_DEFAULTS).difference({
        "dropout", "fourier_min_period", "fourier_max_period",
        "activation_checkpointing",
    })
    for name in integer_names:
        value = result[name]
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
        result[name] = int(value)
    for name in ("dropout", "fourier_min_period", "fourier_max_period"):
        value = result[name]
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise ValueError(f"{name} must be a finite real number.")
        result[name] = float(value)
    if not 0 <= result["dropout"] < 1:
        raise ValueError("dropout must be in [0, 1).")
    if not 0 < result["fourier_min_period"] < result["fourier_max_period"]:
        raise ValueError("Fourier periods must satisfy 0 < minimum < maximum.")
    if result["d_model"] % result["nhead"]:
        raise ValueError("d_model must be divisible by nhead.")
    if not isinstance(result["activation_checkpointing"], bool):
        raise TypeError("activation_checkpointing must be boolean.")
    return result


def _validated_model_vocabulary(vocabulary):
    """Read fixed head dimensions and ordinal groups without importing RDKit."""
    if not isinstance(vocabulary, dict):
        raise TypeError("vocabulary must be a fingerprint vocabulary dictionary.")
    try:
        result = json.loads(json.dumps(vocabulary, allow_nan=False))
        heads = result["heads"]
        if not isinstance(heads, dict) or set(heads) != set(_MODEL_HEAD_NAMES):
            raise ValueError("vocabulary must contain exactly the four supported heads.")
        for name in _MODEL_HEAD_NAMES:
            spec = heads[name]
            if not isinstance(spec, dict):
                raise ValueError(f"Invalid vocabulary specification for {name}.")
            size = spec["n_bits"]
            if type(size) is not int or size < 1:
                raise ValueError(f"{name} requires a positive n_bits; an empty head cannot be trained.")
            if name == _MODEL_HEAD_NAMES[0]:
                if size != 2048:
                    raise ValueError("fingerprint_morgan2048 must have exactly 2048 bits.")
                continue
            features = spec["features"]
            if not isinstance(features, list) or len(features) != size:
                raise ValueError(f"Feature count disagrees with n_bits for {name}.")
            groups = {}
            expected_width = 3 if name == "fingerprint_atom_pair" else 4
            for feature in features:
                if (not isinstance(feature, list) or len(feature) != expected_width
                        or any(type(value) is not int for value in feature)):
                    raise ValueError(f"Malformed vocabulary feature in {name}.")
                identity, threshold = tuple(feature[:-2]), feature[-2]
                if identity[-1] < 0 or feature[-1] < 1:
                    raise ValueError(f"Invalid environment ID or support in {name}.")
                if name != "fingerprint_atom_pair":
                    allowed_radii = (3,) if name == "fingerprint_morgan_r3" else (0, 1, 2)
                    if identity[0] not in allowed_radii:
                        raise ValueError(f"Wrong Morgan radius in {name}.")
                groups.setdefault(identity, []).append(threshold)
            for thresholds in groups.values():
                expected = _MODEL_THRESHOLDS[name][:len(thresholds)]
                if tuple(thresholds) != expected:
                    raise ValueError(f"Thresholds for each environment must be a sorted prefix in {name}.")
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError(f"Invalid fingerprint vocabulary: {exc}") from exc
    return result


class _MassFourier(nn.Module):
    """Compute precise phase values before returning float32 Fourier features."""

    def __init__(self, config):
        super().__init__()
        periods = torch.logspace(
            math.log10(config["fourier_min_period"]),
            math.log10(config["fourier_max_period"]),
            config["fourier_num_periods"], dtype=torch.float64,
        )
        self.register_buffer("periods", periods)

    def forward(self, values):
        # Casting absolute m/z to fp16/bf16 before this step loses fine mass detail.
        with torch.autocast(device_type=values.device.type, enabled=False):
            phase = values.to(torch.float64).unsqueeze(-1) * (2.0 * math.pi)
            phase = phase / self.periods.to(device=values.device, dtype=torch.float64)
            return torch.cat((torch.sin(phase), torch.cos(phase)), dim=-1).float()


class _MassRelationAttention(nn.Module):
    """Add layer-specific mass biases from shared or freshly encoded relations."""

    def __init__(self, config):
        super().__init__()
        self.nhead = config["nhead"]
        self.width = config["d_model"] // self.nhead
        self.chunk_size = config["attention_chunk_size"]
        self.dropout = config["dropout"]
        self.checkpoint_chunks = config["activation_checkpointing"]
        self.qkv = nn.Linear(config["d_model"], 3 * config["d_model"])
        self.output = nn.Linear(config["d_model"], config["d_model"])
        self.fourier = _MassFourier(config)
        self.relation_mlp = nn.Sequential(
            nn.Linear(2 * config["fourier_num_periods"], config["relation_dim"]),
            nn.GELU(), nn.Linear(config["relation_dim"], self.nhead),
        )

    def build_relation_features(self, masses):
        """Encode one batch once, retaining float32 features without lowering phase precision.

        The temporary float64 phase/trigonometric arrays are bounded by the
        query chunk size. Slice assignment avoids simultaneously retaining a
        list of chunks and a second concatenated full cache. The result is a
        local forward value, never a model buffer or a cross-batch cache.
        Assignment preserves autograd if callers deliberately request mass
        gradients; normal training input masses do not require gradients.
        """
        batch_size, length = masses.shape
        feature_width = 2 * self.fourier.periods.numel()
        encoded = torch.empty(
            (batch_size, length, length, feature_width),
            device=masses.device, dtype=torch.float32,
        )
        for start in range(0, length, self.chunk_size):
            end = min(length, start + self.chunk_size)
            differences = masses[:, start:end, None] - masses[:, None, :]
            encoded[:, start:end] = self.fourier(differences)
        return encoded

    def _attend_encoded_chunk(self, query, key, value, relation_features, padding):
        bias = self.relation_mlp(relation_features).permute(0, 3, 1, 2)
        bias = bias.to(query.dtype).masked_fill(padding[:, None, None, :], float("-inf"))
        return F.scaled_dot_product_attention(
            query, key, value, attn_mask=bias,
            dropout_p=self.dropout if self.training else 0.0,
        )

    def _attend_chunk(self, query, key, value, query_mass, all_mass, padding):
        differences = query_mass.unsqueeze(-1) - all_mass.unsqueeze(-2)
        return self._attend_encoded_chunk(query, key, value, self.fourier(differences), padding)

    def forward(self, values, masses, padding, relation_features=None):
        batch_size, length, dimension = values.shape
        if relation_features is not None:
            expected = (batch_size, length, length, 2 * self.fourier.periods.numel())
            if (relation_features.shape != expected or relation_features.dtype != torch.float32
                    or relation_features.device != values.device):
                raise ValueError("Shared relation features must match this batch and remain float32.")
        qkv = self.qkv(values).reshape(batch_size, length, 3, self.nhead, self.width)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        pieces = []
        for start in range(0, length, self.chunk_size):
            end = min(length, start + self.chunk_size)
            if relation_features is None:
                attend = self._attend_chunk
                arguments = (query[:, :, start:end], key, value, masses[:, start:end], masses, padding)
            else:
                attend = self._attend_encoded_chunk
                arguments = (query[:, :, start:end], key, value, relation_features[:, start:end], padding)
            if self.training and torch.is_grad_enabled() and self.checkpoint_chunks:
                # Recompute learned bias/attention, but reuse the fixed Fourier input.
                piece = checkpoint(attend, *arguments, use_reentrant=False)
            else:
                piece = attend(*arguments)
            pieces.append(piece)
        attended = torch.cat(pieces, dim=2).transpose(1, 2).reshape(batch_size, length, dimension)
        return self.output(attended).masked_fill(padding.unsqueeze(-1), 0)


class _SpectrumRelationBlock(nn.Module):
    """A pre-normalized attention block with no sequence-position encoding."""

    def __init__(self, config):
        super().__init__()
        dimension = config["d_model"]
        self.attention_norm = nn.LayerNorm(dimension)
        self.attention = _MassRelationAttention(config)
        self.feedforward_norm = nn.LayerNorm(dimension)
        self.feedforward = nn.Sequential(
            nn.Linear(dimension, config["dim_feedforward"]), nn.GELU(),
            nn.Dropout(config["dropout"]),
            nn.Linear(config["dim_feedforward"], dimension),
        )
        self.residual_dropout = nn.Dropout(config["dropout"])

    def forward(self, values, masses, padding, relation_features=None):
        values = values + self.residual_dropout(self.attention(
            self.attention_norm(values), masses, padding, relation_features,
        ))
        values = values + self.residual_dropout(self.feedforward(self.feedforward_norm(values)))
        return values.masked_fill(padding.unsqueeze(-1), 0)


class _HeadAttentionPool(nn.Module):
    """Let one fingerprint head query the spectrum's condition and peak tokens."""

    def __init__(self, config):
        super().__init__()
        dimension = config["d_model"]
        self.query = nn.Parameter(torch.empty(1, 1, dimension))
        nn.init.normal_(self.query, std=0.02)
        self.input_norm = nn.LayerNorm(dimension)
        self.attention = nn.MultiheadAttention(
            dimension, config["nhead"], dropout=config["dropout"], batch_first=True,
        )
        self.output_norm = nn.LayerNorm(dimension)

    def forward(self, tokens, padding):
        normalized = self.input_norm(tokens)
        query = normalized[:, :1] + self.query
        pooled, _ = self.attention(query, normalized, normalized, key_padding_mask=padding, need_weights=False)
        return self.output_norm(tokens[:, 0] + pooled[:, 0])


def _v1_bag_layout(bag_index):
    """Build shared fusion indices once, preferably on CPU before transfer."""
    counts = torch.bincount(bag_index)
    n_bags, longest = len(counts), int(counts.max().item())
    order = torch.argsort(bag_index, stable=True)
    starts = counts.cumsum(0) - counts
    positions = torch.arange(len(bag_index), device=bag_index.device) - starts.repeat_interleave(
        counts, output_size=len(bag_index),
    )
    return {
        "counts": counts, "order": order,
        "destinations": bag_index[order] * longest + positions,
        "padding": torch.arange(longest, device=bag_index.device)[None, :] >= counts[:, None],
        "n_bags": n_bags, "max_views": longest,
    }


class _SpectrumBagFusion(nn.Module):
    """Fuse spectra independently within each molecule bag, without an order."""

    def __init__(self, config):
        super().__init__()
        dimension = config["d_model"]
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=dimension, nhead=config["nhead"],
                dim_feedforward=config["dim_feedforward"],
                dropout=config["dropout"], activation="gelu",
                batch_first=True, norm_first=True,
            ) for _ in range(config["fusion_layers"])
        ])
        self.query = nn.Parameter(torch.empty(1, 1, dimension))
        nn.init.normal_(self.query, std=0.02)
        self.input_norm = nn.LayerNorm(dimension)
        self.attention = nn.MultiheadAttention(
            dimension, config["nhead"], dropout=config["dropout"], batch_first=True,
        )
        self.output_norm = nn.LayerNorm(dimension)
        self.activation_checkpointing = config["activation_checkpointing"]

    def forward(self, representations, bag_index, layout=None):
        layout = _v1_bag_layout(bag_index) if layout is None else layout
        counts, order = layout["counts"], layout["order"]
        n_bags, longest = layout["n_bags"], layout["max_views"]
        destinations = layout["destinations"]
        values = representations.new_zeros((n_bags * longest, representations.shape[-1]))
        values = values.index_copy(0, destinations, representations[order])
        values = values.reshape(n_bags, longest, -1)
        padding = layout["padding"]
        for block in self.blocks:
            if self.training and torch.is_grad_enabled() and self.activation_checkpointing:
                values = checkpoint(
                    block, values, src_key_padding_mask=padding, use_reentrant=False,
                )
            else:
                values = block(values, src_key_padding_mask=padding)
            values = values.masked_fill(padding.unsqueeze(-1), 0)
        normalized = self.input_norm(values)
        query = self.query.expand(n_bags, -1, -1)
        pooled, _ = self.attention(query, normalized, normalized, key_padding_mask=padding, need_weights=False)
        mean = values.sum(1) / counts.to(values.dtype).unsqueeze(-1)
        return self.output_norm(mean + pooled[:, 0])


class _FingerprintOutputHead(nn.Module):
    """Predict independent bits or monotone cumulative count logits."""

    def __init__(self, name, specification, config):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(config["d_model"], config["head_hidden_dim"]),
            nn.GELU(), nn.Linear(config["head_hidden_dim"], specification["n_bits"]),
        )
        self.ordinal = name != _MODEL_HEAD_NAMES[0]
        self.depth_count = 0
        if self.ordinal:
            groups = {}
            for position, feature in enumerate(specification["features"]):
                groups.setdefault(tuple(feature[:-2]), []).append(position)
            self.depth_count = max(len(indices) for indices in groups.values()) - 1
            for depth in range(1, self.depth_count + 1):
                current = [indices[depth] for indices in groups.values() if len(indices) > depth]
                previous = [indices[depth - 1] for indices in groups.values() if len(indices) > depth]
                self.register_buffer(f"current_{depth}", torch.tensor(current, dtype=torch.long))
                self.register_buffer(f"previous_{depth}", torch.tensor(previous, dtype=torch.long))

    def forward(self, values):
        # Float32 preserves close ordinal probabilities under mixed precision.
        raw = self.mlp(values).float()
        logits = raw
        for depth in range(1, self.depth_count + 1):
            current = getattr(self, f"current_{depth}")
            previous = getattr(self, f"previous_{depth}")
            updated = logits.index_select(-1, previous) - F.softplus(raw.index_select(-1, current))
            logits = logits.index_copy(-1, current, updated)
        return logits

    def bias_from_frequencies(self, frequencies, eps):
        values = torch.as_tensor(frequencies, dtype=torch.float64, device="cpu")
        if (values.shape != self.mlp[-1].bias.shape or not torch.isfinite(values).all()
                or (values < 0).any() or (values > 1).any()):
            raise ValueError("Each head's bit frequencies must be a finite vector in [0, 1] of its output size.")
        logits = torch.logit(values.clamp(eps, 1 - eps))
        raw_bias = logits.clone()
        for depth in range(1, self.depth_count + 1):
            current = getattr(self, f"current_{depth}").cpu()
            previous = getattr(self, f"previous_{depth}").cpu()
            if (values[current] > values[previous] + 1e-12).any():
                raise ValueError("Cumulative bit frequencies must not increase with the count threshold.")
            gap = (logits[previous] - logits[current]).clamp_min(eps)
            # Stable inverse softplus; tied priors use a tiny positive logit gap.
            raw_bias[current] = gap + torch.log(-torch.expm1(-gap))
        return raw_bias


class FourHeadSpectrumTransformer(nn.Module):
    """Predict four fingerprints for individual spectra and their molecule bags.

    Parameters
    ----------
    vocabulary : dict
        Frozen training fingerprint vocabulary. All four heads must have positive
        dimensions. Ordinal heads use its environment/threshold definitions;
        they preserve P(count >= 4) <= P(count >= 2) <= P(count >= 1).
    adduct_to_id : dict[str, int]
        Training-only adduct mapping with consecutive IDs starting at 1. ID 0
        represents unknown/missing adducts. Polarity uses 0/1/2 for unknown,
        positive and negative respectively, independently of this mapping.
    model_config : dict or None
        Optional overrides of the full architecture dictionary. Defaults are
        1024 dimensions, 16 attention heads and 16 spectrum blocks; each output
        head has independent pooling and two bag-fusion Transformer blocks.
        Mass features use 64 Fourier periods from 0.01 to 2000 Da. A spectrum
        contains at most 255 peaks plus a leading measurement-condition token.

    Notes
    -----
    Peak and pairwise Fourier phases are computed in float64, outside autocast,
    then returned in float32. The fixed pairwise features are built in query
    chunks once per forward and shared by all layers and checkpoint recomputes.
    Each layer still applies its own learned relation MLP. No cache enters a
    checkpoint file or persists across batches. No absolute sequence
    positions are introduced: peak order and within-bag spectrum order do not
    change evaluation predictions, apart from floating-point rounding.

    The four heads share each head's final MLP between single-spectrum and fused
    representations. No labels, source identifiers, instruments or base-peak
    counts enter the model. This class performs no file I/O, sampling or loss
    calculation. A bag must refer to one common target variant when supervised
    with a single fused fingerprint; the data preparation code enforces this.
    """

    def __init__(self, vocabulary, adduct_to_id, *, model_config=None):
        super().__init__()
        self.model_config = _validated_model_config(model_config)
        self.vocabulary = _validated_model_vocabulary(vocabulary)
        if (not isinstance(adduct_to_id, dict)
                or any(not isinstance(name, str) or not name.strip() for name in adduct_to_id)
                or any(type(value) is not int for value in adduct_to_id.values())
                or sorted(adduct_to_id.values()) != list(range(1, len(adduct_to_id) + 1))):
            raise ValueError("adduct_to_id must map nonempty strings to distinct consecutive IDs starting at 1.")
        self.adduct_to_id = deepcopy(adduct_to_id)
        self.head_names = _MODEL_HEAD_NAMES
        self.head_dims = {name: self.vocabulary["heads"][name]["n_bits"] for name in self.head_names}
        config = self.model_config
        dimension = config["d_model"]
        self.fourier = _MassFourier(config)
        self.adduct_embedding = nn.Embedding(len(adduct_to_id) + 1, config["adduct_embedding_dim"])
        self.mode_embedding = nn.Embedding(3, config["mode_embedding_dim"])
        self.token_type_embedding = nn.Embedding(2, dimension)
        self.peak_feature_dim = 4 * config["fourier_num_periods"] + 2
        self.condition_feature_dim = (
            2 * config["fourier_num_periods"] + config["adduct_embedding_dim"]
            + config["mode_embedding_dim"] + 7
        )
        self.peak_mlp = nn.Sequential(
            nn.Linear(self.peak_feature_dim, dimension), nn.GELU(), nn.Linear(dimension, dimension),
        )
        self.condition_mlp = nn.Sequential(
            nn.Linear(self.condition_feature_dim, dimension), nn.GELU(), nn.Linear(dimension, dimension),
        )
        self.blocks = nn.ModuleList([_SpectrumRelationBlock(config) for _ in range(config["num_layers"])])
        self.single_pools = nn.ModuleDict({name: _HeadAttentionPool(config) for name in self.head_names})
        self.bag_fusions = nn.ModuleDict({name: _SpectrumBagFusion(config) for name in self.head_names})
        self.heads = nn.ModuleDict({
            name: _FingerprintOutputHead(name, self.vocabulary["heads"][name], config)
            for name in self.head_names
        })
        self.register_buffer("_output_bias_initialized", torch.tensor(False, dtype=torch.bool))

    @property
    def device(self):
        """Device holding the trainable spectrum projections."""
        return self.peak_mlp[0].weight.device

    @property
    def output_bias_initialized(self):
        """Whether the four final output biases have received training priors."""
        return bool(self._output_bias_initialized.item())

    def initialize_output_bias(self, frequencies, *, eps=1e-6):
        """Initialize final biases from per-head training frequencies, without weights.

        Each cumulative head's raw biases are inverse-transformed so the final
        ordinal logits approximate log(p/(1-p)). Equal threshold frequencies
        use an epsilon-sized logit gap. All heads are checked before mutation.
        This only sets biases; it does not erase learned projection weights.
        """
        if not isinstance(frequencies, dict) or set(frequencies) != set(self.head_names):
            raise ValueError("frequencies must contain exactly the four fingerprint heads.")
        if isinstance(eps, bool) or not isinstance(eps, Real) or not math.isfinite(eps) or not 0 < eps < 0.5:
            raise ValueError("eps must be finite and strictly between 0 and 0.5.")
        biases = {name: self.heads[name].bias_from_frequencies(frequencies[name], float(eps))
                  for name in self.head_names}
        with torch.no_grad():
            for name, value in biases.items():
                bias = self.heads[name].mlp[-1].bias
                bias.copy_(value.to(device=bias.device, dtype=bias.dtype))
            self._output_bias_initialized.fill_(True)

    def _validated_batch(self, batch, *, _prepare_device=None):
        if not isinstance(batch, dict):
            raise TypeError("batch must be a dictionary of tensors.")
        required = ("mzs", "intensities", "peak_mask", "precursor_mz", "adduct_ids",
                    "mode_ids", "collision_features", "peak_counts", "bag_index")
        for name in required:
            if name not in batch or not isinstance(batch[name], torch.Tensor):
                raise ValueError(f"batch[{name!r}] must be a tensor.")
        floating = ("mzs", "intensities", "precursor_mz", "collision_features", "peak_counts")
        if any(not batch[name].is_floating_point() for name in floating):
            raise ValueError("Masses, intensities, collision features and peak counts must be floating tensors.")
        integers = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)
        if any(batch[name].dtype not in integers for name in ("adduct_ids", "mode_ids", "bag_index")):
            raise ValueError("adduct_ids, mode_ids and bag_index must contain integer IDs.")
        if batch["peak_mask"].dtype != torch.bool:
            raise ValueError("peak_mask must be boolean, with True for padding.")
        # Internal training batches are audited on CPU before moving to CUDA.
        # Public GPU batches retain the complete value checks below.
        values = {name: batch[name] for name in required}
        if len({value.device for value in values.values()}) > 1:
            values = {name: value.to(self.device) for name, value in values.items()}
        mzs, padding = values["mzs"], values["peak_mask"]
        if mzs.ndim != 2 or mzs.shape[0] < 1 or not 1 <= mzs.shape[1] <= self.model_config["max_peaks"]:
            raise ValueError("mzs must have shape (N, L), N >= 1 and 1 <= L <= max_peaks.")
        size, length = mzs.shape
        if padding.shape != (size, length) or values["intensities"].shape != (size, length):
            raise ValueError("Peak arrays and peak_mask must have the same (N, L) shape.")
        if padding.all(dim=1).any():
            raise ValueError("Every spectrum must contain at least one unmasked peak.")
        for name in ("precursor_mz", "adduct_ids", "mode_ids", "peak_counts", "bag_index"):
            if values[name].shape != (size,):
                raise ValueError(f"{name} must have shape (N,).")
        if values["collision_features"].shape != (size, 5):
            raise ValueError("collision_features must have shape (N, 5).")
        for name in ("precursor_mz", "collision_features", "peak_counts"):
            if not torch.isfinite(values[name]).all():
                raise ValueError(f"{name} must contain finite values.")
        if (values["precursor_mz"] <= 0).any() or (values["peak_counts"] < (~padding).sum(1)).any():
            raise ValueError("Precursor m/z must be positive and peak_counts must cover all valid peaks.")
        valid_mzs, valid_intensities = mzs[~padding], values["intensities"][~padding]
        if not torch.isfinite(valid_mzs).all() or (valid_mzs <= 0).any():
            raise ValueError("Unmasked fragment m/z must be finite and positive.")
        if (not torch.isfinite(valid_intensities).all() or (valid_intensities < 0).any()
                or (valid_intensities > 1 + 1e-6).any()):
            raise ValueError("Unmasked normalized intensities must be finite and in [0, 1].")
        for name, upper in (("adduct_ids", len(self.adduct_to_id)), ("mode_ids", 2)):
            if (values[name] < 0).any() or (values[name] > upper).any():
                raise ValueError(f"{name} contains an out-of-range category ID.")
            values[name] = values[name].long()
        bag_index = values["bag_index"].long()
        if (bag_index < 0).any() or int(bag_index.max().item()) >= size:
            raise ValueError("bag_index must contain consecutive bag IDs starting at zero.")
        if (torch.bincount(bag_index) == 0).any():
            raise ValueError("bag_index must contain consecutive bag IDs starting at zero.")
        values["bag_index"] = bag_index
        values["bag_layout"] = _v1_bag_layout(bag_index)
        values["mzs"] = mzs.to(torch.float64).masked_fill(padding, 0)
        values["precursor_mz"] = values["precursor_mz"].to(torch.float64)
        values["intensities"] = values["intensities"].float().masked_fill(padding, 0).clamp(0, 1)
        destination = self.device if _prepare_device is None else torch.device(_prepare_device)
        return {
            name: value.to(destination) if isinstance(value, torch.Tensor)
            else {key: item.to(destination) if isinstance(item, torch.Tensor) else item
                  for key, item in value.items()}
            for name, value in values.items()
        }

    def forward(self, batch):
        """Return dictionaries of single-spectrum (N,D) and fused (B,D) logits.

        Input tensors are mzs/intensities/peak_mask (N,L), precursor_mz,
        adduct_ids, mode_ids, peak_counts and bag_index (N,), and
        collision_features (N,5). True peak_mask entries are padding. Masses
        should be supplied as float64 before any mixed-precision conversion.
        Collision columns are mean/min/max eV divided by 100, count divided
        by 10, and a missing flag. Intensities are normalized, without sqrt.
        bag_index identifies contiguous IDs 0..B-1; spectrum order is free.
        Inputs receive complete shape and value checks. CPU tensors are checked
        before transfer so normal inference does not repeat input checks on CUDA.
        """
        values = self._validated_batch(batch)
        masses, intensity = values["mzs"], values["intensities"]
        precursor, padding = values["precursor_mz"], values["peak_mask"]
        with torch.autocast(device_type=self.device.type, enabled=False):
            mass_difference = precursor[:, None] - masses
            intensity_features = torch.stack((
                torch.sqrt(intensity), torch.log1p(1000.0 * intensity) / math.log(1001.0),
            ), dim=-1)
        peak_features = torch.cat((self.fourier(masses), self.fourier(mass_difference), intensity_features), dim=-1)
        peak_tokens = self.peak_mlp(peak_features) + self.token_type_embedding.weight[0]
        peak_tokens = peak_tokens.masked_fill(padding.unsqueeze(-1), 0)
        condition_features = torch.cat((
            self.fourier(precursor), (precursor / 2000.0).float().unsqueeze(-1),
            self.adduct_embedding(values["adduct_ids"]), self.mode_embedding(values["mode_ids"]),
            values["collision_features"].float(),
            (torch.log1p(values["peak_counts"].float()) / math.log(256.0)).unsqueeze(-1),
        ), dim=-1)
        condition = self.condition_mlp(condition_features) + self.token_type_embedding.weight[1]
        tokens = torch.cat((condition[:, None], peak_tokens), dim=1)
        token_masses = torch.cat((precursor[:, None], masses), dim=1)
        token_padding = torch.cat((padding.new_zeros((len(padding), 1)), padding), dim=1)
        # Every spectrum layer uses the same fixed periods and token masses.
        # Keep only the deterministic encoding shared; learned relation MLPs
        # remain separate and are still evaluated independently in every layer.
        relation_features = self.blocks[0].attention.build_relation_features(token_masses)
        for block in self.blocks:
            if self.training and torch.is_grad_enabled() and self.model_config["activation_checkpointing"]:
                tokens = checkpoint(block, tokens, token_masses, token_padding, relation_features, use_reentrant=False)
            else:
                tokens = block(tokens, token_masses, token_padding, relation_features)
        single_logits, fused_logits = {}, {}
        for name in self.head_names:
            single = self.single_pools[name](tokens, token_padding)
            fused = self.bag_fusions[name](single, values["bag_index"], values["bag_layout"])
            single_logits[name] = self.heads[name](single)
            fused_logits[name] = self.heads[name](fused)
        return {"single_logits": single_logits, "fused_logits": fused_logits}


def _submission_device(device=None):
    """Resolve the inference device without silently replacing requested CUDA."""
    result = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    if result.type not in ("cpu", "cuda"):
        raise ValueError("Submission inference supports CPU or CUDA devices.")
    if result.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is not available in this PyTorch environment.")
        if result.index is not None and not 0 <= result.index < torch.cuda.device_count():
            raise ValueError("The requested CUDA device index does not exist.")
    return result


def _check_submission_state(state, expected):
    """Check shapes/dtypes and scan floating weights with bounded temporary memory."""
    if not isinstance(state, Mapping):
        raise ValueError("Checkpoint model_state must be a tensor mapping.")
    if set(state) != set(expected):
        missing, extra = sorted(set(expected) - set(state)), sorted(set(state) - set(expected))
        raise ValueError(f"Checkpoint weight names do not match the model: missing={missing[:5]}, extra={extra[:5]}.")
    for name, tensor in state.items():
        reference = expected[name]
        if (not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided
                or tensor.shape != reference.shape or tensor.dtype != reference.dtype):
            raise ValueError(f"Checkpoint tensor shape or dtype is incompatible: {name}.")
        if tensor.device.type != "cpu":
            raise ValueError(f"Checkpoint tensor was not mapped to CPU: {name}.")
        if tensor.is_floating_point():
            flat = tensor.reshape(-1)
            for start in range(0, flat.numel(), 1_048_576):
                if not torch.isfinite(flat[start:start + 1_048_576]).all():
                    raise ValueError(f"Checkpoint tensor contains NaN or Inf: {name}.")


def _load_submission_checkpoint(checkpoint_path, device=None):
    """Load one transformer_v1 inference model and compact metadata.

    The requested checkpoint's model_state is authoritative. Optimizer state,
    historical best_model_state and RNG state are never retained or loaded into
    a neural network. ZIP-format torch.save checkpoints are memory-mapped;
    constructing on meta avoids allocating a second full model on CPU before
    assign=True installs the saved tensors. Floating weights are checked for
    finiteness in chunks before transfer. This function performs no training.

    Returns (model, metadata). The model is in eval mode; metadata contains no
    model or optimizer tensors. A full training checkpoint and an inference-only
    inherited best.pt are both supported.
    """
    path = Path(checkpoint_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint file does not exist: {path}")
    destination = _submission_device(device)
    try:
        saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except RuntimeError as exc:
        raise ValueError("Could not memory-map this checkpoint. A ZIP-format transformer_v1 torch.save checkpoint is required.") from exc
    if (not isinstance(saved, dict) or saved.get("checkpoint_version") != 1
            or saved.get("module") != "transformer_v1"):
        raise ValueError("This is not a supported transformer_v1 checkpoint.")
    required = {"model_state", "model_config", "vocabulary", "adduct_to_id", "training_config", "epoch"}
    if not required.issubset(saved):
        raise ValueError(f"Missing checkpoint fields: {sorted(required - set(saved))}.")
    if type(saved["epoch"]) is not int or saved["epoch"] < 1:
        raise ValueError("Checkpoint epoch must be a positive integer.")
    if not isinstance(saved["training_config"], dict):
        raise ValueError("Checkpoint training_config must be a dictionary.")
    vocabulary = saved["vocabulary"]
    if not isinstance(vocabulary, dict) or type(vocabulary.get("schema_version")) is not int or vocabulary["schema_version"] != 1:
        raise ValueError("Checkpoint fingerprint vocabulary schema_version must be 1.")
    try:
        payload = json.dumps({name: value for name, value in vocabulary.items() if name != "vocabulary_id"},
                             sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("Checkpoint vocabulary must be finite JSON data.") from exc
    if vocabulary.get("vocabulary_id") != hashlib.sha256(payload.encode("utf-8")).hexdigest():
        raise ValueError("Checkpoint vocabulary checksum does not match its complete contents.")
    metadata_fields = ("checkpoint_version", "module", "model_config", "vocabulary",
                       "adduct_to_id", "training_config", "epoch")
    metadata = {name: deepcopy(saved[name]) for name in metadata_fields}
    # Constructor only needs dimensions/indices, so its large Linear parameters
    # can remain unallocated until the memory-mapped state is assigned below.
    with torch.device("meta"):
        model = FourHeadSpectrumTransformer(vocabulary, saved["adduct_to_id"], model_config=saved["model_config"])
    state = saved["model_state"]
    _check_submission_state(state, model.state_dict())
    model.load_state_dict(state, strict=True, assign=True)
    model.to(destination).eval()
    # Drop full checkpoint objects before returning. On CPU, mapped model tensors
    # keep only their own storages alive; unrelated optimizer pages stay unused.
    del state, saved
    return model, metadata




# Standalone candidate validation, mass windows and four-head ranking.
_SUBMISSION_HEAD_NAMES = _MODEL_HEAD_NAMES
_SUBMISSION_THRESHOLDS = _MODEL_THRESHOLDS


def _candidate_json_text(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def _validate_candidate_vocabulary(value):
    """Validate the complete frozen four-head manifest without importing RDKit."""
    if isinstance(value, (str, Path)):
        with Path(value).open(encoding="utf-8") as handle:
            value = json.load(handle)
    if not isinstance(value, dict):
        raise TypeError("vocabulary must be a fingerprint manifest dictionary or JSON path.")
    try:
        result = json.loads(_candidate_json_text(value))
        checksum = hashlib.sha256(_candidate_json_text({
            name: item for name, item in result.items() if name != "vocabulary_id"
        }).encode("utf-8")).hexdigest()
        if result["vocabulary_id"] != checksum:
            raise ValueError("Fingerprint vocabulary checksum does not match its complete contents.")
        if type(result["schema_version"]) is not int or result["schema_version"] != 1:
            raise ValueError("Unsupported fingerprint vocabulary schema_version.")
        if not isinstance(result["rdkit_version"], str) or not result["rdkit_version"].strip():
            raise ValueError("The vocabulary must record its RDKit generation version.")
        expected_config = {
            "morgan": {"radius": 3, "includeChirality": False, "useBondTypes": True,
                       "includeRingMembership": True, "onlyNonzeroInvariants": False,
                       "includeRedundantEnvironments": False, "countSimulation": False,
                       "numBitsPerFeature": 1},
            "morgan2048": {"radius": 2, "fpSize": 2048, "countSimulation": False, "bitorder": "big"},
            "atom_pair": {"minDistance": 1, "maxDistance": 30, "includeChirality": False,
                          "use2D": True, "countSimulation": False},
            "thresholds": {name: list(values) for name, values in _SUBMISSION_THRESHOLDS.items()},
            "storage": {_SUBMISSION_HEAD_NAMES[0]: "packed_bytes_big", **{
                name: "sorted_uint32_on_indices" for name in _SUBMISSION_HEAD_NAMES[1:]}},
            "structure_frequency": "unique_key_any_variant_reaches_threshold",
            "morgan_feature_identity": "radius_and_sparse_id",
        }
        if result["config"] != expected_config:
            raise ValueError("Vocabulary fingerprint definitions or storage formats are incompatible.")
        minimum = result["min_structure_frequency"]
        n_structures = result["fit_summary"]["n_structures"]
        if type(minimum) is not int or minimum < 1 or type(n_structures) is not int or n_structures < 1:
            raise ValueError("Invalid vocabulary structure-frequency metadata.")
        if set(result["heads"]) != set(_SUBMISSION_HEAD_NAMES):
            raise ValueError("The vocabulary must contain exactly the four supported fingerprint heads.")
        for name in _SUBMISSION_HEAD_NAMES:
            spec = result["heads"][name]
            dimension, features = spec["n_bits"], spec["features"]
            if type(dimension) is not int or not 0 < dimension <= np.iinfo(np.int32).max:
                raise ValueError(f"All four heads need a positive dimension: {name}.")
            if not isinstance(features, list):
                raise ValueError(f"Invalid feature list for {name}.")
            if name == _SUBMISSION_HEAD_NAMES[0]:
                if dimension != 2048 or features != []:
                    raise ValueError("The packed Morgan head must contain exactly 2048 bits.")
                continue
            if len(features) != dimension:
                raise ValueError(f"Feature count and output dimension disagree for {name}.")
            previous = None
            support = {}
            for feature in features:
                width = 3 if name == _SUBMISSION_HEAD_NAMES[3] else 4
                if not isinstance(feature, list) or len(feature) != width or any(type(x) is not int for x in feature):
                    raise ValueError(f"Malformed feature record in {name}.")
                identity, threshold, frequency = tuple(feature[:-2]), feature[-2], feature[-1]
                if not 0 <= identity[-1] <= np.iinfo(np.uint32).max or threshold not in _SUBMISSION_THRESHOLDS[name]:
                    raise ValueError(f"Invalid environment identifier or threshold in {name}.")
                if name != _SUBMISSION_HEAD_NAMES[3] and identity[0] not in ((3,) if name == _SUBMISSION_HEAD_NAMES[2] else (0, 1, 2)):
                    raise ValueError(f"Wrong Morgan radius in {name}.")
                feature_key = (*identity, threshold)
                if previous is not None and feature_key <= previous:
                    raise ValueError(f"Features must be sorted and unique in {name}.")
                if not minimum <= frequency <= n_structures:
                    raise ValueError(f"Invalid feature structure frequency in {name}.")
                for lower in _SUBMISSION_THRESHOLDS[name]:
                    if lower < threshold and support.get((*identity, lower), -1) < frequency:
                        raise ValueError(f"Missing/inconsistent cumulative thresholds in {name}.")
                support[feature_key] = frequency
                previous = feature_key
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError(f"Malformed fingerprint vocabulary: {exc}") from exc
    return result


@lru_cache(maxsize=1)
def _adduct_shifts():
    """Frozen neutral-atom shifts and signed charges, matching training masses.

    Values are the same float constants used by the earlier standalone submitter
    (RDKit 2026.03.3 most-common-isotope masses). They require no RDKit runtime.
    All supported ions are singly charged monomers.
    """
    h, c, n, o = 1.007825032, 12.0, 14.003074, 15.99491462
    water = 2 * h + o
    formic_acid = c + 2 * h + 2 * o
    return {
        "[M+H]+": (h, 1), "[M+NH4]+": (n + 4 * h, 1),
        "[M-H2O+H]+": (-water + h, 1), "[M-2H2O+H]+": (-2 * water + h, 1),
        "[M+Na]+": (22.98976928, 1), "[M+K]+": (38.96370668, 1),
        "[M-H]-": (-h, -1), "[M-H2O-H]-": (-water - h, -1),
        "[M+CH2O2-H]-": (formic_acid - h, -1), "[M+Cl]-": (34.96885268, -1),
    }


def _neutral_mass(precursor_mz, adduct):
    """Infer a positive neutral monoisotopic mass, including electron correction."""
    mz = _candidate_positive_number(precursor_mz, "precursor_mz")
    if not isinstance(adduct, str) or adduct not in _adduct_shifts():
        raise ValueError(f"Unsupported submission adduct: {adduct!r}.")
    delta, charge = _adduct_shifts()[adduct]
    mass = (mz - delta) + charge * 0.000548579909065
    if not math.isfinite(mass) or mass <= 0:
        raise ValueError("Inferred neutral mass must be finite and positive.")
    return mass


def _candidate_positive_number(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite positive number.")
    try:
        value = float(value)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite positive number.") from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number.")
    return value


def _candidate_head_weights(value):
    """Use raw head coefficients; never divide by dimensions or active-bit counts."""
    if value is None:
        return np.ones(4, dtype=np.float64)
    if isinstance(value, Mapping):
        if set(value) != set(_SUBMISSION_HEAD_NAMES):
            raise ValueError("head_weights must contain exactly the four fingerprint head names.")
        value = [value[name] for name in _SUBMISSION_HEAD_NAMES]
    raw = np.asarray(value)
    if raw.shape != (4,) or raw.dtype.kind not in "iuf":
        raise ValueError("head_weights must contain four numeric coefficients.")
    weights = raw.astype(np.float64)
    if not np.isfinite(weights).all() or (weights < 0).any() or not (weights > 0).any():
        raise ValueError("head_weights must be finite, nonnegative and not all zero.")
    return weights


class _CandidateValidationError(ValueError):
    """Collect all malformed candidate rows before refusing to rank the library."""

    def __init__(self, issues):
        self.candidate_issues = issues
        self.df_issues = pd.DataFrame(issues, columns=["row_position", "row_index", "field", "message"])
        positions = sorted({item["row_position"] for item in issues})
        super().__init__(f"Invalid candidate data in {len(positions)} rows; row positions include {positions[:10]}. Inspect exception.df_issues.")


class _CandidateIndex:
    """Validate compact four-head labels and rank every mass-matched variant.

    Only the Morgan-2048 labels of the current scoring chunk are unpacked.
    Expanded heads remain sparse: a binary fingerprint dot product is exactly
    the sum of logits at its active indices. Input arrays are shared when their
    storage is already uint32; callers must not mutate them during prediction.
    Missing candidate vocabulary metadata is exposed through vocabulary_verified
    and must be handled by the outer submission policy. Present metadata is
    always validated and must match the model, even when dimensions match.
    """

    def __init__(self, frame, vocabulary, *, smiles_col="cleaned_smiles",
                 key_col="cleaned_inchikey14", mass_col="exact_mass",
                 head_weights=None, score_chunk_size=1024, show_progress=True):
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("df_candidate must be a pandas DataFrame.")
        if not frame.columns.is_unique:
            raise ValueError("Candidate column names must be unique.")
        if len({smiles_col, key_col, mass_col}) != 3 or any(
            not isinstance(name, str) or not name for name in (smiles_col, key_col, mass_col)
        ):
            raise ValueError("Candidate SMILES/key/mass column names must be distinct nonempty strings.")
        required = (smiles_col, key_col, mass_col, *_SUBMISSION_HEAD_NAMES)
        missing = [name for name in required if name not in frame]
        if missing:
            raise KeyError(f"Missing candidate columns: {missing}.")
        if isinstance(score_chunk_size, (bool, np.bool_)) or not isinstance(score_chunk_size, Integral) or score_chunk_size < 1:
            raise ValueError("score_chunk_size must be a positive integer.")
        if not isinstance(show_progress, bool):
            raise TypeError("show_progress must be boolean.")
        self.vocabulary = _validate_candidate_vocabulary(vocabulary)
        attached = frame.attrs.get("fingerprint_vocabulary")
        self.vocabulary_verified = attached is not None
        if attached is not None and _validate_candidate_vocabulary(attached)["vocabulary_id"] != self.vocabulary["vocabulary_id"]:
            raise ValueError("Candidate fingerprints and model use different vocabulary definitions.")
        self.dimensions = {name: self.vocabulary["heads"][name]["n_bits"] for name in _SUBMISSION_HEAD_NAMES}
        self.head_weights = _candidate_head_weights(head_weights)
        self.score_chunk_size = int(score_chunk_size)
        self.smiles = frame[smiles_col].to_numpy(dtype=object, copy=True)
        self.keys = frame[key_col].to_numpy(dtype=object, copy=True)
        raw_mass = frame[mass_col].to_numpy(copy=False)
        self.masses = np.empty(len(frame), dtype=np.float64)
        self.labels = {name: frame[name].to_numpy(dtype=object, copy=True) for name in _SUBMISSION_HEAD_NAMES}
        parents = {}
        for name in _SUBMISSION_HEAD_NAMES[1:]:
            parent = np.full(self.dimensions[name], -1, dtype=np.int32)
            last = {}
            for position, feature in enumerate(self.vocabulary["heads"][name]["features"]):
                identity = tuple(feature[:-2])
                parent[position] = last.get(identity, -1)
                last[identity] = position
            parents[name] = parent
        issues = []
        def issue(position, field, message):
            issues.append({"row_position": int(position), "row_index": frame.index[position],
                           "field": field, "message": message})
        for position in tqdm(range(len(frame)), desc="Audit candidates", unit="candidate", disable=not show_progress):
            smiles, key, mass = self.smiles[position], self.keys[position], raw_mass[position]
            if (not isinstance(smiles, str) or not smiles or any(c.isspace() or c == ";" for c in smiles)):
                issue(position, smiles_col, "Expected a nonempty cleaned SMILES without whitespace or semicolons.")
            if not isinstance(key, str) or re.fullmatch(r"[A-Z]{14}", key) is None:
                issue(position, key_col, "Expected exactly 14 uppercase InChIKey letters.")
            try:
                self.masses[position] = _candidate_positive_number(mass, "Exact mass")
            except ValueError as exc:
                issue(position, mass_col, str(exc))
            for name in _SUBMISSION_HEAD_NAMES:
                value = self.labels[name][position]
                try:
                    if name == _SUBMISSION_HEAD_NAMES[0]:
                        if not isinstance(value, (bytes, bytearray, memoryview)):
                            raise ValueError("Morgan2048 must contain 256 packed bytes, bitorder='big'.")
                        packed = bytes(value)
                        if len(packed) != 256:
                            raise ValueError("Morgan2048 must contain exactly 256 packed bytes.")
                        self.labels[name][position] = packed
                        continue
                    indices = np.asarray(value)
                    if indices.ndim != 1 or indices.dtype.kind not in "iu":
                        if indices.ndim == 1 and indices.size == 0 and isinstance(value, (list, tuple)):
                            indices = np.empty(0, dtype=np.uint32)
                        else:
                            raise ValueError("Expected a one-dimensional integer array of active bit indices.")
                    if len(indices) and (np.any(indices < 0) or np.any(indices >= self.dimensions[name])
                                         or np.any(indices[1:] <= indices[:-1])):
                        raise ValueError("Active indices must be sorted, unique and within the vocabulary dimension.")
                    indices = indices.astype(np.uint32, copy=False)
                    required_parents = parents[name][indices]
                    required_parents = required_parents[required_parents >= 0]
                    if len(required_parents):
                        locations = np.searchsorted(indices, required_parents)
                        if np.any(locations >= len(indices)) or not np.array_equal(indices[locations], required_parents):
                            raise ValueError("A higher count threshold is active without its lower threshold.")
                    self.labels[name][position] = indices
                except (TypeError, ValueError, OverflowError) as exc:
                    issue(position, name, str(exc))
        if issues:
            raise _CandidateValidationError(issues)
        self.order = np.argsort(self.masses, kind="stable")
        self.sorted_masses = self.masses[self.order]
        self.n_structure_keys = len(set(self.keys))

    @staticmethod
    def _query_masses(query_mass):
        values = np.asarray(query_mass)
        if values.dtype.kind not in "fiu" or values.ndim > 1 or not values.size:
            raise ValueError("Query mass must be a positive scalar or one-dimensional mass list.")
        values = values.astype(np.float64, copy=False).reshape(-1)
        if not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError("Query masses must be finite and positive.")
        return np.unique(values)

    def _mass_positions(self, query_mass, ppm):
        """Return the union of inclusive windows; ppm denominator is query mass."""
        ppm = _candidate_positive_number(ppm, "mass_tolerance_ppm")
        matches = []
        for mass in self._query_masses(query_mass):
            # Python float arithmetic lets very wide finite windows saturate to
            # +/-inf without NumPy overflow warnings; every candidate then fits.
            radius = float(mass) * (ppm * 1e-6)
            lower = np.nextafter(float(mass) - radius, -np.inf)
            upper = np.nextafter(float(mass) + radius, np.inf)
            left = np.searchsorted(self.sorted_masses, lower, side="left")
            right = np.searchsorted(self.sorted_masses, upper, side="right")
            matches.append(self.order[left:right])
        return matches[0] if len(matches) == 1 else np.unique(np.concatenate(matches))

    def _validated_logits(self, logits):
        if not isinstance(logits, Mapping) or set(logits) != set(_SUBMISSION_HEAD_NAMES):
            raise ValueError("Mean logits must contain exactly the four fingerprint heads.")
        result = {}
        for name in _SUBMISSION_HEAD_NAMES:
            values = np.asarray(logits[name], dtype=np.float64)
            if values.shape != (self.dimensions[name],) or not np.isfinite(values).all():
                raise ValueError(f"Mean logits for {name} must be a finite vector of length {self.dimensions[name]}.")
            result[name] = values
        return result

    def _score_positions(self, logits, positions):
        """Yield all scored variants with bounded temporary dense memory."""
        logits = self._validated_logits(logits)
        positions = np.asarray(positions)
        if positions.ndim != 1 or positions.dtype.kind not in "iu" or (
            len(positions) and ((positions < 0).any() or (positions >= len(self.masses)).any())
        ):
            raise ValueError("Candidate positions must be a valid one-dimensional integer array.")
        for start in range(0, len(positions), self.score_chunk_size):
            selected = positions[start:start + self.score_chunk_size]
            packed = np.frombuffer(b"".join(self.labels[_SUBMISSION_HEAD_NAMES[0]][selected]), dtype=np.uint8).reshape(-1, 256)
            binary = np.unpackbits(packed, axis=1, bitorder="big")
            head_scores = np.empty((len(selected), 4), dtype=np.float64)
            with np.errstate(over="ignore", invalid="ignore"):
                head_scores[:, 0] = binary.astype(np.float64) @ logits[_SUBMISSION_HEAD_NAMES[0]]
                for head_number, name in enumerate(_SUBMISSION_HEAD_NAMES[1:], 1):
                    head_scores[:, head_number] = [
                        np.sum(logits[name][self.labels[name][int(position)]], dtype=np.float64)
                        for position in selected
                    ]
                scores = head_scores @ self.head_weights
            if not np.isfinite(head_scores).all() or not np.isfinite(scores).all():
                raise ValueError("Candidate scoring produced nonfinite values.")
            for row, (position, score) in enumerate(zip(selected, scores)):
                position = int(position)
                yield {"key": self.keys[position], "smiles": self.smiles[position],
                       "mass": float(self.masses[position]), "position": position,
                       "score": float(score), "head_scores": {
                           name: float(head_scores[row, i]) for i, name in enumerate(_SUBMISSION_HEAD_NAMES)}}

    def _rank_positions(self, logits, positions):
        """Take maximum variant score per key; deterministic ties use stored SMILES."""
        best = {}
        for item in self._score_positions(logits, positions):
            previous = best.get(item["key"])
            if previous is None or item["score"] > previous["score"] or (
                item["score"] == previous["score"]
                and (item["smiles"], item["mass"], item["position"])
                < (previous["smiles"], previous["mass"], previous["position"])
            ):
                best[item["key"]] = item
        return sorted(best.values(), key=lambda item: (-item["score"], item["key"], item["smiles"]))

    def rank(self, mean_logits, query_mass, ppm=10.0, *, top_k=25,
             on_insufficient="allow", expansion_step_ppm=10.0):
        """Rank all mass matches, returning results and mass-window diagnostics.

        expand selects the smallest window on the grid ppm + n*step containing
        at least top_k distinct keys. Exponential/binary search skips redundant
        intermediate scans but gives the same window as sequential increments.
        It does not truncate candidates before scoring. A library with fewer
        than top_k total keys cannot satisfy expand and raises instead of looping.
        """
        if isinstance(top_k, (bool, np.bool_)) or not isinstance(top_k, Integral) or not 1 <= top_k <= 25:
            raise ValueError("top_k must be an integer in [1, 25].")
        if on_insufficient not in ("allow", "expand"):
            raise ValueError("on_insufficient must be 'allow' or 'expand'.")
        ppm = _candidate_positive_number(ppm, "mass_tolerance_ppm")
        step = _candidate_positive_number(expansion_step_ppm, "expansion_step_ppm")
        queries = self._query_masses(query_mass)
        logits = self._validated_logits(mean_logits)
        positions = self._mass_positions(queries, ppm)
        initial_variants = len(positions)
        initial_keys = len(set(self.keys[positions]))
        effective = ppm
        if initial_keys < top_k and on_insufficient == "expand":
            if self.n_structure_keys < top_k:
                raise ValueError(f"Cannot expand to {top_k} distinct keys: candidate library contains only {self.n_structure_keys}.")
            def window(increment):
                try:
                    tolerance = ppm + increment * step
                except OverflowError as exc:
                    raise ValueError("Required expanded tolerance cannot be represented as a finite number.") from exc
                if not math.isfinite(tolerance):
                    raise ValueError("Required expanded tolerance cannot be represented as a finite number.")
                found = self._mass_positions(queries, tolerance)
                return tolerance, found, len(set(self.keys[found]))
            low, high = 0, 1
            effective, positions, found_keys = window(high)
            while found_keys < top_k:
                low, high = high, high * 2
                effective, positions, found_keys = window(high)
            while low + 1 < high:
                middle = (low + high) // 2
                tolerance, found, count = window(middle)
                if count >= top_k:
                    high, effective, positions = middle, tolerance, found
                else:
                    low = middle
        ranked = self._rank_positions(logits, positions)
        diagnostics = {
            "initial_tolerance_ppm": ppm, "effective_tolerance_ppm": effective,
            "initial_candidate_variants": initial_variants, "initial_candidate_keys": initial_keys,
            "candidate_variants": len(positions), "candidate_keys": len(ranked),
            "returned_candidates": min(int(top_k), len(ranked)), "expanded": effective > ppm,
        }
        return ranked[:int(top_k)], diagnostics



# Query preparation and the public submission workflow. No project imports.

import numpy as np
import pandas as pd
from tqdm.auto import tqdm


class SubmissionInputError(ValueError):
    """Expose all query problems collected before refusing incomplete predictions."""

    def __init__(self, issues):
        self.df_issues = pd.DataFrame(issues)
        count = sum(item.get("severity") == "error" for item in issues)
        super().__init__(f"Submission input contains {count} errors; inspect exception.df_issues. No molecule was silently omitted.")


def _submission_issue(issues, code, message, *, position=None, row_index=None,
                      molecule_id=None, action="mark", severity="warning", **details):
    issues.append({"row_position": position, "row_index": row_index,
                   "molecule_id": molecule_id, "issue_code": code,
                   "action": action, "severity": severity, "message": str(message),
                   "details": details})


def _positive_integer(value, name, *, maximum=None):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must not exceed {maximum}.")
    return int(value)


def _encode_collision_energy(value):
    """Match training eV statistics and missingness, without consulting NCE fields."""
    missing = np.asarray([0, 0, 0, 0, 1], dtype=np.float32)
    if value is None or value is pd.NA:
        return missing, (), None
    if np.isscalar(value) and not isinstance(value, (str, bytes)):
        try:
            if bool(pd.isna(value)):
                return missing, (), None
        except (TypeError, ValueError):
            pass
    try:
        if isinstance(value, (str, bytes, bool, np.bool_)):
            raise ValueError("Collision energy is not a numeric eV value/list.")
        values = np.asarray(value)
        if values.ndim == 0:
            values = values.reshape(1)
        if values.ndim != 1 or values.dtype.kind not in "iuf":
            raise ValueError("Collision energy must be a numeric one-dimensional list.")
        if not values.size:
            return missing, (), None
        values = values.astype(np.float64, copy=False)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("Collision energy contains negative or nonfinite values.")
        mean = float((values / len(values)).sum())
        features = np.asarray([mean / 100, values.min() / 100, values.max() / 100,
                               len(values) / 10, 0], dtype=np.float64)
        if not np.isfinite(features).all() or (np.abs(features) > np.finfo(np.float32).max).any():
            raise ValueError("Collision energy cannot be encoded as float32.")
        return features.astype(np.float32), tuple(sorted(float(x) for x in values)), None
    except (TypeError, ValueError, OverflowError) as exc:
        return missing, (), str(exc)


def _clean_query_peaks(mzs, intensities, precursor, *, max_peaks=255,
                       precursor_margin_da=2.0, relative_intensity_threshold=0.001):
    """Match training cuts/duplicate reduction/top peaks, then normalize and sort."""
    mz, intensity = np.asarray(mzs), np.asarray(intensities)
    if (mz.ndim != 1 or intensity.ndim != 1 or len(mz) != len(intensity)
            or not len(mz) or mz.dtype.kind not in "iuf" or intensity.dtype.kind not in "iuf"):
        raise ValueError("Peak arrays must be nonempty numeric one-dimensional arrays of equal length.")
    mz, intensity = mz.astype(np.float64, copy=False), intensity.astype(np.float64, copy=False)
    counters = {"input_peaks": len(mz)}
    valid = np.isfinite(mz) & (mz > 0) & np.isfinite(intensity)
    counters["invalid_peaks"] = int((~valid).sum())
    mz, intensity = mz[valid], intensity[valid]
    keep = mz <= precursor + precursor_margin_da
    counters["above_precursor_cap"] = int((~keep).sum())
    mz, intensity = mz[keep], intensity[keep]
    keep = intensity > 0
    counters["nonpositive_intensity"] = int((~keep).sum())
    mz, intensity = mz[keep], intensity[keep]
    unique, inverse = np.unique(mz, return_inverse=True)
    maxima = np.zeros(len(unique), dtype=np.float64)
    np.maximum.at(maxima, inverse, intensity)
    counters["duplicate_peaks"] = len(mz) - len(unique)
    mz, intensity = unique, maxima
    keep = intensity >= intensity.max() * relative_intensity_threshold if len(intensity) else np.zeros(0, dtype=bool)
    counters["below_relative_threshold"] = int((~keep).sum())
    mz, intensity = mz[keep], intensity[keep]
    order = np.lexsort((mz, -intensity))
    counters["above_peak_limit"] = max(0, len(order) - max_peaks)
    selected = order[:max_peaks]
    mz, intensity = mz[selected], intensity[selected]
    if not len(mz):
        raise ValueError("Peak processing left no positive-intensity peaks.")
    intensity = intensity / intensity.max()
    order = np.argsort(mz, kind="stable")
    mz, intensity = mz[order], intensity[order]
    counters["output_peaks"] = len(mz)
    return mz, intensity.astype(np.float32), counters


def _prepare_submission_spectra(frame, adduct_to_id, *, max_peaks=255,
                                issues=None, show_progress=True):
    """Audit every query; retain short spectra, never silently omit a molecule."""
    if not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique:
        raise ValueError("Test data must be a DataFrame with unique column names.")
    required = ("molecule_id", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz",
                "adduct", "ionization_mode", "collision_energy_ev")
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise KeyError(f"Missing test columns: {missing}")
    if not len(frame):
        raise ValueError("The test table is empty.")
    issues = [] if issues is None else issues
    records, molecule_lookup, molecules, totals = [], {}, [], defaultdict(int)
    rows = frame[list(required)].itertuples(index=False, name=None)
    for position, values in enumerate(tqdm(rows, total=len(frame), desc="Prepare test spectra", disable=not show_progress)):
        molecule_id, mzs, intensities, precursor, adduct, mode, raw_energy = values
        context = {"position": position, "row_index": frame.index[position], "molecule_id": molecule_id}
        try:
            if (isinstance(molecule_id, (bool, np.bool_))
                    or not isinstance(molecule_id, (str, Integral))
                    or isinstance(molecule_id, str) and not molecule_id.strip()):
                raise ValueError("molecule_id must be a nonempty string or an integer.")
            if not isinstance(adduct, str):
                raise ValueError("Adduct must be one of the ten supported strings.")
            adduct = adduct.strip().replace("\u2212", "-")
            neutral_mass = _neutral_mass(precursor, adduct)
            precursor = float(precursor)
            mode_name = mode.strip().lower() if isinstance(mode, str) else ""
            mode_id = {"positive": 1, "negative": 2}.get(mode_name, 0)
            if (mode_id == 1 and adduct.endswith("-")) or (mode_id == 2 and adduct.endswith("+")):
                raise ValueError("Adduct charge sign conflicts with ionization_mode.")
            mz, intensity, counts = _clean_query_peaks(mzs, intensities, precursor, max_peaks=max_peaks)
        except (TypeError, ValueError, OverflowError) as exc:
            _submission_issue(issues, "invalid_query_spectrum", exc, **context, action="block_prediction", severity="error")
            continue
        for name, count in counts.items():
            totals[name] += int(count)
        if counts["invalid_peaks"]:
            _submission_issue(issues, "invalid_peaks_removed", "Removed individual nonfinite or nonpositive-m/z peaks.",
                              **context, action="remove_peaks", count=counts["invalid_peaks"])
        if len(mz) < 5:
            _submission_issue(issues, "short_spectrum_retained", "Fewer than five peaks remain; retained this query spectrum.",
                              **context, n_peaks=len(mz))
        if mode_id == 0:
            _submission_issue(issues, "unknown_ionization_mode", "Use training unknown mode ID 0.", **context)
        if adduct not in adduct_to_id:
            _submission_issue(issues, "unseen_adduct", "Use training unknown adduct ID 0; exact mass remains calculable.", **context)
        energy, signature, problem = _encode_collision_energy(raw_energy)
        if problem:
            _submission_issue(issues, "invalid_collision_energy", problem, **context, action="set_missing")
        if molecule_id not in molecule_lookup:
            molecule_lookup[molecule_id] = len(molecules)
            molecules.append({"molecule_id": molecule_id, "positions": [], "neutral_masses": []})
        molecule_index = molecule_lookup[molecule_id]
        record_index = len(records)
        molecules[molecule_index]["positions"].append(record_index)
        molecules[molecule_index]["neutral_masses"].append(neutral_mass)
        records.append({"mzs": mz, "intensities": intensity, "precursor_mz": precursor,
                        "adduct_id": adduct_to_id.get(adduct, 0), "mode_id": mode_id,
                        "collision_features": energy, "peak_count": len(mz),
                        "condition": (adduct, mode_id, signature), "row_position": position,
                        "molecule_index": molecule_index})
    if any(item["severity"] == "error" for item in issues):
        raise SubmissionInputError(issues)
    return records, molecules, dict(totals)


def _submission_groups(records, molecules, max_views=8):
    """Round-robin measurement conditions, then partition each molecule exactly once."""
    for molecule_index, molecule in enumerate(molecules):
        by_condition = defaultdict(list)
        for position in molecule["positions"]:
            by_condition[records[position]["condition"]].append(position)
        queues = [by_condition[key] for key in sorted(by_condition)]
        ordered = [queue[offset] for offset in range(max(map(len, queues))) for queue in queues if offset < len(queue)]
        for start in range(0, len(ordered), max_views):
            yield {"molecule_index": molecule_index, "positions": ordered[start:start + max_views]}


def _collate_submission_groups(records, groups):
    """Build training-compatible CPU inputs without structure labels or targets."""
    positions = [position for group in groups for position in group["positions"]]
    selected = [records[position] for position in positions]
    width = max(row["peak_count"] for row in selected)
    masses = np.zeros((len(selected), width), dtype=np.float64)
    intensities = np.zeros((len(selected), width), dtype=np.float32)
    padding = np.ones((len(selected), width), dtype=bool)
    for number, row in enumerate(selected):
        n = row["peak_count"]
        masses[number, :n], intensities[number, :n], padding[number, :n] = row["mzs"], row["intensities"], False
    return {
        "mzs": torch.from_numpy(masses), "intensities": torch.from_numpy(intensities),
        "peak_mask": torch.from_numpy(padding),
        "precursor_mz": torch.tensor([row["precursor_mz"] for row in selected], dtype=torch.float64),
        "adduct_ids": torch.tensor([row["adduct_id"] for row in selected], dtype=torch.long),
        "mode_ids": torch.tensor([row["mode_id"] for row in selected], dtype=torch.long),
        "collision_features": torch.from_numpy(np.stack([row["collision_features"] for row in selected])),
        "peak_counts": torch.tensor([row["peak_count"] for row in selected], dtype=torch.float32),
        "bag_index": torch.tensor([number for number, group in enumerate(groups) for _ in group["positions"]], dtype=torch.long),
    }


def _resolve_candidate_vocabulary(frame, checkpoint_vocabulary, explicit, issues):
    """Use the confirmed checkpoint mapping; reject any contradictory metadata."""
    expected = _validate_candidate_vocabulary(checkpoint_vocabulary)
    manifests = []
    if explicit is not None:
        manifests.append(("candidate_vocabulary", explicit))
    attached = frame.attrs.get("fingerprint_vocabulary")
    if attached is not None:
        manifests.append(("df_candidate.attrs['fingerprint_vocabulary']", attached))
    for origin, value in manifests:
        if _validate_candidate_vocabulary(value)["vocabulary_id"] != expected["vocabulary_id"]:
            raise ValueError(f"{origin} differs from the checkpoint fingerprint vocabulary.")
    attached_ids = [frame.attrs[name] for name in ("fingerprint_vocabulary_id", "vocabulary_id")
                    if frame.attrs.get(name) is not None]
    if any(value != expected["vocabulary_id"] for value in attached_ids):
        raise ValueError("Candidate vocabulary_id differs from the checkpoint fingerprint vocabulary.")
    if not manifests and not attached_ids:
        _submission_issue(issues, "candidate_vocabulary_assumed_from_checkpoint",
                          "Candidate metadata is absent; using the checkpoint vocabulary under the caller's confirmation that both were encoded with the same mapping.",
                          action="use_confirmed_mapping")
    return expected


def predict_submission(
    df_candidate, test_path, checkpoint_path, *, candidate_vocabulary=None,
    prediction_mode="both", mass_tolerance_ppm=10.0, mass_aggregation="union",
    on_insufficient="allow", expansion_step_ppm=10.0, head_weights=None,
    batch_size=2, device=None, amp=False, fusion_max_views=8,
    smiles_col="cleaned_smiles", key_col="cleaned_inchikey14", mass_col="exact_mass",
    score_chunk_size=1024, show_progress=True, verbose=True,
):
    """Predict up to 25 mass-matched distinct structure keys per test molecule.

    Parameters
    ----------
    df_candidate : pandas.DataFrame
        Canonical candidate variants with cleaned_smiles, cleaned_inchikey14,
        exact_mass and the four training fingerprint columns. Morgan2048 uses
        256 big-bitorder bytes; the other heads use sorted positive-bit indices.
        Same-key variants may have different masses, SMILES and fingerprints.
    test_path, checkpoint_path : str or pathlib.Path
        Official test Parquet and a transformer_v1 best.pt checkpoint. The model,
        adduct categories and fingerprint mapping come from this checkpoint.
        Only model_state is loaded; no optimization or chemistry is performed.
    prediction_mode : {'single', 'fused', 'both'}, default 'both'
        Single averages each head's raw logits equally over all spectra of a
        molecule. Fused divides every molecule's spectra into deterministic
        condition-balanced groups of up to fusion_max_views (default 8), then
        averages group logits equally, including a short final group. Both is
        0.5 * single_mean + 0.5 * fused_mean, separately for each head.
    mass_tolerance_ppm : float, default 10
        Inclusive tolerance abs(candidate_mass-query_mass)/query_mass*1e6.
        There is no cap on the number of matched candidates scored.
    mass_aggregation : {'union', 'median'}, default 'union'
        Union accepts candidates within ANY individual spectrum's neutral-mass
        window. All spectra still contribute to the molecule's logits. Median
        is an explicit alternative using one median mass. Electron correction
        and frozen training atomic masses are included without requiring RDKit.
    on_insufficient : {'allow', 'expand'}, default 'allow'
        Allow returns fewer than 25 distinct keys, including an empty string for
        zero matches. Expand increases the common ppm tolerance on a configurable
        grid until at least 25 distinct keys match; it then scores ALL matches.
        An entire pool with fewer than 25 keys cannot satisfy expand and raises.
        The final tolerance and candidate counts are recorded for every query.
    expansion_step_ppm : float, default 10
        Grid increment for expand, e.g. 10, 20, 30 ppm from a 10 ppm start.
    head_weights : four-value sequence/dict or None
        None gives each raw fingerprint-dot-logits score weight 1. Other values
        must be finite, nonnegative and not all zero. No per-bit normalization,
        sigmoid, thresholding or learned ranking calibration is applied.
    candidate_vocabulary : dict, JSON path or None
        Optional provenance check. Supplied or attached manifests/IDs must match
        the checkpoint. When no candidate metadata exists, None uses the caller's
        confirmation that these precomputed fingerprints share the checkpoint's
        vocabulary, and records this assumption. Fingerprints are not recalculated.
    batch_size : int, default 2
        Number of spectrum groups per model call, not number of individual rows.
        Batch boundaries never change the molecule averaging weights.
    device, amp : optional device, bool
        None chooses CUDA when available. Default amp=False uses full precision;
        True enables CUDA bfloat16 when supported, otherwise float16. Fourier
        phase computation remains float64. CPU runs float32 projections.
    fusion_max_views : int, default 8
        At most eight real spectra per fusion group. Each input spectrum is used
        exactly once; no duplicated padding spectra are created.
    smiles_col, key_col, mass_col : str
        Explicit candidate column mapping; existing canonical SMILES are reused.
    score_chunk_size : int, default 1024
        Controls temporary scoring memory only, never the candidate pool size.
    show_progress, verbose : bool
        Show preparation/inference progress and print final counts.

    Returns
    -------
    dfresult : pandas.DataFrame
        Exactly molecule_id and smiles, in first test occurrence order. Answers
        contain up to 25 semicolon-separated SMILES sorted by descending score.
        Each key takes its highest-scoring MASS-MATCHED variant; ties within a
        key use SMILES/mass/row position, and tied keys use lexical key order.
        attrs['issues'], ['molecule_diagnostics'], ['ranking_diagnostics'] and
        ['inference_summary'] explain processing without adding output columns.
        This is a ranked submission, not a measured MRR (test labels are unknown).

    Notes
    -----
    Peaks above precursor+2 Da and nonpositive intensities are removed; exact-m/z
    duplicates use maximum intensity. The 0.1% threshold uses the surviving base
    peak, followed by strongest 255 and max normalization, matching train cleaning.
    Remaining peaks are sorted by m/z. Short nonempty spectra are retained. Invalid
    individual peaks are removed and reported; invalid array layouts, metadata or
    empty processed spectra block prediction and expose exception.df_issues.
    Only collision_energy_ev is encoded. No truth structure, source, instrument
    or base-peak count enters the model. Input frames are not mutated; no files
    are written and no Kaggle upload occurs. This file can be imported by itself.
    """
    if not isinstance(df_candidate, pd.DataFrame):
        raise TypeError("df_candidate must be a pandas DataFrame.")
    batch_size = _positive_integer(batch_size, "batch_size")
    fusion_max_views = _positive_integer(fusion_max_views, "fusion_max_views", maximum=8)
    score_chunk_size = _positive_integer(score_chunk_size, "score_chunk_size")
    for name, value in (("amp", amp), ("show_progress", show_progress), ("verbose", verbose)):
        if not isinstance(value, bool):
            raise TypeError(f"{name} must be boolean.")
    if prediction_mode not in {"single", "fused", "both"}:
        raise ValueError("prediction_mode must be single, fused or both.")
    if mass_aggregation not in {"union", "median"}:
        raise ValueError("mass_aggregation must be union or median.")
    if on_insufficient not in {"allow", "expand"}:
        raise ValueError("on_insufficient must be allow or expand.")
    for name, value in (("mass_tolerance_ppm", mass_tolerance_ppm), ("expansion_step_ppm", expansion_step_ppm)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive.")
    issues = []
    model, metadata = _load_submission_checkpoint(checkpoint_path, device=device)
    if model.model_config["max_peaks"] != 255:
        raise ValueError("This submission contract requires a checkpoint with max_peaks=255.")
    vocabulary = _resolve_candidate_vocabulary(df_candidate, metadata["vocabulary"], candidate_vocabulary, issues)
    candidate_index = _CandidateIndex(df_candidate, vocabulary, smiles_col=smiles_col, key_col=key_col,
                                      mass_col=mass_col, head_weights=head_weights,
                                      score_chunk_size=score_chunk_size, show_progress=show_progress)
    frame = pd.read_parquet(Path(test_path))
    records, molecules, peak_statistics = _prepare_submission_spectra(
        frame, model.adduct_to_id, max_peaks=255, issues=issues, show_progress=show_progress)
    total_groups = sum(math.ceil(len(item["positions"]) / fusion_max_views) for item in molecules)
    iterator = iter(_submission_groups(records, molecules, fusion_max_views))
    pending, answers, diagnostics, ranking = {}, [None] * len(molecules), [], []
    dtype = torch.bfloat16 if model.device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    progress = tqdm(total=total_groups, desc=f"Predict {prediction_mode}", unit="group", disable=not show_progress)
    try:
        with torch.inference_mode():
            while True:
                groups = list(islice(iterator, batch_size))
                if not groups:
                    break
                batch = _collate_submission_groups(records, groups)
                context = torch.autocast(device_type="cuda", dtype=dtype) if amp and model.device.type == "cuda" else nullcontext()
                with context:
                    outputs = model(batch)
                required_branches = ("single_logits", "fused_logits") if prediction_mode == "both" else (
                    "single_logits" if prediction_mode == "single" else "fused_logits",)
                host = {}
                for branch in required_branches:
                    host[branch] = {}
                    expected_rows = len(batch["mzs"]) if branch == "single_logits" else len(groups)
                    for head in _MODEL_HEAD_NAMES:
                        value = outputs[branch][head].detach().float().cpu().numpy().astype(np.float64)
                        if value.shape != (expected_rows, model.head_dims[head]) or not np.isfinite(value).all():
                            raise ValueError(f"Nonfinite or incorrectly shaped model prediction: {branch}/{head}.")
                        host[branch][head] = value
                start = 0
                for group_number, group in enumerate(groups):
                    molecule_index = group["molecule_index"]
                    molecule = molecules[molecule_index]
                    count = len(group["positions"])
                    if molecule_index not in pending:
                        pending[molecule_index] = {"n_spectra": 0, "n_groups": 0,
                            **{branch: {head: np.zeros(model.head_dims[head], dtype=np.float64)
                                        for head in _MODEL_HEAD_NAMES} for branch in required_branches}}
                    accumulator = pending[molecule_index]
                    accumulator["n_spectra"] += count
                    accumulator["n_groups"] += 1
                    for branch in required_branches:
                        for head in _MODEL_HEAD_NAMES:
                            values = host[branch][head]
                            accumulator[branch][head] += (values[start:start + count].sum(axis=0)
                                                          if branch == "single_logits" else values[group_number])
                    start += count
                    if accumulator["n_spectra"] != len(molecule["positions"]):
                        continue
                    mean_logits = {}
                    for head in _MODEL_HEAD_NAMES:
                        single = accumulator["single_logits"][head] / accumulator["n_spectra"] if "single_logits" in accumulator else None
                        fused = accumulator["fused_logits"][head] / accumulator["n_groups"] if "fused_logits" in accumulator else None
                        mean_logits[head] = single if prediction_mode == "single" else fused if prediction_mode == "fused" else (single + fused) / 2
                    masses = np.asarray(molecule["neutral_masses"], dtype=np.float64)
                    query_mass = masses if mass_aggregation == "union" else float(np.median(masses))
                    ranked, detail = candidate_index.rank(mean_logits, query_mass, mass_tolerance_ppm,
                                                          top_k=25, on_insufficient=on_insufficient,
                                                          expansion_step_ppm=expansion_step_ppm)
                    answers[molecule_index] = {"molecule_id": molecule["molecule_id"],
                                               "smiles": ";".join(item["smiles"] for item in ranked)}
                    detail = {"molecule_id": molecule["molecule_id"], "n_spectra": accumulator["n_spectra"],
                              "n_fusion_groups": accumulator["n_groups"], "query_masses": masses.tolist(),
                              "mass_aggregation": mass_aggregation, **detail}
                    diagnostics.append(detail)
                    ranking.extend({"molecule_id": molecule["molecule_id"], "rank": number + 1, **item}
                                   for number, item in enumerate(ranked))
                    if len(ranked) < 25:
                        _submission_issue(issues, "insufficient_candidates", "Returned all available distinct mass-matched keys.",
                                          molecule_id=molecule["molecule_id"], action="return_short_list", count=len(ranked))
                    if detail["expanded"]:
                        _submission_issue(issues, "mass_window_expanded", "Expanded all query mass windows to obtain at least 25 distinct keys.",
                                          molecule_id=molecule["molecule_id"], action="expand_mass_window",
                                          initial_ppm=float(mass_tolerance_ppm), effective_ppm=detail["effective_tolerance_ppm"])
                    del pending[molecule_index]
                progress.update(len(groups))
                del outputs, host, batch
    finally:
        progress.close()
    if pending or any(answer is None for answer in answers):
        raise RuntimeError("Inference did not cover every spectrum/molecule exactly once.")
    result = pd.DataFrame(answers, columns=["molecule_id", "smiles"])
    result.attrs["issues"] = issues
    result.attrs["molecule_diagnostics"] = diagnostics
    result.attrs["ranking_diagnostics"] = ranking
    result.attrs["inference_summary"] = {
        "input_spectra": len(frame), "output_molecules": len(result),
        "prediction_mode": prediction_mode, "mass_aggregation": mass_aggregation,
        "mass_tolerance_ppm": float(mass_tolerance_ppm), "on_insufficient": on_insufficient,
        "expansion_step_ppm": float(expansion_step_ppm), "fusion_max_views": fusion_max_views,
        "head_weights": dict(zip(_MODEL_HEAD_NAMES, candidate_index.head_weights.tolist())),
        "vocabulary_id": vocabulary["vocabulary_id"], "checkpoint_epoch": metadata["epoch"],
        "candidate_rows": len(df_candidate), "peak_statistics": peak_statistics,
        "device": str(model.device), "amp": amp,
        "short_lists": sum(item["returned_candidates"] < 25 for item in diagnostics),
        "expanded_queries": sum(item["expanded"] for item in diagnostics),
    }
    if verbose:
        summary = result.attrs["inference_summary"]
        print(f"Submission: {len(frame):,} spectra -> {len(result):,} molecules; mode={prediction_mode}; "
              f"mass windows={mass_aggregation}; short lists={summary['short_lists']}; expanded={summary['expanded_queries']}.")
        print(f"Peak processing: {peak_statistics}")
        print(f"Checkpoint epoch: {metadata['epoch']}; vocabulary: {vocabulary['vocabulary_id']}; device: {model.device}.")
    return result


__all__ = ["predict_submission", "SubmissionInputError"]
