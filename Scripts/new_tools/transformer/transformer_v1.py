"""Four-head spectrum Transformer, structure-balanced training and checkpoint resume.

fit_transformer_v1 accepts fingerprinted train/test DataFrames and a save folder;
the final-validation DataFrame is only needed when its evaluation is enabled.
It saves last.pt after every completed epoch and independent epoch_XXXX.pt
archives every 10 epochs by default. checkpoint_every=False disables archives;
df_final_validation=None or False skips final evaluation. best.pt and last.pt remain
enabled independently of these settings.
Resume with the same DataFrames and
resume_from pointing to last.pt or an epoch archive; no caller-side optimizer,
scheduler or model reconstruction is required. Explicit training settings can
be changed on resume; omitted settings inherit the checkpoint configuration.
"""

from copy import deepcopy
import json
import math
from numbers import Integral, Real

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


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
        Public batches receive full value checks. Internal training/validation
        uses a CPU-audit receipt tied to the exact tensor objects and versions
        to avoid repeating those checks on CUDA. Modified batches are rechecked.
        """
        values = batch if _v1_is_audited_batch(batch, model=self) else self._validated_batch(batch)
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


# Data preparation, structure-balanced bags and bounded batch expansion.
from collections import defaultdict as _v1_data_defaultdict
from collections import Counter as _v1_data_Counter
from copy import deepcopy as _v1_data_deepcopy
import hashlib as _v1_data_hashlib
import json as _v1_data_json
from numbers import Integral as _v1_data_Integral
from pathlib import Path as _v1_data_Path
import re as _v1_data_re

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm


HEAD_NAMES = (
    "fingerprint_morgan2048", "fingerprint_morgan_r0_2",
    "fingerprint_morgan_r3", "fingerprint_atom_pair",
)
_V1_DATA_THRESHOLDS = {
    HEAD_NAMES[1]: (1, 2, 4), HEAD_NAMES[2]: (1, 2), HEAD_NAMES[3]: (1, 2, 4, 8),
}
_V1_DATA_COLUMNS = (
    "cleaned_smiles", "cleaned_inchikey14", *HEAD_NAMES,
    "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct",
    "ionization_mode", "collision_energy_ev",
)
_V1_DATA_ISSUE_COLUMNS = (
    "split", "row_position", "row_index", "cleaned_inchikey14", "cleaned_smiles",
    "field", "issue_code", "severity", "action", "message",
)


def _v1_data_json_text(value):
    return _v1_data_json.dumps(value, sort_keys=True, separators=(",", ":"),
                               ensure_ascii=True, allow_nan=False)


def _v1_data_hash_feed(digest, payload):
    """Length-prefix byte chunks so concatenations cannot change field boundaries."""
    if isinstance(payload, str):
        payload = payload.encode("utf-8")
    digest.update(len(payload).to_bytes(8, "little"))
    digest.update(payload)


def _v1_data_validate_vocabulary(value):
    """Check the complete frozen mapping without importing RDKit or old tools."""
    if isinstance(value, (str, _v1_data_Path)):
        with _v1_data_Path(value).open(encoding="utf-8") as handle:
            value = _v1_data_json.load(handle)
    if not isinstance(value, dict):
        raise TypeError("vocabulary must be a fingerprint manifest dictionary or a JSON path.")
    try:
        result = _v1_data_json.loads(_v1_data_json_text(value))
        checksum = _v1_data_hashlib.sha256(_v1_data_json_text({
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
            "thresholds": {name: list(values) for name, values in _V1_DATA_THRESHOLDS.items()},
            "storage": {HEAD_NAMES[0]: "packed_bytes_big", **{
                name: "sorted_uint32_on_indices" for name in HEAD_NAMES[1:]}},
            "structure_frequency": "unique_key_any_variant_reaches_threshold",
            "morgan_feature_identity": "radius_and_sparse_id",
        }
        if result["config"] != expected_config:
            raise ValueError("Vocabulary fingerprint definitions or storage formats are incompatible.")
        minimum = result["min_structure_frequency"]
        n_structures = result["fit_summary"]["n_structures"]
        if type(minimum) is not int or minimum < 1 or type(n_structures) is not int or n_structures < 1:
            raise ValueError("Invalid vocabulary structure-frequency metadata.")
        if set(result["heads"]) != set(HEAD_NAMES):
            raise ValueError("The vocabulary must contain exactly the four supported fingerprint heads.")
        for name in HEAD_NAMES:
            spec = result["heads"][name]
            dimension, features = spec["n_bits"], spec["features"]
            if type(dimension) is not int or not 0 < dimension <= np.iinfo(np.int32).max:
                raise ValueError(f"All four heads need a positive trainable dimension: {name}.")
            if not isinstance(features, list):
                raise ValueError(f"Invalid feature list for {name}.")
            if name == HEAD_NAMES[0]:
                if dimension != 2048 or features != []:
                    raise ValueError("The packed Morgan head must contain exactly 2048 bits.")
                continue
            if len(features) != dimension:
                raise ValueError(f"Feature count and output dimension disagree for {name}.")
            previous = None
            support = {}
            for feature in features:
                width = 3 if name == HEAD_NAMES[3] else 4
                if not isinstance(feature, list) or len(feature) != width or any(type(x) is not int for x in feature):
                    raise ValueError(f"Malformed feature record in {name}.")
                identity, threshold, frequency = tuple(feature[:-2]), feature[-2], feature[-1]
                if not 0 <= identity[-1] <= np.iinfo(np.uint32).max or threshold not in _V1_DATA_THRESHOLDS[name]:
                    raise ValueError(f"Invalid environment identifier or threshold in {name}.")
                if name != HEAD_NAMES[3] and identity[0] not in ((3,) if name == HEAD_NAMES[2] else (0, 1, 2)):
                    raise ValueError(f"Wrong Morgan radius in {name}.")
                feature_key = (*identity, threshold)
                if previous is not None and feature_key <= previous:
                    raise ValueError(f"Features must be sorted and unique in {name}.")
                if not minimum <= frequency <= n_structures:
                    raise ValueError(f"Invalid feature structure frequency in {name}.")
                for lower in _V1_DATA_THRESHOLDS[name]:
                    if lower < threshold and support.get((*identity, lower), -1) < frequency:
                        raise ValueError(f"Missing/inconsistent cumulative thresholds in {name}.")
                support[feature_key] = frequency
                previous = feature_key
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError(f"Malformed fingerprint vocabulary: {exc}") from exc
    return result


def _v1_data_positive_integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, _v1_data_Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return int(value)


def _v1_data_valid_key(value):
    return isinstance(value, str) and _v1_data_re.fullmatch(r"[A-Z]{14}", value) is not None


def _v1_data_threshold_parents(vocabulary):
    parents = {}
    for name in HEAD_NAMES[1:]:
        result = np.full(vocabulary["heads"][name]["n_bits"], -1, dtype=np.int32)
        last_position = {}
        for position, feature in enumerate(vocabulary["heads"][name]["features"]):
            identity = tuple(feature[:-2])
            if identity in last_position:
                result[position] = last_position[identity]
            last_position[identity] = position
        result.setflags(write=False)
        parents[name] = result
    return parents


def _v1_data_normalize_targets(values, dimensions, parents):
    targets = {}
    for name in HEAD_NAMES:
        value = values[name]
        if name == HEAD_NAMES[0]:
            if not isinstance(value, (bytes, bytearray, memoryview)):
                raise ValueError(f"{name} must contain exactly 256 packed bytes.")
            packed = bytes(value)
            if len(packed) != 256:
                raise ValueError(f"{name} must contain exactly 256 packed bytes.")
            targets[name] = packed
            continue
        indices = np.asarray(value)
        if indices.ndim != 1 or indices.dtype.kind not in "iu":
            # A plain empty list is a valid sparse all-zero fingerprint.
            if indices.ndim == 1 and indices.size == 0 and isinstance(value, (list, tuple)):
                indices = np.empty(0, dtype=np.uint32)
            else:
                raise ValueError(f"{name} must contain a one-dimensional array of integer positive-bit positions.")
        if len(indices) and (np.any(indices < 0) or np.any(indices >= dimensions[name])
                             or np.any(indices[1:] <= indices[:-1])):
            raise ValueError(f"{name} positions must be uniquely sorted and within its vocabulary dimension.")
        normalized = indices.astype(np.uint32, copy=True)
        required = parents[name][normalized]
        required = required[required >= 0]
        if len(required):
            locations = np.searchsorted(normalized, required)
            if np.any(locations >= len(normalized)) or not np.array_equal(normalized[locations], required):
                raise ValueError(f"{name} activates a higher count threshold without its lower threshold.")
        normalized.setflags(write=False)
        targets[name] = normalized
    return targets


def _v1_data_targets_equal(values, expected):
    """Fast repeated-SMILES path; every row still has to agree with its labels."""
    try:
        if not isinstance(values[HEAD_NAMES[0]], (bytes, bytearray, memoryview)):
            return False
        if bytes(values[HEAD_NAMES[0]]) != expected[HEAD_NAMES[0]]:
            return False
        for name in HEAD_NAMES[1:]:
            value = np.asarray(values[name])
            plain_empty = value.size == 0 and isinstance(values[name], (list, tuple))
            if value.ndim != 1 or (value.dtype.kind not in "iu" and not plain_empty):
                return False
            if not np.array_equal(value, expected[name]):
                return False
        return True
    except (TypeError, ValueError, OverflowError):
        return False


def _v1_data_collision(value):
    """Return mean/min/max/100, count/10, missing; never read original CE units."""
    missing = np.asarray([0, 0, 0, 0, 1], dtype=np.float32)
    if value is None or value is pd.NA:
        return missing, (), None
    if np.isscalar(value) and not isinstance(value, (str, bytes)):
        try:
            if bool(pd.isna(value)):
                return missing, (), None
        except (TypeError, ValueError):
            pass
    if isinstance(value, (str, bytes, bool, np.bool_)):
        return missing, (), "Collision energy must be a nonnegative number or a numeric one-dimensional list."
    try:
        values = np.asarray(value)
        if values.ndim == 0:
            values = values.reshape(1)
        if values.ndim != 1 or values.dtype.kind not in "iuf":
            return missing, (), "Collision energy has an invalid array shape or nonnumeric values."
        if values.size == 0:
            return missing, (), None
        values = values.astype(np.float64, copy=False)
        if not np.isfinite(values).all() or (values < 0).any():
            return missing, (), "Collision energy contains a negative or nonfinite value; the whole energy list was set missing."
        # Divide before summing to avoid overflow for finite but extreme inputs.
        mean = float((values / len(values)).sum())
        features = np.asarray([mean / 100, values.min() / 100, values.max() / 100,
                               len(values) / 10, 0], dtype=np.float64)
        if not np.isfinite(features).all() or (np.abs(features) > np.finfo(np.float32).max).any():
            return missing, (), "Collision energy cannot be safely encoded as float32."
        return features.astype(np.float32), tuple(sorted(float(x) for x in values)), None
    except (TypeError, ValueError, OverflowError):
        return missing, (), "Collision energy could not be converted to a numeric list."


def _v1_data_collision_fast(value):
    """Encode already-cleaned energy values without a per-row validity audit."""
    missing = np.asarray([0, 0, 0, 0, 1], dtype=np.float32)
    if value is None or value is pd.NA:
        return missing, ()
    if np.isscalar(value) and not isinstance(value, (str, bytes)) and bool(pd.isna(value)):
        return missing, ()
    values = np.asarray(value, dtype=np.float64)
    if values.ndim == 0:
        values = values.reshape(1)
    if not values.size:
        return missing, ()
    mean = float((values / len(values)).sum())
    features = np.asarray([mean / 100, values.min() / 100, values.max() / 100,
                           len(values) / 10, 0], dtype=np.float32)
    return features, tuple(sorted(float(x) for x in values))


def _v1_data_issue(split, field, code, message, *, position=None, frame=None,
                   key=None, smiles=None, action="drop", severity="error"):
    return {
        "split": split, "row_position": position,
        "row_index": frame.index[position] if frame is not None and position is not None else None,
        "cleaned_inchikey14": key, "cleaned_smiles": smiles, "field": field,
        "issue_code": code, "severity": severity, "action": action, "message": str(message),
    }


def _v1_data_prepare_split(frame, name, dimensions, parents, target_cache, smiles_keys,
                          max_peaks, show_progress, issues, *, audit):
    """Build identical grouped inputs/signatures, optionally auditing each spectrum."""
    source = frame.loc[:, _V1_DATA_COLUMNS].copy(deep=False)
    source.attrs = {}
    columns = {column: source[column].to_numpy(copy=False) for column in source}
    n_rows = len(source)
    cache = {
        "accepted_mask": np.zeros(n_rows, dtype=bool),
        "collision_features": np.zeros((n_rows, 5), dtype=np.float32),
        "adduct": np.empty(n_rows, dtype=object),
        "mode_ids": np.zeros(n_rows, dtype=np.int8),
        "precursor_mz": np.zeros(n_rows, dtype=np.float64),
        "peak_counts": np.zeros(n_rows, dtype=np.int64),
        "condition_ids": np.full(n_rows, -1, dtype=np.int32),
    }
    cache["adduct"][:] = None
    positions_by_smiles = _v1_data_defaultdict(list)
    raw_keys = set()
    conditions, condition_codes = [], {}
    source_digest = _v1_data_hashlib.sha256()
    target_digests = {}
    _v1_data_hash_feed(source_digest, _v1_data_json_text({"split": name, "max_peaks": max_peaks,
                                                        "head_dimensions": dimensions}))
    description = f"Audit {name}" if audit else f"Prepare {name} (audit disabled)"
    for position in tqdm(range(n_rows), desc=description, unit="spectrum", disable=not show_progress):
        key = columns["cleaned_inchikey14"][position]
        smiles = columns["cleaned_smiles"][position]
        _v1_data_hash_feed(source_digest, _v1_data_json_text([
            position, repr(source.index[position]),
            key if isinstance(key, str) else repr(key),
            smiles if isinstance(smiles, str) else repr(smiles),
        ]))

        def issue(field, code, message, action="drop", severity="error"):
            issues.append(_v1_data_issue(name, field, code, message, position=position,
                                        frame=source, key=key, smiles=smiles,
                                        action=action, severity=severity))

        if _v1_data_valid_key(key):
            raw_keys.add(key)
        else:
            issue("cleaned_inchikey14", "invalid_structure_key", "Expected a 14-uppercase-letter structure key.")
            continue
        if not isinstance(smiles, str) or not smiles.strip():
            issue("cleaned_smiles", "invalid_cleaned_smiles", "Expected nonempty cleaned SMILES text.")
            continue
        previous_key = smiles_keys.setdefault(smiles, key)
        if previous_key != key:
            issue("cleaned_inchikey14", "conflicting_smiles_keys",
                  "Identical cleaned SMILES has different structure keys.", "block_training")
            continue
        labels = {head: columns[head][position] for head in HEAD_NAMES}
        existing = target_cache.get(smiles)
        if existing is None or not _v1_data_targets_equal(labels, existing):
            try:
                normalized = _v1_data_normalize_targets(labels, dimensions, parents)
            except (TypeError, ValueError, OverflowError) as exc:
                issue("targets", "invalid_fingerprint", exc)
                continue
            if existing is not None:
                issue("targets", "conflicting_smiles_targets",
                      "Identical cleaned SMILES has different four-head labels.", "block_training")
                continue
            target_cache[smiles] = normalized
        if audit:
            try:
                mz = np.asarray(columns["ms2_mzs"][position])
                intensities = np.asarray(columns["ms2_normalized_intensities"][position])
                if (mz.ndim != 1 or intensities.ndim != 1 or not mz.size
                        or mz.dtype.kind not in "iuf" or intensities.dtype.kind not in "iuf"):
                    issue("peaks", "invalid_peak_arrays", "Peak arrays must be nonempty one-dimensional numeric arrays.")
                    continue
                if len(mz) != len(intensities):
                    issue("peaks", "peak_length_mismatch", "Fragment m/z and intensity arrays have different lengths.")
                    continue
                if not np.isfinite(mz).all() or (mz <= 0).any():
                    issue("ms2_mzs", "invalid_fragment_mz", "Fragment m/z must be finite and positive.")
                    continue
                if not np.isfinite(intensities).all() or (intensities < 0).any():
                    issue("ms2_normalized_intensities", "invalid_intensity", "Intensities must be finite and nonnegative.")
                    continue
                maximum = float(intensities.max())
                if maximum <= 0:
                    issue("ms2_normalized_intensities", "all_zero_intensity", "At least one peak must have positive intensity.")
                    continue
                if maximum > 1 + 1e-6:
                    issue("ms2_normalized_intensities", "intensity_out_of_range", "Normalized intensity exceeds 1 + 1e-6.")
                    continue
                value = columns["precursor_mz"][position]
                if isinstance(value, (str, bytes, bool, np.bool_)) or not np.isscalar(value):
                    raise ValueError("Precursor m/z must be a numeric scalar.")
                precursor = float(value)
                if not np.isfinite(precursor) or precursor <= 0:
                    raise ValueError("Precursor m/z must be finite and positive.")
            except (TypeError, ValueError, OverflowError) as exc:
                issue("peaks_or_precursor", "invalid_spectrum_values", exc)
                continue
        else:
            # Grouping and resume hashing still need arrays, not full scans.
            # Collate/model batch validation remains active before each forward.
            try:
                mz = np.asarray(columns["ms2_mzs"][position])
                intensities = np.asarray(columns["ms2_normalized_intensities"][position])
                precursor = float(columns["precursor_mz"][position])
                len(mz)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"Cannot prepare {name} row {position} with input audit disabled; "
                                 "use skip_audit=False to inspect invalid data.") from exc
        if audit and len(mz) > max_peaks:
            issue("peaks", "peak_cap_applied", f"Batch encoding will retain the strongest {max_peaks} of {len(mz)} peaks.",
                  "mark", "warning")
        if audit:
            energy, energy_signature, energy_problem = _v1_data_collision(columns["collision_energy_ev"][position])
            if energy_problem:
                issue("collision_energy_ev", "invalid_collision_energy", energy_problem, "mark", "warning")
        else:
            try:
                energy, energy_signature = _v1_data_collision_fast(columns["collision_energy_ev"][position])
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"Cannot encode {name} row {position} collision energy with input audit disabled; "
                                 "use skip_audit=False to inspect invalid data.") from exc
        adduct_value = columns["adduct"][position]
        adduct = adduct_value.strip() if isinstance(adduct_value, str) and adduct_value.strip() else None
        if audit and adduct is None:
            issue("adduct", "missing_or_invalid_adduct", "The adduct category will use unknown ID 0.", "mark", "warning")
        mode_value = columns["ionization_mode"][position]
        mode = mode_value.strip().lower() if isinstance(mode_value, str) else ""
        mode_id = {"positive": 1, "negative": 2}.get(mode, 0)
        if audit and mode_id == 0:
            issue("ionization_mode", "unknown_ionization_mode", "The ionization mode will use unknown ID 0.", "mark", "warning")
        condition = (adduct or "", mode_id, energy_signature)
        if condition not in condition_codes:
            condition_codes[condition] = len(conditions)
            conditions.append(condition)
        cache["accepted_mask"][position] = True
        cache["collision_features"][position] = energy
        cache["adduct"][position] = adduct
        cache["mode_ids"][position] = mode_id
        cache["precursor_mz"][position] = precursor
        cache["peak_counts"][position] = len(mz)
        cache["condition_ids"][position] = condition_codes[condition]
        positions_by_smiles[smiles].append(position)
        if smiles not in target_digests:
            target_digest = _v1_data_hashlib.sha256()
            for head in HEAD_NAMES:
                label = target_cache[smiles][head]
                payload = label if head == HEAD_NAMES[0] else np.asarray(label, dtype="<u4").tobytes()
                _v1_data_hash_feed(target_digest, payload)
            target_digests[smiles] = target_digest.digest()
        _v1_data_hash_feed(source_digest, np.ascontiguousarray(mz, dtype="<f8").tobytes())
        _v1_data_hash_feed(source_digest, np.ascontiguousarray(intensities, dtype="<f8").tobytes())
        _v1_data_hash_feed(source_digest, np.asarray([precursor], dtype="<f8").tobytes())
        _v1_data_hash_feed(source_digest, _v1_data_json_text(condition))
        _v1_data_hash_feed(source_digest, energy.astype("<f4", copy=False).tobytes())
        _v1_data_hash_feed(source_digest, target_digests[smiles])

    variants, by_key = [], _v1_data_defaultdict(list)
    for smiles in sorted(positions_by_smiles, key=lambda value: (smiles_keys[value], value)):
        positions = np.asarray(positions_by_smiles[smiles], dtype=np.int64)
        local_conditions = _v1_data_defaultdict(list)
        for position in positions:
            local_conditions[int(cache["condition_ids"][position])].append(int(position))
        groups = [np.asarray(local_conditions[code], dtype=np.int64)
                  for code in sorted(local_conditions, key=lambda item: conditions[item])]
        for array in [positions, *groups]:
            array.setflags(write=False)
        variant_id = len(variants)
        key = smiles_keys[smiles]
        variants.append({"key": key, "smiles": smiles, "positions": positions,
                         "targets": target_cache[smiles], "condition_groups": groups})
        by_key[key].append(variant_id)
    _v1_data_hash_feed(source_digest, cache["accepted_mask"].tobytes())
    return {
        "name": name, "frame": source, "variants": variants, "by_key": dict(by_key),
        "row_cache": cache, "raw_keys": raw_keys, "n_spectra": int(cache["accepted_mask"].sum()),
        "n_input_spectra": n_rows, "head_dimensions": dict(dimensions), "max_peaks": max_peaks,
        "source_signature": source_digest.hexdigest(), "audited": audit,
    }


def _v1_data_audit_split(frame, name, dimensions, parents, target_cache, smiles_keys,
                         max_peaks, show_progress, issues):
    return _v1_data_prepare_split(frame, name, dimensions, parents, target_cache, smiles_keys,
                                  max_peaks, show_progress, issues, audit=True)


def _v1_data_fast_split(frame, name, dimensions, parents, target_cache, smiles_keys,
                        max_peaks, show_progress, issues):
    return _v1_data_prepare_split(frame, name, dimensions, parents, target_cache, smiles_keys,
                                  max_peaks, show_progress, issues, audit=False)


def prepare_transformer_v1_data(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    df_final_validation: pd.DataFrame | None = None,
    *,
    vocabulary=None,
    max_peaks: int = 255,
    skip_audit: bool = False,
    show_progress: bool = True,
    verbose: bool = True,
) -> dict:
    """Prepare structure-balanced spectrum bags, optionally auditing all tables.

    Parameters
    ----------
    df_train, df_test : pandas.DataFrame
        Cleaned spectra with cleaned_smiles, cleaned_inchikey14, the four
        fingerprint columns and peak/precursor/adduct/mode/collision_energy_ev
        columns. Exact masses, formulas, source and instrument are not model
        inputs. Original indices and row positions are retained for tracing.
    df_final_validation : pandas.DataFrame or None, default None
        Optional final-validation table with the same columns. None skips its
        preparation and leaves final-validation data and summary as None. A
        supplied table follows skip_audit, just like train/test. An empty table
        or a table with no usable rows still blocks training.
    vocabulary : dict, JSON path or None, default None
        The frozen training vocabulary. None uses the training frame's
        fingerprint_vocabulary attr, and then every split must carry matching
        attrs. An explicit manifest permits missing attrs, but existing attrs
        must still have matching complete checksums and definitions. Dimensions
        are never inferred from the largest observed positive-bit position.
    max_peaks : int, default 255
        Batch peak cap, using the strongest peaks. Exceeding this value is
        recorded as a warning when auditing; source arrays are not rewritten.
    skip_audit : bool, default False
        False audits individual spectra in every supplied split (train, test
        and optional final validation), reporting metadata/peak problems.
        True trusts previously checked spectra in all three splits and skips
        full peak, precursor and energy validity scans and per-row warnings.
        Required columns, vocabulary, structure/key/label consistency, unique
        labels and train/test overlap are still checked. Condition encoding,
        grouping and content signatures are still built, so this is not zero
        preparation work. The same setting controls all supplied splits.
        Batch/model validation remains active; malformed trusted inputs may
        raise later instead of appearing in df_issues during preparation.
    show_progress, verbose : bool, default True
        Display split input-audit progress and print retained/dropped/marked
        counts, structural counts and any conditions blocking training.

    Returns
    -------
    prepared : dict
        Supplied splits contain variants, by_key, retained source tables and
        compact audit caches; final_validation is None when not supplied.
        source_signatures includes only supplied splits, and final overlap
        counts are None when final validation is absent.
        Only one packed/sparse target is kept
        per SMILES. bit_frequencies weights each accepted training key equally
        and then each of its accepted SMILES variants equally, independently
        of spectrum counts. adduct_to_id is fitted on accepted training spectra
        only, with 0 reserved for unknown categories. df_issues records issues;
        ready is False for structural conflicts, train/test key overlap or an
        empty usable supplied split. Final-validation overlap is allowed.

    Notes
    -----
    This is input preparation, not another chemical/spectral cleaning pass.
    With skip_audit=False, invalid peak arrays, precursor values and labels
    drop their spectrum row.
    Intensities must be finite, nonnegative, have a positive maximum and not
    exceed 1 + 1e-6. Values below a maximum of one are not renormalized; sqrt/log
    transforms belong inside the model. Missing collision energy is legitimate;
    invalid lists are retained as missing with a warning. Missing/unknown
    categories use ID 0 and are recorded. Train/test overlap checks also include
    valid keys on dropped rows. Same-key different-SMILES variants are allowed;
    identical SMILES with conflicting keys or labels block training.

    The function performs no training and writes no files. Peak arrays are
    shared with the input to avoid copying the full dataset: do not mutate the
    source DataFrames or their nested arrays while this preparation is in use.
    """
    max_peaks = _v1_data_positive_integer(max_peaks, "max_peaks")
    if not isinstance(show_progress, bool) or not isinstance(verbose, bool):
        raise TypeError("show_progress and verbose must be boolean.")
    if not isinstance(skip_audit, bool):
        raise TypeError("skip_audit must be boolean.")
    frames = {"train": df_train, "test": df_test}
    if df_final_validation is not None:
        frames["final_validation"] = df_final_validation
    for name, frame in frames.items():
        if not isinstance(frame, pd.DataFrame):
            raise TypeError(f"{name} must be a pandas DataFrame.")
        if not frame.columns.is_unique:
            raise ValueError(f"{name} column names must be unique.")
        missing = sorted(set(_V1_DATA_COLUMNS).difference(frame.columns))
        if missing:
            raise KeyError(f"Missing {name} columns: {missing}")
    explicit = vocabulary is not None
    if vocabulary is None:
        vocabulary = df_train.attrs.get("fingerprint_vocabulary")
        if vocabulary is None:
            raise ValueError("Provide an explicit training vocabulary when fingerprint_vocabulary attrs are missing.")
    vocabulary = _v1_data_validate_vocabulary(vocabulary)
    for name, frame in frames.items():
        attached = frame.attrs.get("fingerprint_vocabulary")
        if attached is None:
            if not explicit:
                raise ValueError(f"{name} lacks fingerprint_vocabulary attrs; provide an explicit vocabulary.")
        elif _v1_data_validate_vocabulary(attached)["vocabulary_id"] != vocabulary["vocabulary_id"]:
            raise ValueError(f"{name} was encoded with a different fingerprint vocabulary.")
    dimensions = {name: vocabulary["heads"][name]["n_bits"] for name in HEAD_NAMES}
    parents = _v1_data_threshold_parents(vocabulary)
    issues, cache, smiles_keys = [], {}, {}
    splits = {}
    for name, frame in frames.items():
        prepare_split = _v1_data_fast_split if skip_audit else _v1_data_audit_split
        splits[name] = prepare_split(frame, name, dimensions, parents, cache, smiles_keys,
                                     max_peaks, show_progress, issues)
    train = splits["train"]
    overlap = train["raw_keys"] & splits["test"]["raw_keys"]
    for key in sorted(overlap):
        issues.append(_v1_data_issue("train/test", "cleaned_inchikey14", "train_test_structure_overlap",
                                     "A structure key occurs in both training and internal test input, including rejected rows.",
                                     key=key, action="block_training"))
    for name in splits:
        if not splits[name]["n_spectra"]:
            issues.append(_v1_data_issue(name, "spectra", "empty_usable_split", "No valid spectra remain in this split.",
                                         action="block_training"))
    accepted_positions = np.flatnonzero(train["row_cache"]["accepted_mask"])
    names = sorted({train["row_cache"]["adduct"][position] for position in accepted_positions
                    if train["row_cache"]["adduct"][position] is not None})
    adduct_to_id = {value: number + 1 for number, value in enumerate(names)}
    for name in ("test", "final_validation"):
        if name not in splits:
            continue
        if skip_audit:
            continue
        split = splits[name]
        for position in np.flatnonzero(split["row_cache"]["accepted_mask"]):
            adduct = split["row_cache"]["adduct"][position]
            if adduct is not None and adduct not in adduct_to_id:
                row = split["frame"].iloc[int(position)]
                issues.append(_v1_data_issue(name, "adduct", "unseen_adduct",
                                             "The adduct is absent from the training vocabulary and uses ID 0.",
                                             position=int(position), frame=split["frame"],
                                             key=row["cleaned_inchikey14"], smiles=row["cleaned_smiles"],
                                             action="mark", severity="warning"))
    bit_frequencies = {name: np.zeros(size, dtype=np.float64) for name, size in dimensions.items()}
    n_keys = len(train["by_key"])
    for variant_ids in train["by_key"].values():
        weight = 1.0 / (n_keys * len(variant_ids))
        for variant_id in variant_ids:
            targets = train["variants"][variant_id]["targets"]
            bit_frequencies[HEAD_NAMES[0]] += weight * np.unpackbits(
                np.frombuffer(targets[HEAD_NAMES[0]], dtype=np.uint8), bitorder="big")
            for name in HEAD_NAMES[1:]:
                bit_frequencies[name][targets[name]] += weight
    for values in bit_frequencies.values():
        np.clip(values, 0, 1, out=values)
    issue_frame = pd.DataFrame(issues, columns=_V1_DATA_ISSUE_COLUMNS)
    issue_frame["row_position"] = pd.array(issue_frame["row_position"], dtype="Int64")
    summary = {"final_validation": None, "skip_audit": skip_audit}
    for name, split in splits.items():
        marked = {int(issue["row_position"]) for issue in issues
                  if issue["split"] == name and issue["action"] == "mark" and issue["row_position"] is not None}
        summary[name] = {
            "input_spectra": split["n_input_spectra"], "retained_spectra": split["n_spectra"],
            "dropped_spectra": split["n_input_spectra"] - split["n_spectra"],
            "marked_retained_spectra": len(marked), "structure_keys": len(split["by_key"]),
            "smiles_variants": len(split["variants"]),
        }
    summary["train_test_shared_keys"] = len(overlap)
    final = splits.get("final_validation")
    summary["final_train_shared_keys"] = None if final is None else len(final["raw_keys"] & train["raw_keys"])
    summary["final_test_shared_keys"] = None if final is None else len(final["raw_keys"] & splits["test"]["raw_keys"])
    summary["issue_counts"] = dict(_v1_data_Counter(issue["issue_code"] for issue in issues))
    ready = not any(issue["action"] == "block_training" for issue in issues)
    prepared = {
        "preparation_version": 1, "ready": ready, "vocabulary": vocabulary,
        "vocabulary_id": vocabulary["vocabulary_id"], "head_dimensions": dimensions,
        "adduct_to_id": adduct_to_id, "mode_to_id": {"positive": 1, "negative": 2},
        "max_peaks": max_peaks, "bit_frequencies": bit_frequencies,
        "skip_audit": skip_audit,
        "summary": summary, "df_issues": issue_frame, "final_validation": None, **splits,
        "source_signatures": {name: split["source_signature"] for name, split in splits.items()},
    }
    if verbose:
        print(f"Transformer v1 preparation: ready={ready}; max_peaks={max_peaks}; "
              f"training adduct categories={len(adduct_to_id)}.")
        if skip_audit:
            print("Full input audit disabled for all supplied splits: counts describe prepared, trusted spectra, "
                  "not spectra that passed a full input audit.")
        print(pd.DataFrame([{"split": name, **summary[name]} for name in frames]).to_string(index=False))
        if final is None:
            print(f"Train/test shared keys: {len(overlap):,}; final validation not provided (audit skipped).")
        else:
            print(f"Train/test shared keys: {len(overlap):,}; final/train: {summary['final_train_shared_keys']:,}; "
                  f"final/test: {summary['final_test_shared_keys']:,}. Final overlap is allowed.")
        for code, count in sorted(summary["issue_counts"].items()):
            print(f"  {code}: {count:,} issue records")
    return prepared


def _v1_data_condition_order(variant, rng=None, limit=None):
    """Round-robin condition groups without ever repeating a real spectrum."""
    groups = variant["condition_groups"]
    queues = [rng.permutation(group) if rng is not None else np.sort(group) for group in groups]
    offsets = np.zeros(len(queues), dtype=np.int64)
    wanted = len(variant["positions"]) if limit is None else min(int(limit), len(variant["positions"]))
    selected = []
    while len(selected) < wanted:
        group_order = rng.permutation(len(queues)) if rng is not None else range(len(queues))
        advanced = False
        for group_id in group_order:
            if offsets[group_id] < len(queues[group_id]):
                selected.append(int(queues[group_id][offsets[group_id]]))
                offsets[group_id] += 1
                advanced = True
                if len(selected) == wanted:
                    break
        if not advanced:
            raise RuntimeError("Variant condition groups do not cover its real spectra.")
    return np.asarray(selected, dtype=np.int64)


def _sample_training_bags(split, rng, view_sizes=(1, 2, 4, 8)):
    """Visit shuffled keys once; choose SMILES uniformly, then diverse real views."""
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator.")
    if not isinstance(view_sizes, (tuple, list)) or not view_sizes:
        raise ValueError("view_sizes must be a nonempty tuple/list of positive spectrum counts.")
    sizes = tuple(_v1_data_positive_integer(value, "view_size") for value in view_sizes)
    keys = sorted(split["by_key"])
    for key_position in rng.permutation(len(keys)):
        key = keys[int(key_position)]
        ids = split["by_key"][key]
        variant_id = ids[int(rng.integers(len(ids)))]
        variant = split["variants"][variant_id]
        limit = sizes[int(rng.integers(len(sizes)))]
        yield {"key": key, "variant_id": variant_id,
               "positions": _v1_data_condition_order(variant, rng=rng, limit=limit)}


def _iter_validation_bags(split, max_views=8):
    """Cover every spectrum once in fixed condition-balanced bags of one SMILES."""
    max_views = _v1_data_positive_integer(max_views, "max_views")
    for key in sorted(split["by_key"]):
        for variant_id in split["by_key"][key]:
            ordered = _v1_data_condition_order(split["variants"][variant_id])
            for start in range(0, len(ordered), max_views):
                yield {"key": key, "variant_id": variant_id,
                       "positions": ordered[start:start + max_views]}


def collate_transformer_v1_bags(split, bags, adduct_to_id, *, max_peaks=255):
    """Create bounded CPU tensors for real spectra and four per-bag targets.

    mzs and precursor_mz remain float64 for precise Fourier phases. Intensities
    remain normalized, unsquared float32 values; only numerical overshoot up to
    1e-6 is clipped to one. No sqrt or re-normalization is applied here. Peak
    padding is zero with peak_mask=True. Real spectra are flattened across bags,
    and bag_index records their membership without duplicating spectra for
    padding. Targets expand only this batch, never the whole dataset. A bag may
    contain only spectra belonging to one prepared SMILES variant.
    """
    max_peaks = _v1_data_positive_integer(max_peaks, "max_peaks")
    bags = list(bags)
    if not bags:
        raise ValueError("At least one nonempty spectrum bag is required.")
    if (not isinstance(adduct_to_id, dict)
            or any(not isinstance(name, str) or not name.strip() for name in adduct_to_id)
            or any(type(value) is not int for value in adduct_to_id.values())
            or sorted(adduct_to_id.values()) != list(range(1, len(adduct_to_id) + 1))):
        raise ValueError("adduct_to_id must map training category strings to consecutive IDs starting at 1.")
    positions, bag_ids, metadata, variants = [], [], [], []
    for bag_id, bag in enumerate(bags):
        variant_id = bag["variant_id"]
        if isinstance(variant_id, (bool, np.bool_)) or not isinstance(variant_id, _v1_data_Integral) or not 0 <= variant_id < len(split["variants"]):
            raise ValueError("Bag variant_id is invalid.")
        variant = split["variants"][int(variant_id)]
        selected = np.asarray(bag["positions"])
        if selected.ndim != 1 or not len(selected) or selected.dtype.kind not in "iu":
            raise ValueError("Bag positions must be a nonempty one-dimensional integer array.")
        if len(np.unique(selected)) != len(selected) or not np.isin(selected, variant["positions"]).all():
            raise ValueError("A bag must contain distinct real spectra from exactly one SMILES variant.")
        if bag.get("key", variant["key"]) != variant["key"]:
            raise ValueError("Bag structure key and SMILES variant disagree.")
        selected = selected.astype(np.int64, copy=False)
        positions.extend(selected.tolist())
        bag_ids.extend([bag_id] * len(selected))
        variants.append(variant)
        metadata.append({"key": variant["key"], "smiles": variant["smiles"],
                         "variant_id": int(variant_id), "n_spectra": len(selected),
                         "positions": selected.copy(),
                         "row_indices": split["frame"].index.take(selected).tolist()})
    positions = np.asarray(positions, dtype=np.int64)
    cache = split["row_cache"]
    if not cache["accepted_mask"][positions].all():
        raise ValueError("A bag references a spectrum rejected by input audit.")
    lengths = np.minimum(cache["peak_counts"][positions], max_peaks)
    width = int(lengths.max())
    mz = np.zeros((len(positions), width), dtype=np.float64)
    intensity = np.zeros((len(positions), width), dtype=np.float32)
    peak_mask = np.ones((len(positions), width), dtype=bool)
    source_mz = split["frame"]["ms2_mzs"].to_numpy(copy=False)
    source_intensity = split["frame"]["ms2_normalized_intensities"].to_numpy(copy=False)
    for row, position in enumerate(positions):
        masses = np.asarray(source_mz[position], dtype=np.float64)
        values = np.asarray(source_intensity[position], dtype=np.float64)
        if len(masses) != cache["peak_counts"][position] or len(values) != len(masses):
            raise ValueError("Source peak arrays changed after preparation; prepare again.")
        if (not np.isfinite(masses).all() or (masses <= 0).any() or not np.isfinite(values).all()
                or (values < 0).any() or values.max() <= 0 or values.max() > 1 + 1e-6):
            raise ValueError("Source peak values changed or are invalid after preparation; prepare again.")
        selected = np.argsort(-values, kind="stable")[:max_peaks] if len(masses) > max_peaks else np.arange(len(masses))
        selected = selected[np.argsort(masses[selected], kind="stable")]
        length = len(selected)
        mz[row, :length] = masses[selected]
        intensity[row, :length] = np.minimum(values[selected], 1).astype(np.float32)
        peak_mask[row, :length] = False
    targets = {}
    for name, dimension in split["head_dimensions"].items():
        values = np.zeros((len(bags), dimension), dtype=np.float32)
        for row, variant in enumerate(variants):
            label = variant["targets"][name]
            if name == HEAD_NAMES[0]:
                values[row] = np.unpackbits(np.frombuffer(label, dtype=np.uint8), bitorder="big")
            else:
                values[row, label] = 1
        targets[name] = torch.from_numpy(values)
    return {
        "mzs": torch.from_numpy(mz), "intensities": torch.from_numpy(intensity),
        "peak_mask": torch.from_numpy(peak_mask),
        "precursor_mz": torch.from_numpy(cache["precursor_mz"][positions].copy()),
        "adduct_ids": torch.tensor([adduct_to_id.get(cache["adduct"][position], 0)
                                    for position in positions], dtype=torch.long),
        "mode_ids": torch.from_numpy(cache["mode_ids"][positions].astype(np.int64)),
        "collision_features": torch.from_numpy(cache["collision_features"][positions].copy()),
        "peak_counts": torch.from_numpy(cache["peak_counts"][positions].astype(np.float32)),
        "bag_index": torch.tensor(bag_ids, dtype=torch.long), "targets": targets,
        "bag_metadata": metadata, "row_positions": positions,
        "n_bags": len(bags), "n_spectra": len(positions),
    }




# Training, validation and explicit checkpoint I/O.
from contextlib import nullcontext
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path
import os
import random
import uuid

import numpy as np
import pandas as pd
from tqdm.auto import tqdm


class TransformerV1InputError(ValueError):
    """Expose the complete audit when input problems prevent training."""

    def __init__(self, prepared):
        self.df_issues = prepared["df_issues"]
        self.summary = prepared["summary"]
        super().__init__("Input audit blocks training. Inspect exception.df_issues or call prepare_transformer_v1_data first.")


def _v1_head_weights(head_weights=None):
    if head_weights is None:
        values = np.ones(4, dtype=np.float64)
    elif isinstance(head_weights, dict):
        if set(head_weights) != set(_MODEL_HEAD_NAMES):
            raise ValueError("head_weights must contain exactly the four fingerprint column names.")
        values = np.asarray([head_weights[h] for h in _MODEL_HEAD_NAMES], dtype=np.float64)
    else:
        values = np.asarray(head_weights, dtype=np.float64)
    if values.shape != (4,) or not np.isfinite(values).all() or (values < 0).any() or values.sum() <= 0:
        raise ValueError("head_weights must contain four finite nonnegative values with a positive sum.")
    return values / values.sum()


def _compute_transformer_v1_losses(
    outputs, batch, *, head_weights=None, single_loss_weight=0.5, fused_loss_weight=0.5,
):
    """Average bits, heads and spectra without repeated per-head device syncs.

    Internal batches have already passed CPU input/label checks. Their known bag
    sizes avoid a dynamic GPU bincount, while all predicted logits and the final
    loss are still checked before backward in one combined device-to-host read.
    Standalone callers retain strict target and bag-index validation.
    """
    weights = _v1_head_weights(head_weights)
    for name, value in (("single_loss_weight", single_loss_weight), ("fused_loss_weight", fused_loss_weight)):
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be a finite nonnegative number.")
    if single_loss_weight + fused_loss_weight <= 0:
        raise ValueError("At least one BCE loss weight must be positive.")
    bag_index = batch["bag_index"]
    if bag_index.ndim != 1 or bag_index.numel() == 0:
        raise ValueError("A loss batch must contain at least one spectrum.")
    b = batch["targets"][_MODEL_HEAD_NAMES[0]].shape[0]
    audited = _v1_is_audited_batch(batch)
    if audited:
        sizes = batch["bag_sizes"].float()
        if sizes.shape != (b,):
            raise ValueError("Audited bag sizes and target rows disagree.")
    else:
        if bag_index.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
            raise ValueError("bag_index must contain integer IDs.")
        if b < 1 or not bool(((bag_index >= 0) & (bag_index < b)).all()):
            raise ValueError("bag_index contains an invalid target row.")
        bag_index = bag_index.long()
        sizes = torch.bincount(bag_index, minlength=b).float()
        if sizes.shape != (b,) or bool((sizes <= 0).any()):
            raise ValueError("Every bag must contain at least one spectrum.")
    single_losses, fused_losses, single_soft, fused_soft = [], [], [], []
    valid_values = []

    def bag_mean(values):
        return torch.zeros(b, device=values.device, dtype=values.dtype).index_add(0, bag_index, values) / sizes

    def soft_tanimoto(logits, labels):
        probabilities = torch.sigmoid(logits.detach().float())
        intersection = (probabilities * labels).sum(-1)
        union = probabilities.sum(-1) + labels.sum(-1) - intersection
        return torch.where(union > 0, intersection / union.clamp_min(1e-12), torch.ones_like(union))

    for head in _MODEL_HEAD_NAMES:
        target = batch["targets"][head].float()
        single = outputs["single_logits"][head].float()
        fused = outputs["fused_logits"][head].float()
        if target.ndim != 2 or target.shape[0] != b or single.shape != (len(bag_index), target.shape[1]) or fused.shape != target.shape:
            raise ValueError(f"Target/logit shape mismatch in {head}.")
        valid_values.extend((torch.isfinite(single).all(), torch.isfinite(fused).all()))
        if not audited:
            valid_values.extend((torch.isfinite(target).all(), ((target == 0) | (target == 1)).all()))
        labels = target[bag_index]
        single_losses.append(bag_mean(F.binary_cross_entropy_with_logits(single, labels, reduction="none").mean(-1)))
        fused_losses.append(F.binary_cross_entropy_with_logits(fused, target, reduction="none").mean(-1))
        single_soft.append(bag_mean(soft_tanimoto(single, labels)))
        fused_soft.append(soft_tanimoto(fused, target))
    single_by_bag = torch.stack(single_losses, dim=-1)
    fused_by_bag = torch.stack(fused_losses, dim=-1)
    w = single_by_bag.new_tensor(weights)
    single_bce = (single_by_bag * w).sum(-1).mean()
    fused_bce = (fused_by_bag * w).sum(-1).mean()
    loss = (single_loss_weight * single_bce + fused_loss_weight * fused_bce) / (single_loss_weight + fused_loss_weight)
    valid_values.append(torch.isfinite(loss))
    if not bool(torch.stack(valid_values).all()):
        raise ValueError("Nonfinite logits/loss or nonbinary targets in the four fingerprint heads.")
    return {
        "loss": loss, "single_bce": single_bce, "fused_bce": fused_bce,
        "single_bce_by_bag": single_by_bag, "fused_bce_by_bag": fused_by_bag,
        "single_soft_by_bag": torch.stack(single_soft, dim=-1),
        "fused_soft_by_bag": torch.stack(fused_soft, dim=-1), "bag_sizes": sizes,
    }


class _TransformerV1Metrics:
    """Accumulate structure-macro metrics with bounded, batched CUDA transfers.

    CPU callers update immediately. CUDA callers retain only detached per-bag
    scalar metrics for at most 32 batches, then transfer them in one operation.
    All weighted sums remain NumPy float64 in the original observation order;
    delaying transfers does not change the macro-averaging rules.
    """

    def __init__(self, split, head_weights=None):
        self.split = split
        self.weights = _v1_head_weights(head_weights)
        shape = (len(split["variants"]), 4)
        self.single_sum = np.zeros(shape, dtype=np.float64)
        self.fused_sum = np.zeros(shape, dtype=np.float64)
        self.single_soft_sum = np.zeros(shape, dtype=np.float64)
        self.fused_soft_sum = np.zeros(shape, dtype=np.float64)
        self.spectra_count = np.zeros(shape[0], dtype=np.int64)
        self.bag_count = np.zeros(shape[0], dtype=np.int64)
        self._pending_ids = []
        self._pending_values = []
        self._flush_every = 32

    def update(self, bags, details):
        ids = np.asarray([bag["variant_id"] for bag in bags], dtype=np.int64)
        names = ("single_bce_by_bag", "fused_bce_by_bag", "single_soft_by_bag", "fused_soft_by_bag")
        reference = details[names[0]]
        if isinstance(reference, torch.Tensor) and reference.device.type == "cuda":
            values = []
            for name in names:
                value = details[name]
                if not isinstance(value, torch.Tensor) or value.shape != (len(ids), 4) or value.device != reference.device:
                    raise ValueError("Invalid CUDA metric shapes or devices.")
                values.append(value.detach())
            sizes = details["bag_sizes"]
            if not isinstance(sizes, torch.Tensor) or sizes.shape != (len(ids),) or sizes.device != reference.device:
                raise ValueError("Metric bag sizes do not match their metadata.")
            if self._pending_values and self._pending_values[0].device != reference.device:
                self._flush_pending()
            self._pending_ids.append(ids)
            self._pending_values.append(torch.cat((*values, sizes.detach().reshape(-1, 1)), dim=1))
            if len(self._pending_values) >= self._flush_every:
                self._flush_pending()
            return
        self._flush_pending()

        def array(name):
            value = details[name]
            if isinstance(value, torch.Tensor):
                return value.detach().cpu().double().numpy()
            return np.asarray(value, dtype=np.float64)
        values = [array(name) for name in names]
        sizes = array("bag_sizes")
        if sizes.shape != (len(ids),) or any(value.shape != (len(ids), 4) for value in values):
            raise ValueError("Metric values do not match their metadata.")
        self._apply_numpy(ids, np.concatenate((*values, sizes.reshape(-1, 1)), axis=1))

    def _flush_pending(self):
        if not self._pending_values:
            return
        ids = np.concatenate(self._pending_ids)
        # A single device-to-host transfer covers all metrics and bag counts.
        packed = torch.cat(self._pending_values, dim=0).cpu().double().numpy()
        self._apply_numpy(ids, packed)
        self._pending_ids.clear()
        self._pending_values.clear()

    def _apply_numpy(self, ids, packed):
        if packed.shape != (len(ids), 17) or not np.isfinite(packed).all():
            raise ValueError("Invalid metric values.")
        sizes = packed[:, 16].astype(np.int64)
        if (sizes <= 0).any():
            raise ValueError("Metric bag sizes do not match their metadata.")
        for offset, destination, factor in (
            (0, self.single_sum, sizes[:, None]),
            (4, self.fused_sum, 1),
            (8, self.single_soft_sum, sizes[:, None]),
            (12, self.fused_soft_sum, 1),
        ):
            np.add.at(destination, ids, packed[:, offset:offset + 4] * factor)
        np.add.at(self.spectra_count, ids, sizes)
        np.add.at(self.bag_count, ids, 1)

    def finalize(self):
        self._flush_pending()
        seen = self.bag_count > 0
        if not seen.any():
            raise ValueError("No usable bags were evaluated.")
        arrays = (
            self.single_sum / np.maximum(self.spectra_count[:, None], 1),
            self.fused_sum / np.maximum(self.bag_count[:, None], 1),
            self.single_soft_sum / np.maximum(self.spectra_count[:, None], 1),
            self.fused_soft_sum / np.maximum(self.bag_count[:, None], 1),
        )
        totals = np.zeros((4, 4), dtype=np.float64)
        n_keys = 0
        for ids in self.split["by_key"].values():
            valid_ids = [i for i in ids if seen[i]]
            if valid_ids:
                for j, values in enumerate(arrays):
                    totals[j] += values[valid_ids].mean(axis=0)
                n_keys += 1
        totals /= n_keys
        names = ("single_bce", "fused_bce", "single_soft_tanimoto", "fused_soft_tanimoto")
        result = {name: float(totals[i] @ self.weights) for i, name in enumerate(names)}
        # Model selection is always the user's requested 50/50 average.
        result["loss"] = 0.5 * (result["single_bce"] + result["fused_bce"])
        result["heads"] = {
            head: {name: float(totals[j, i]) for j, name in enumerate(names)}
            for i, head in enumerate(_MODEL_HEAD_NAMES)
        }
        result.update(n_structures=n_keys, n_variants=int(seen.sum()),
                      n_spectra=int(self.spectra_count.sum()), n_bags=int(self.bag_count.sum()))
        return result


def _v1_device(device=None):
    result = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    if result.type not in ("cpu", "cuda"):
        raise ValueError("transformer_v1 supports CPU and CUDA devices.")
    if result.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable in this PyTorch environment.")
    return result


def _v1_autocast(device, amp):
    if amp and device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.autocast(device_type="cuda", dtype=dtype)
    return nullcontext()


_V1_MODEL_INPUT_FIELDS = (
    "mzs", "intensities", "peak_mask", "precursor_mz", "adduct_ids",
    "mode_ids", "collision_features", "peak_counts", "bag_index",
)


def _v1_batch_tensors(batch):
    """Enumerate checked tensor identities without reading GPU tensor contents."""
    result = [(name, batch[name]) for name in _V1_MODEL_INPUT_FIELDS]
    result.extend(("target:" + name, batch["targets"][name]) for name in _MODEL_HEAD_NAMES)
    result.extend(("layout:" + name, batch["bag_layout"][name])
                  for name in ("counts", "order", "destinations", "padding"))
    result.append(("bag_sizes", batch["bag_sizes"]))
    return result


class _V1BatchAudit:
    """Internal receipt invalidated by replacement or in-place tensor mutation."""

    def __init__(self, batch, model):
        self.model = model
        self.device = model.device
        self.tensors = [(name, value, value._version) for name, value in _v1_batch_tensors(batch)]
        self.layout_shape = (batch["bag_layout"]["n_bags"], batch["bag_layout"]["max_views"])


def _v1_is_audited_batch(batch, *, model=None):
    """Recognize only an unchanged internally audited batch, never a boolean flag."""
    if not isinstance(batch, dict):
        return False
    receipt = batch.get("_v1_audited")
    if not isinstance(receipt, _V1BatchAudit):
        return False
    if model is not None and (receipt.model is not model or receipt.device != model.device):
        return False
    try:
        if receipt.layout_shape != (batch["bag_layout"]["n_bags"], batch["bag_layout"]["max_views"]):
            return False
        current = _v1_batch_tensors(batch)
        return len(current) == len(receipt.tensors) and all(
            name == old_name and value is old_value and value._version == version
            for (name, value), (old_name, old_value, version) in zip(current, receipt.tensors)
        )
    except (KeyError, TypeError, AttributeError, RuntimeError):
        return False


def _v1_move_batch(batch, device, *, model=None):
    """Check CPU inputs once, share the four heads' layout, then transfer tensors.

    Internal collated batches contain CPU tensors, so value checks do not stall
    CUDA. Public hand-built batches still take the model's strict validation
    path. The receipt records tensor identity and mutation version; a modified
    batch cannot accidentally reuse the fast path.
    """
    device = torch.device(device)
    result = dict(batch)
    result.pop("_v1_audited", None)
    if model is not None:
        source_device = "cpu" if all(
            isinstance(batch.get(name), torch.Tensor) and batch[name].device.type == "cpu"
            for name in _V1_MODEL_INPUT_FIELDS
        ) else device
        values = model._validated_batch(batch, _prepare_device=source_device)
        n_bags = values["bag_layout"]["n_bags"]
        if not isinstance(batch.get("targets"), dict) or set(batch["targets"]) != set(_MODEL_HEAD_NAMES):
            raise ValueError("A training batch requires exactly the four fingerprint targets.")
        for name in _MODEL_HEAD_NAMES:
            target = batch["targets"][name]
            if (not isinstance(target, torch.Tensor) or target.shape != (n_bags, model.head_dims[name])
                    or not torch.isfinite(target).all() or not ((target == 0) | (target == 1)).all()):
                raise ValueError(f"Invalid shape or nonbinary targets in {name}.")
        result.update(values)
        result["bag_sizes"] = values["bag_layout"]["counts"].float()
    for name, value in list(result.items()):
        if isinstance(value, torch.Tensor):
            result[name] = value.to(device)
        elif name in ("targets", "bag_layout"):
            result[name] = {key: item.to(device) if isinstance(item, torch.Tensor) else item
                            for key, item in value.items()}
    if model is not None:
        result["_v1_audited"] = _V1BatchAudit(result, model)
    return result


def _v1_batches(iterator, size):
    iterator = iter(iterator)
    while True:
        batch = list(islice(iterator, size))
        if not batch:
            return
        yield batch


@torch.no_grad()
def validate_transformer_v1(
    model, prepared, *, split="test", batch_size=2, max_views=8,
    device=None, amp=True, head_weights=None, show_progress=True,
):
    """Evaluate every accepted spectrum with deterministic fusion bags.

    Single-spectrum BCE is averaged over all spectra of each SMILES. Fused BCE
    is averaged over that SMILES' fixed bags, including its final shorter bag.
    Both are then averaged over SMILES within a key and over keys. Selection
    loss is their 50/50 mean. This function never fits vocabulary/categories,
    updates model parameters or writes files. Final-validation overlap is allowed.
    Requesting final validation without a supplied final-validation table raises
    ValueError; prepare the data again with that table before evaluating it.
    """
    if split not in ("train", "test", "final_validation"):
        raise ValueError("split must be train, test or final_validation.")
    if split == "final_validation" and prepared.get("final_validation") is None:
        raise ValueError("Final-validation data was not provided; supply df_final_validation when preparing data.")
    for name, value in (("batch_size", batch_size), ("max_views", max_views)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if not prepared["ready"]:
        raise TransformerV1InputError(prepared)
    if (model.vocabulary != prepared["vocabulary"]
            or model.adduct_to_id != prepared["adduct_to_id"]
            or model.model_config["max_peaks"] != prepared["max_peaks"]):
        raise ValueError("Model vocabulary, adduct mapping or max_peaks differs from prepared data.")
    destination = model.device if device is None else _v1_device(device)
    if model.device != destination:
        model.to(destination)
    source = prepared[split]
    total_bags = sum(math.ceil(len(v["positions"]) / max_views) for v in source["variants"])
    accumulator = _TransformerV1Metrics(source, head_weights)
    was_training = model.training
    model.eval()
    try:
        batches = _v1_batches(_iter_validation_bags(source, max_views=int(max_views)), int(batch_size))
        progress = tqdm(batches, total=math.ceil(total_bags / batch_size),
                        desc=f"Validate {split}", unit="batch", disable=not show_progress)
        n_batches = math.ceil(total_bags / batch_size)
        for batch_number, bags in enumerate(progress):
            batch = collate_transformer_v1_bags(source, bags, prepared["adduct_to_id"], max_peaks=model.model_config["max_peaks"])
            batch = _v1_move_batch(batch, destination, model=model)
            with _v1_autocast(destination, amp):
                outputs = model(batch)
            details = _compute_transformer_v1_losses(outputs, batch, head_weights=head_weights)
            accumulator.update(bags, details)
            if show_progress and (batch_number == 0 or (batch_number + 1) % 20 == 0 or batch_number + 1 == n_batches):
                progress.set_postfix(bce=f"{float(details['loss']):.4f}", refresh=False)
            del outputs, details, batch
        return accumulator.finalize()
    finally:
        model.train(was_training)


def _v1_train_epoch(model, prepared, optimizer, scheduler, scaler, *, epoch, config, global_step, show_progress):
    source = prepared["train"]
    model.train()
    # Each epoch's structure/variant/view sampling can be reproduced independently.
    rng = np.random.default_rng(np.random.SeedSequence([config["seed"], epoch]))
    n_keys = len(source["by_key"])
    n_batches = math.ceil(n_keys / config["batch_size"])
    bag_iterator = _sample_training_bags(source, rng, view_sizes=tuple(config["view_sizes"]))
    batches = _v1_batches(bag_iterator, config["batch_size"])
    progress = tqdm(batches, total=n_batches, desc=f"Epoch {epoch}/{config['epochs']} train",
                    unit="batch", disable=not show_progress)
    accumulator = _TransformerV1Metrics(source, config["head_weights"])
    optimizer.zero_grad(set_to_none=True)
    processed = 0
    window_keys = 0
    skipped_steps = 0
    for batch_number, bags in enumerate(progress):
        if batch_number % config["gradient_accumulation_steps"] == 0:
            window_keys = min(config["batch_size"] * config["gradient_accumulation_steps"], n_keys - processed)
        batch = collate_transformer_v1_bags(source, bags, prepared["adduct_to_id"], max_peaks=model.model_config["max_peaks"])
        batch = _v1_move_batch(batch, model.device, model=model)
        with _v1_autocast(model.device, config["amp"]):
            outputs = model(batch)
        details = _compute_transformer_v1_losses(
            outputs, batch, head_weights=config["head_weights"],
            single_loss_weight=config["single_loss_weight"], fused_loss_weight=config["fused_loss_weight"],
        )
        # The combined four-head check already rejected nonfinite loss/logits.
        # Correctly weight a shorter final micro-batch by its number of keys.
        scaled_loss = details["loss"] * (len(bags) / window_keys)
        scaler.scale(scaled_loss).backward()
        accumulator.update(bags, details)
        processed += len(bags)
        boundary = ((batch_number + 1) % config["gradient_accumulation_steps"] == 0 or processed == n_keys)
        if boundary:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip"], error_if_nonfinite=not scaler.is_enabled())
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= previous_scale:
                scheduler.step()
                global_step += 1
            else:
                skipped_steps += 1
            optimizer.zero_grad(set_to_none=True)
        if show_progress and (batch_number == 0 or (batch_number + 1) % 20 == 0 or batch_number + 1 == n_batches):
            progress.set_postfix(loss=f"{float(details['loss'].detach()):.4f}", lr=f"{optimizer.param_groups[0]['lr']:.2g}", refresh=False)
        del outputs, details, scaled_loss, batch
    metrics = accumulator.finalize()
    sw, fw = config["single_loss_weight"], config["fused_loss_weight"]
    metrics["training_loss"] = (sw * metrics["single_bce"] + fw * metrics["fused_bce"]) / (sw + fw)
    metrics["skipped_optimizer_steps"] = skipped_steps
    return metrics, global_step


def _v1_cpu_state(model):
    return {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}


def _v1_rng_state():
    state = np.random.get_state()
    return {
        "python": random.getstate(), "numpy": (state[0], state[1].tolist(), int(state[2]), int(state[3]), float(state[4])),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def _v1_restore_rng(state):
    random.setstate(state["python"])
    item = state["numpy"]
    np.random.set_state((item[0], np.asarray(item[1], dtype=np.uint32), item[2], item[3], item[4]))
    torch.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available() and state["cuda"]:
        if len(state["cuda"]) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])


def _v1_atomic_torch_save(value, path):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    try:
        torch.save(value, temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _v1_atomic_json(value, path):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _v1_atomic_csv(frame, path):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    try:
        frame.to_csv(temporary, index=False, encoding="utf-8-sig")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _v1_load_checkpoint(path):
    value = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(value, dict) or value.get("checkpoint_version") != 1 or value.get("module") != "transformer_v1":
        raise ValueError("This is not a supported transformer_v1 checkpoint.")
    required = {"model_state", "model_config", "vocabulary", "adduct_to_id", "training_config", "epoch"}
    if not required.issubset(value):
        raise ValueError(f"Checkpoint fields are missing: {sorted(required.difference(value))}.")
    return value


def load_transformer_v1(checkpoint_path, *, device=None):
    """Load model weights and all metadata from a trusted v1 checkpoint.

    Returns (model, metadata). The model is in evaluation mode. best.pt selects
    the best epoch; last.pt and epoch_XXXX.pt contain their own epoch's weights.
    To continue training instead, pass resume_from to fit_transformer_v1.
    """
    saved = _v1_load_checkpoint(checkpoint_path)
    model = FourHeadSpectrumTransformer(saved["vocabulary"], saved["adduct_to_id"], model_config=saved["model_config"])
    model.load_state_dict(saved["model_state"], strict=True)
    model.to(_v1_device(device)).eval()
    return model, saved


def _v1_checkpoint_every(value):
    """Accept False or a positive epoch interval, without treating True as one."""
    if value is False:
        return False
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError("checkpoint_every must be False or a positive integer.")
    return int(value)


def _v1_training_config(**values):
    # Migrate checkpoints that stored archive enablement in a separate field.
    legacy_archive_enabled = values.pop("save_epoch_checkpoints", True)
    if not isinstance(legacy_archive_enabled, bool):
        raise TypeError("Legacy save_epoch_checkpoints must be boolean.")
    if not legacy_archive_enabled:
        values["checkpoint_every"] = False
    values["checkpoint_every"] = _v1_checkpoint_every(values["checkpoint_every"])
    values.setdefault("run_final_validation", True)
    if not isinstance(values["run_final_validation"], bool):
        raise TypeError("run_final_validation must be boolean.")
    integer_names = ("epochs", "batch_size", "eval_batch_size", "gradient_accumulation_steps", "patience", "validation_max_views")
    for name in integer_names:
        value = values[name]
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
        values[name] = int(value)
    if isinstance(values["seed"], bool) or not isinstance(values["seed"], Integral) or values["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer.")
    values["seed"] = int(values["seed"])
    for name in ("learning_rate", "weight_decay", "warmup_epochs", "min_delta", "gradient_clip", "single_loss_weight", "fused_loss_weight"):
        value = values[name]
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be a finite nonnegative number.")
        values[name] = float(value)
    if values["learning_rate"] <= 0 or values["gradient_clip"] <= 0:
        raise ValueError("learning_rate and gradient_clip must be positive.")
    if values["single_loss_weight"] + values["fused_loss_weight"] <= 0:
        raise ValueError("At least one loss weight must be positive.")
    if not isinstance(values["amp"], bool):
        raise TypeError("amp must be boolean.")
    sizes = values["view_sizes"]
    if (not isinstance(sizes, (tuple, list)) or not sizes
            or any(isinstance(x, bool) or not isinstance(x, Integral) or x < 1 for x in sizes)):
        raise ValueError("view_sizes must be a nonempty sequence of positive integers.")
    values["view_sizes"] = [int(x) for x in sizes]
    values["head_weights"] = _v1_head_weights(values["head_weights"]).tolist()
    return values


_V1_UNSET = object()
_V1_TRAINING_DEFAULTS = {
    "epochs": 150, "batch_size": 2, "eval_batch_size": 2, "seed": 42,
    "learning_rate": 1e-4, "weight_decay": 0.01, "warmup_epochs": 2,
    "patience": 10, "min_delta": 0.0, "gradient_clip": 1.0, "amp": True,
    "gradient_accumulation_steps": 16, "single_loss_weight": 0.5,
    "fused_loss_weight": 0.5, "head_weights": None, "view_sizes": (1, 2, 4, 8),
    "validation_max_views": 8, "checkpoint_every": 10, "run_final_validation": False,
}


def _v1_resolve_training(saved_training, supplied):
    """Merge explicit overrides while preserving omitted checkpoint settings."""
    original = _v1_training_config(**saved_training) if saved_training is not None else None
    if original is not None and isinstance(saved_training.get("head_weights"), list):
        stored_weights = np.asarray(saved_training["head_weights"], dtype=np.float64)
        if math.isclose(float(stored_weights.sum()), 1.0, rel_tol=0, abs_tol=1e-12):
            # Preserve serialized normalized weights exactly across repeated resumes.
            original["head_weights"] = stored_weights.tolist()
    values = dict(_V1_TRAINING_DEFAULTS if original is None else original)
    for name, value in supplied.items():
        if value is _V1_UNSET or (value is None and name in ("epochs", "eval_batch_size")):
            continue
        values[name] = value
    if original is None and (supplied["eval_batch_size"] is None or supplied["eval_batch_size"] is _V1_UNSET):
        values["eval_batch_size"] = values["batch_size"]
    resolved = _v1_training_config(**values)
    if original is not None and (
        supplied["head_weights"] is _V1_UNSET
        or np.allclose(resolved["head_weights"], original["head_weights"], rtol=1e-12, atol=0)
    ):
        resolved["head_weights"] = list(original["head_weights"])
    changes = {} if original is None else {
        name: {"before": original[name], "after": value}
        for name, value in resolved.items() if value != original[name]
    }
    return resolved, original, changes


def _v1_schedule_plan(training, n_keys):
    """Describe the total warmup/cosine plan in optimizer updates."""
    effective_batch = training["batch_size"] * training["gradient_accumulation_steps"]
    updates = (n_keys + effective_batch - 1) // effective_batch
    total = updates * training["epochs"]
    warmup = min(round(training["warmup_epochs"] * updates), max(total - 1, 0))
    return {"updates_per_epoch": updates, "total_steps": total, "warmup_steps": warmup}


def fit_transformer_v1(
    df_train, df_test, df_final_validation=None, save_dir=None, *, vocabulary=None,
    epochs=None, batch_size=_V1_UNSET, eval_batch_size=None, seed=_V1_UNSET, device=None,
    model_config=None, learning_rate=_V1_UNSET, weight_decay=_V1_UNSET, warmup_epochs=_V1_UNSET,
    patience=_V1_UNSET, min_delta=_V1_UNSET, gradient_clip=_V1_UNSET, amp=_V1_UNSET,
    gradient_accumulation_steps=_V1_UNSET, single_loss_weight=_V1_UNSET, fused_loss_weight=_V1_UNSET,
    head_weights=_V1_UNSET, view_sizes=_V1_UNSET, validation_max_views=_V1_UNSET,
    checkpoint_every=_V1_UNSET, resume_from=None, show_progress=True, verbose=True,
    skip_audit=False,
):
    """Train the four-head model, restore the best epoch, optionally evaluate final.

    Parameters
    ----------
    df_train, df_test : pandas.DataFrame
        Cleaned spectra with cleaned_smiles, cleaned_inchikey14, four fingerprint
        columns and measured inputs. Train/test keys must be disjoint.
        Vocabulary is taken from DataFrame attrs unless
        supplied explicitly. Call prepare_transformer_v1_data to inspect issues
        without starting training. Fatal audit errors raise TransformerV1InputError.
    df_final_validation : pandas.DataFrame, False or None, default None
        A DataFrame enables one final evaluation after restoring the best model;
        its structure keys may overlap train/test. None, False or omission skips
        final-data auditing, prediction and final_validation.json. Other types,
        including True, are rejected. This call's input controls the behavior on
        resume, independent of whether an earlier run used a final set.
        Pass save_dir by keyword when omitting this DataFrame. Existing calls
        with four positional arguments remain supported.
    save_dir : str or pathlib.Path
        Parent folder. Each call creates a unique run subfolder; prior runs and
        source DataFrames are never overwritten. best.pt and last.pt are replaced
        atomically within this new folder. epoch_0010.pt etc are periodic full
        archives, including optimizer/scheduler/scaler/RNG and the best weights.
    vocabulary : dict, JSON path or None
        Frozen training vocabulary. No environment vocabulary is fitted here.
        If attrs are missing, explicitly supplying the matching vocabulary is
        required. Saved manifests on all splits must agree when present.
    epochs : int or None, default None
        Total planned epochs, not additional resume epochs. None means 150 for
        a new run, or the saved plan for a resumed run. May change on resume,
        but cannot be smaller than the checkpoint's completed epoch count.
    batch_size, eval_batch_size : int, optional
        Number of structure bags per batch, not spectrum rows. Each training bag
        uses one uniformly selected SMILES from a uniformly sampled key and up
        to one of view_sizes real spectra. For a new run, batch_size defaults
        to 2 and eval_batch_size to the resolved batch_size. On resume, omitted
        values inherit independently from the checkpoint; explicit values win.
    model_config : dict or None
        Architecture overrides; defaults implement the 1024-wide 16-layer model.
        Small configurations are supported for tests. The maximum peak count is
        255 by default. No old tools configuration is used.
    gradient_accumulation_steps : int, optional
        Combine micro-batches, correctly weighting a shorter final micro-batch.
        New-run default 16 with batch_size=2 gives up to 32 structure bags per
        optimizer update. Omitted values inherit on resume.
    learning_rate, weight_decay, warmup_epochs : float, optional
        New-run defaults are 1e-4, 0.01 and 2. Explicit resume overrides apply
        after loading optimizer state, retaining its moment estimates. A changed
        schedule is aligned to completed epochs under the new total plan;
        learning_rate is the base rate, not necessarily the current scheduled rate.
    seed, gradient_clip, amp : int, float, bool, optional
        New-run defaults are 42, 1.0 and True. A changed seed starts a new RNG
        sequence; otherwise checkpoint RNG state is restored.
    single_loss_weight, fused_loss_weight : float, optional
        Training BCE weights. Each head is averaged over bits, each bag over its
        own spectra, and structure bags equally. No pos_weight or ranking loss.
        Validation selection always uses 0.5*(single_bce+fused_bce). New runs
        default to 0.5 each; omitted values inherit on resume.
    head_weights : sequence/dict or None, optional
        Four nonnegative weights normalized to sum to one; None weights heads
        equally. Omission inherits on resume; explicit None resets equal weights.
        The same head weights are used for reporting and selection.
    view_sizes : sequence of int, optional
        Possible training bag sizes; new-run default (1, 2, 4, 8).
    validation_max_views : int, optional
        Deterministic bags cover every accepted validation spectrum exactly once.
        Single metrics average spectra per SMILES; fused metrics average bags
        per SMILES. Then average SMILES within keys and keys equally. New-run
        default 8. Changes to this or head_weights trigger re-evaluation of the
        saved best and last weights under the new selection metric.
    patience, min_delta : int, float, optional
        Stop after patience test evaluations without a strict improvement larger
        than min_delta. New-run defaults 10 and 0. Training/early-stop setting
        changes reset the non-improvement counter; best weights are retained.
    checkpoint_every : int or False, optional
        A positive integer saves an independent epoch_XXXX.pt archive every this
        many completed epochs; False disables these periodic archives. For
        example, 10 saves every 10 epochs and 20 every 20 epochs. True, zero,
        negative values and non-integers are rejected.
        last.pt is always updated every epoch and best.pt on improvement.
        Partial epochs are not saved. New-run default 10; omitted values inherit
        on resume and explicit values override the saved interval. Old checkpoint
        configurations with a separate archive switch remain supported.
    skip_audit : bool, default False
        False runs the complete per-spectrum audit for train, test and any
        supplied final-validation table. True prepares all supplied splits
        without repeating that full audit. Schema,
        vocabulary, structural consistency, grouping, frequencies and source
        signatures are still needed; batching retains its validity checks.
        This does not disable final evaluation when its DataFrame is supplied.
        The current call's value applies, defaulting to False even on resume.
    resume_from : path or None
        Continue a full last.pt/epoch_XXXX.pt checkpoint from its next epoch.
        All explicit training parameters override saved settings; omitted values
        inherit them. Final evaluation depends only on the current
        df_final_validation argument. Train/test content and row order, vocabulary and model
        architecture must match. Final data is checked only when enabled, against
        any remembered final signature. A new run folder preserves the source run.
        Unchanged schedules restore scheduler state exactly. Changing total
        epochs, updates per epoch or warmup rebuilds the same warmup/cosine plan
        at completed_epochs * new_updates_per_epoch, so current LR may change.
        global_step remains the actual historical update count. Configuration
        changes and the schedule plan are saved with each run/checkpoint.
        Exact numerical continuation additionally requires compatible hardware
        and deterministic kernels. Final validation is not evaluated per epoch.
        Use last.pt or an epoch archive for resume: a best.pt inherited from an
        earlier run can be inference-only until a new best epoch is reached.

    Returns
    -------
    result : dict
        model (best weights, eval mode), df_history, df_issues, best_epoch,
        best_val_loss, final_validation metrics (None if disabled), run_dir, paths, summary,
        training_config, model_config, resume_changes and scheduler_plan. No
        all-data dense target array is made. selection_revision in history marks
        a changed validation scoring definition; earlier scores use old settings.
        CUDA AMP prefers bfloat16 when available; CPU remains float32. Fourier
        calculations retain high precision before neural projections.
    """
    if not isinstance(show_progress, bool) or not isinstance(verbose, bool):
        raise TypeError("show_progress and verbose must be boolean.")
    if not isinstance(skip_audit, bool):
        raise TypeError("skip_audit must be boolean.")
    if df_final_validation is None or df_final_validation is False:
        run_final_validation = False
    elif isinstance(df_final_validation, pd.DataFrame):
        run_final_validation = True
    else:
        raise TypeError("df_final_validation must be a pandas DataFrame, False or None.")
    if save_dir is None:
        raise ValueError("save_dir is required; pass it by keyword when omitting df_final_validation.")
    destination = _v1_device(device)
    saved = _v1_load_checkpoint(resume_from) if resume_from is not None else None
    if saved is not None:
        required_resume = {
            "optimizer_state", "scheduler_state", "scaler_state", "rng_state",
            "best_model_state", "global_step", "bad_epochs", "best_epoch",
            "best_val_loss", "history", "source_signatures",
        }
        if not required_resume.issubset(saved):
            raise ValueError("Checkpoint is inference-only or incomplete; resume from a full last.pt or epoch_XXXX.pt archive.")
    training, previous_training, resume_changes = _v1_resolve_training(
        None if saved is None else saved["training_config"], {
            "epochs": epochs, "batch_size": batch_size, "eval_batch_size": eval_batch_size,
            "seed": seed, "learning_rate": learning_rate, "weight_decay": weight_decay,
            "warmup_epochs": warmup_epochs, "patience": patience, "min_delta": min_delta,
            "gradient_clip": gradient_clip, "amp": amp,
            "gradient_accumulation_steps": gradient_accumulation_steps,
            "single_loss_weight": single_loss_weight, "fused_loss_weight": fused_loss_weight,
            "head_weights": head_weights, "view_sizes": view_sizes,
            "validation_max_views": validation_max_views, "checkpoint_every": checkpoint_every,
            "run_final_validation": run_final_validation,
        },
    )
    if saved is None:
        architecture = _validated_model_config(model_config)
    else:
        if training["epochs"] < int(saved["epoch"]):
            raise ValueError("epochs is the total plan and cannot be smaller than the completed checkpoint epoch.")
        architecture = _validated_model_config(saved["model_config"])
        if model_config is not None and _validated_model_config(model_config) != architecture:
            raise ValueError("Resume model_config differs from the saved architecture.")
        if vocabulary is None:
            vocabulary = saved["vocabulary"]

    prepared = prepare_transformer_v1_data(
        df_train, df_test, df_final_validation if training["run_final_validation"] else None,
        vocabulary=vocabulary, skip_audit=skip_audit,
        max_peaks=architecture["max_peaks"], show_progress=show_progress, verbose=verbose,
    )
    if not prepared["ready"]:
        raise TransformerV1InputError(prepared)
    source_signatures = dict(prepared["source_signatures"])
    if saved is not None:
        if prepared["vocabulary"] != saved["vocabulary"] or prepared["adduct_to_id"] != saved["adduct_to_id"]:
            raise ValueError("Resume vocabulary or training adduct categories changed.")
        old_signatures = saved["source_signatures"]
        for name in ("train", "test"):
            if source_signatures[name] != old_signatures.get(name):
                raise ValueError(f"Resume {name} DataFrame changed in content/order; use the same input data.")
        old_final_signature = old_signatures.get("final_validation")
        if old_final_signature is not None:
            if training["run_final_validation"] and source_signatures["final_validation"] != old_final_signature:
                raise ValueError("Resume final_validation DataFrame changed in content/order.")
            # Remember an earlier final set without loading it while disabled.
            source_signatures["final_validation"] = old_final_signature

    scheduler_plan = _v1_schedule_plan(training, len(prepared["train"]["by_key"]))
    previous_plan = None if saved is None else _v1_schedule_plan(
        previous_training, len(prepared["train"]["by_key"]))
    schedule_replanned = saved is not None and scheduler_plan != previous_plan

    random.seed(training["seed"])
    np.random.seed(training["seed"] % (2**32))
    torch.manual_seed(training["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(training["seed"])
    model = FourHeadSpectrumTransformer(prepared["vocabulary"], prepared["adduct_to_id"], model_config=architecture).to(destination)
    model.initialize_output_bias(prepared["bit_frequencies"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=training["learning_rate"], weight_decay=training["weight_decay"])
    total_steps = scheduler_plan["total_steps"]
    warmup_steps = scheduler_plan["warmup_steps"]

    def lr_multiplier(step):
        if step < warmup_steps:
            return (step + 1) / max(warmup_steps, 1)
        fraction = min(max((step - warmup_steps) / max(total_steps - warmup_steps, 1), 0.0), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * fraction))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_multiplier)
    use_scaler = training["amp"] and destination.type == "cuda" and not torch.cuda.is_bf16_supported()
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    start_epoch, global_step, bad_epochs = 1, 0, 0
    best_epoch, best_val_loss, best_state = 0, math.inf, None
    history = []
    selection_revision = 0
    resume_baseline = None
    if saved is not None:
        model.load_state_dict(saved["model_state"], strict=True)
        optimizer.load_state_dict(saved["optimizer_state"])
        scheduler_state = deepcopy(saved["scheduler_state"])
        if schedule_replanned:
            scheduler_state["last_epoch"] = int(saved["epoch"]) * scheduler_plan["updates_per_epoch"]
            scheduler_state["_step_count"] = scheduler_state["last_epoch"] + 1
        if schedule_replanned or "learning_rate" in resume_changes:
            scheduler_state["base_lrs"] = [training["learning_rate"] for _ in optimizer.param_groups]
            scheduler_state["_last_lr"] = [
                base * lr_multiplier(scheduler_state["last_epoch"])
                for base in scheduler_state["base_lrs"]
            ]
        scheduler.load_state_dict(scheduler_state)
        # Loading AdamW state also restores old group settings; apply overrides last.
        for index, group in enumerate(optimizer.param_groups):
            group["weight_decay"] = training["weight_decay"]
            if schedule_replanned or "learning_rate" in resume_changes:
                group["initial_lr"] = scheduler.base_lrs[index]
                group["lr"] = scheduler.get_last_lr()[index]
        if use_scaler and saved["scaler_state"]:
            scaler.load_state_dict(saved["scaler_state"])
        start_epoch = int(saved["epoch"]) + 1
        global_step, bad_epochs = int(saved["global_step"]), int(saved["bad_epochs"])
        best_epoch, best_val_loss = int(saved["best_epoch"]), float(saved["best_val_loss"])
        best_state = saved["best_model_state"]
        history = list(saved["history"])
        selection_revision = int(saved.get("selection_revision", 0))
        for row in history:
            row.setdefault("selection_revision", 0)
        if "seed" not in resume_changes:
            _v1_restore_rng(saved["rng_state"])
        else:
            # Model initialization consumed randomness; start the requested sequence now.
            random.seed(training["seed"])
            np.random.seed(training["seed"] % (2**32))
            torch.manual_seed(training["seed"])
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(training["seed"])
        if set(resume_changes).difference({"checkpoint_every", "run_final_validation", "eval_batch_size"}):
            bad_epochs = 0
        if {"head_weights", "validation_max_views"}.intersection(resume_changes):
            # Compare both saved candidates under the new metric, not old loss values.
            validate_options = dict(split="test", batch_size=training["eval_batch_size"],
                                    max_views=training["validation_max_views"], amp=training["amp"],
                                    head_weights=training["head_weights"], show_progress=show_progress)
            last_score = float(validate_transformer_v1(model, prepared, **validate_options)["loss"])
            model.load_state_dict(best_state, strict=True)
            best_score = float(validate_transformer_v1(model, prepared, **validate_options)["loss"])
            if not math.isfinite(last_score) or not math.isfinite(best_score):
                raise FloatingPointError("Resume selection baseline is nonfinite.")
            if last_score < best_score:
                best_state = {name: value.detach().cpu().clone() for name, value in saved["model_state"].items()}
                best_epoch, best_val_loss = int(saved["epoch"]), last_score
            else:
                best_val_loss = best_score
            model.load_state_dict(saved["model_state"], strict=True)
            selection_revision += 1
            bad_epochs = 0
            resume_baseline = {"last_loss": last_score, "best_loss": best_score,
                               "selected_epoch": best_epoch, "selected_loss": best_val_loss}
        # Remove the old train/test-only audit flag from resumed checkpoints.
        saved.pop("audit_train_test", None)
        # Persist effective settings/states even if no further epoch is requested.
        saved.update(training_config=training, source_signatures=source_signatures,
                     scheduler_plan=scheduler_plan, scheduler_state=scheduler.state_dict(),
                     optimizer_state=optimizer.state_dict(), scaler_state=scaler.state_dict(),
                     rng_state=_v1_rng_state(), bad_epochs=bad_epochs, best_epoch=best_epoch,
                     best_val_loss=best_val_loss, best_model_state=best_state,
                     selection_revision=selection_revision, resume_changes=resume_changes,
                     resume_baseline=resume_baseline, skip_audit=skip_audit)

    run_dir = Path(save_dir).expanduser().resolve() / ("run_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:10])
    run_dir.mkdir(parents=True, exist_ok=False)
    paths = {name: str(run_dir / filename) for name, filename in {
        "best": "best.pt", "last": "last.pt", "config": "config.json", "vocabulary": "vocabulary.json",
        "history": "history.csv", "issues": "issues.csv", "final_validation": "final_validation.json",
    }.items()}
    if not training["run_final_validation"]:
        paths["final_validation"] = None
    metadata = {
        "module": "transformer_v1", "model_config": architecture, "training_config": training,
        "vocabulary_id": prepared["vocabulary"]["vocabulary_id"], "adduct_to_id": prepared["adduct_to_id"],
        "source_signatures": source_signatures, "summary": prepared["summary"],
        "resume_changes": resume_changes, "scheduler_plan": scheduler_plan,
        "schedule_replanned": schedule_replanned, "selection_revision": selection_revision,
        "resume_baseline": resume_baseline, "skip_audit": skip_audit,
        "resume_from": str(Path(resume_from).resolve()) if resume_from is not None else None,
        "device": str(destination), "torch_version": str(torch.__version__),
        "selection_metric": "0.5 * (structure_macro_single_bce + structure_macro_fused_bce)",
    }
    _v1_atomic_json(metadata, paths["config"])
    _v1_atomic_json(prepared["vocabulary"], paths["vocabulary"])
    _v1_atomic_csv(prepared["df_issues"], paths["issues"])
    if saved is not None:
        _v1_atomic_torch_save(saved, paths["last"])
        # This initial best file is inference-capable; improved epochs replace it
        # with a full resumable checkpoint. Never attach mismatched optimizer state.
        best_copy = {key: value for key, value in saved.items() if key not in (
            "optimizer_state", "scheduler_state", "scaler_state", "rng_state",
        )}
        best_copy.update(model_state=best_state, epoch=best_epoch, resumable=False)
        _v1_atomic_torch_save(best_copy, paths["best"])
        _v1_atomic_csv(pd.DataFrame(history), paths["history"])
        del saved
    if verbose:
        print(f"Training device: {destination}; save folder: {run_dir}")
        print(f"Structure bags/batch: {training['batch_size']}; accumulation: {training['gradient_accumulation_steps']}; "
              f"evaluation batch: {training['eval_batch_size']}; loss: single BCE + fused BCE.")
        if resume_changes:
            print(f"Resume overrides: {resume_changes}")
        if schedule_replanned:
            print(f"Learning-rate schedule realigned after {start_epoch - 1} completed epochs; "
                  f"updates/epoch={scheduler_plan['updates_per_epoch']}; current lr={optimizer.param_groups[0]['lr']:.6g}.")
        if resume_baseline is not None:
            print(f"Validation selection revision {selection_revision}; refreshed baseline: {resume_baseline}")
        final_status = "once after restoring best" if training["run_final_validation"] else "disabled"
        archive_status = f"every {training['checkpoint_every']} epochs" if training["checkpoint_every"] is not False else "disabled"
        print(f"Final validation: {final_status}; epoch archives: {archive_status}; "
              "best.pt and last.pt saving remains enabled.")
    stopped_early = bad_epochs >= training["patience"]
    last_epoch = start_epoch - 1
    for epoch in range(start_epoch, training["epochs"] + 1):
        if stopped_early:
            break
        train_metrics, global_step = _v1_train_epoch(
            model, prepared, optimizer, scheduler, scaler, epoch=epoch,
            config=training, global_step=global_step, show_progress=show_progress,
        )
        val_metrics = validate_transformer_v1(
            model, prepared, split="test", batch_size=training["eval_batch_size"],
            max_views=training["validation_max_views"], amp=training["amp"],
            head_weights=training["head_weights"], show_progress=show_progress,
        )
        score = float(val_metrics["loss"])
        if not math.isfinite(score):
            raise FloatingPointError("Validation loss is nonfinite; refusing to select or save this epoch.")
        improved = score < best_val_loss - training["min_delta"]
        if improved:
            best_val_loss, best_epoch, bad_epochs = score, epoch, 0
            best_state = _v1_cpu_state(model)
        else:
            bad_epochs += 1
        stopped_early = bad_epochs >= training["patience"]
        row = {
            "epoch": epoch, "global_step": global_step, "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "selection_revision": selection_revision,
            "train_loss": train_metrics["training_loss"], "train_single_bce": train_metrics["single_bce"],
            "train_fused_bce": train_metrics["fused_bce"], "val_loss": score,
            "val_single_bce": val_metrics["single_bce"], "val_fused_bce": val_metrics["fused_bce"],
            "val_single_soft_tanimoto": val_metrics.get("single_soft_tanimoto", 0.0),
            "val_fused_soft_tanimoto": val_metrics.get("fused_soft_tanimoto", 0.0),
            "best_epoch": best_epoch, "best_val_loss": best_val_loss,
            "bad_epochs": bad_epochs, "improved": improved,
            "skipped_optimizer_steps": train_metrics["skipped_optimizer_steps"],
        }
        for prefix, metrics in (("train", train_metrics), ("val", val_metrics)):
            for head, values in metrics.get("heads", {}).items():
                for name, value in values.items():
                    row[f"{prefix}_{head}_{name}"] = value
        history.append(row)
        payload = {
            "checkpoint_version": 1, "module": "transformer_v1", "epoch": epoch, "resumable": True,
            "global_step": global_step, "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(), "scheduler_state": scheduler.state_dict(),
            "scaler_state": scaler.state_dict(), "rng_state": _v1_rng_state(),
            "best_model_state": best_state, "best_epoch": best_epoch, "best_val_loss": best_val_loss,
            "bad_epochs": bad_epochs, "history": history, "model_config": architecture,
            "training_config": training, "vocabulary": prepared["vocabulary"],
            "adduct_to_id": prepared["adduct_to_id"], "source_signatures": source_signatures,
            "scheduler_plan": scheduler_plan, "selection_revision": selection_revision,
            "resume_changes": resume_changes, "resume_baseline": resume_baseline,
            "skip_audit": skip_audit,
        }
        if improved:
            _v1_atomic_torch_save(payload, paths["best"])
        _v1_atomic_torch_save(payload, paths["last"])
        if training["checkpoint_every"] is not False and epoch % training["checkpoint_every"] == 0:
            _v1_atomic_torch_save(payload, run_dir / f"epoch_{epoch:04d}.pt")
        _v1_atomic_csv(pd.DataFrame(history), paths["history"])
        del payload
        last_epoch = epoch
        if verbose:
            print(f"Epoch {epoch}/{training['epochs']} | train BCE {train_metrics['training_loss']:.6f} | "
                  f"val single {val_metrics['single_bce']:.6f} | val fused {val_metrics['fused_bce']:.6f} | "
                  f"val mean {score:.6f} | best {best_epoch} | patience {bad_epochs}/{training['patience']}")
    if best_state is None:
        raise RuntimeError("No completed epoch is available to select a best model.")
    model.load_state_dict(best_state, strict=True)
    model.eval()
    final_metrics = None
    if training["run_final_validation"]:
        final_metrics = validate_transformer_v1(
            model, prepared, split="final_validation", batch_size=training["eval_batch_size"],
            max_views=training["validation_max_views"], amp=training["amp"],
            head_weights=training["head_weights"], show_progress=show_progress,
        )
        _v1_atomic_json({"best_epoch": best_epoch, "best_val_loss": best_val_loss,
                         "metrics": final_metrics, "evaluations_this_run": 1}, paths["final_validation"])
    if verbose:
        final_status = f"final mean BCE {final_metrics['loss']:.6f}" if final_metrics is not None else "final validation skipped"
        print(f"Best epoch {best_epoch}; test mean BCE {best_val_loss:.6f}; "
              f"{final_status}; stopped early: {stopped_early}.")
    return {
        "model": model, "df_history": pd.DataFrame(history), "df_issues": prepared["df_issues"],
        "run_dir": str(run_dir), "paths": paths, "best_epoch": best_epoch,
        "best_val_loss": best_val_loss, "last_epoch": last_epoch, "stopped_early": stopped_early,
        "final_validation": final_metrics, "summary": prepared["summary"],
        "training_config": training, "model_config": architecture,
        "resume_changes": resume_changes, "scheduler_plan": scheduler_plan,
        "selection_revision": selection_revision, "resume_baseline": resume_baseline,
        "skip_audit": skip_audit,
        "vocabulary": prepared["vocabulary"], "adduct_to_id": prepared["adduct_to_id"],
    }


__all__ = [
    "FourHeadSpectrumTransformer", "TransformerV1InputError",
    "prepare_transformer_v1_data", "collate_transformer_v1_bags",
    "fit_transformer_v1", "validate_transformer_v1", "load_transformer_v1",
]
