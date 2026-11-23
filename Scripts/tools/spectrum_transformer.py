"""Trainable spectrum projections and a 384-wide fingerprint Transformer."""

from copy import deepcopy
import math
from numbers import Real

import torch
from torch import nn

from .spectrum_inputs import (
    _spectrum_config_signature,
    _validate_spectrum_metadata_config,
)


class SpectrumTransformer(nn.Module):
    """Predict 2048 fingerprint logits from already encoded spectrum batches.

    Parameters
    ----------
    config : dict
        Version-4 feature configuration used by SpectrumFourierEncoder.
        Input widths are inferred from its Fourier periods and metadata
        dimensions. With the default periods, peaks have 129 features;
        conditions have 64 + metadata_dim features. The configuration is
        copied so later edits cannot change this model's input contract.
    dropout : float, default 0.1
        Dropout probability in each Transformer layer, in the range [0, 1).
        Disabled by model.eval(). The two projection MLPs use GELU between
        their linear layers and do not apply additional dropout.
    ranking_temperature : float, default 10
        Finite positive initial temperature for candidate-ranking loss.
        Stored as a trainable log_temperature parameter. Its exponential
        is exposed through the ranking_temperature property; forward does
        not divide fingerprint logits by this temperature.

    Notes
    -----
    The peak and condition MLPs are separate trainable projections with
    widths input_dim -> 384 -> 384. Peak weights are shared across all peaks.
    The condition token precedes the peak tokens. Six independently
    initialized Pre-LN Transformer layers use eight attention heads and
    feed-forward widths 384 -> 1536 -> 384. No positional encoding or causal
    mask is applied. The output head is LayerNorm followed by Linear(384,
    2048) on position zero.

    forward returns logits without sigmoid, ready for BCEWithLogitsLoss.
    Labels, structure identifiers and issue tables are not model inputs and
    are never read. This class does not perform Fourier encoding, sampling,
    training, file I/O, candidate ranking or loss calculation.

    initialize_output_bias sets only the output bias from training-bit
    frequencies. Its initialization flag and log_temperature are included
    in state_dict so loading a trained model preserves both states.

    New Fourier batches carry a feature_config_signature, checked before
    inference. Older encoded dictionaries without a signature are accepted
    for compatibility; their vocabulary semantics cannot be verified from
    tensor dimensions alone. Reuse the same feature configuration.
    """

    def __init__(
        self, config: dict, *, dropout: float = 0.1,
        ranking_temperature: float = 10.0,
    ):
        super().__init__()
        _validate_spectrum_metadata_config(config)
        if (
            isinstance(dropout, bool) or not isinstance(dropout, Real)
            or not math.isfinite(dropout) or not 0 <= dropout < 1
        ):
            raise ValueError("dropout must be a finite real number in [0, 1).")
        if (
            isinstance(ranking_temperature, bool) or not isinstance(ranking_temperature, Real)
            or not math.isfinite(ranking_temperature) or ranking_temperature <= 0
        ):
            raise ValueError("ranking_temperature must be a finite positive real number.")

        self._feature_config = deepcopy(config)
        self._feature_signature = _spectrum_config_signature(config)
        self.peak_feature_dim = 4 * int(config["fourier_num_periods"]) + 1
        self.condition_feature_dim = 2 * int(config["fourier_num_periods"]) + int(config["metadata_dim"])
        self.max_peaks = int(config["max_peaks"])
        self.fingerprint_size = 2048
        self.d_model = 384
        self.nhead = 8
        self.num_layers = 6
        self.dim_feedforward = 1536
        self.dropout = float(dropout)

        self.peak_mlp = nn.Sequential(
            nn.Linear(self.peak_feature_dim, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.condition_mlp = nn.Sequential(
            nn.Linear(self.condition_feature_dim, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )
        # Construct layers separately rather than cloning identical weights.
        self.transformer = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=self.d_model,
                nhead=self.nhead,
                dim_feedforward=self.dim_feedforward,
                dropout=self.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(self.num_layers)
        ])
        self.output_norm = nn.LayerNorm(self.d_model)
        self.output_head = nn.Linear(self.d_model, self.fingerprint_size)
        self.log_temperature = nn.Parameter(
            self.output_head.bias.new_tensor(math.log(float(ranking_temperature)))
        )
        self.register_buffer("_output_bias_initialized", torch.tensor(False, dtype=torch.bool))
        # Reject values that overflow or underflow the parameter dtype.
        self.ranking_temperature

    @property
    def feature_config(self) -> dict:
        """Return an independent copy of the feature configuration."""
        return deepcopy(self._feature_config)

    @property
    def device(self) -> torch.device:
        """Return the device holding this model's projection parameters."""
        return self.peak_mlp[0].weight.device

    @property
    def dtype(self) -> torch.dtype:
        """Return the parameter dtype used for incoming floating features."""
        return self.peak_mlp[0].weight.dtype

    @property
    def ranking_temperature(self) -> torch.Tensor:
        """Return the positive learnable scalar used only by ranking loss."""
        temperature = self.log_temperature.exp()
        if not bool(torch.isfinite(temperature) & (temperature > 0)):
            raise ValueError("The learned ranking temperature must remain finite and positive.")
        return temperature

    @property
    def output_bias_initialized(self) -> bool:
        """Report whether training-bit frequencies have initialized the bias."""
        return bool(self._output_bias_initialized.item())

    def initialize_output_bias(self, bit_frequencies, *, eps: float = 1e-6) -> None:
        """Set fingerprint-output bias to the log odds of training-bit frequencies.

        Parameters
        ----------
        bit_frequencies : array-like or torch.Tensor
            One finite frequency in [0, 1] for each of the 2048 fingerprint
            bits, computed only from training labels. Must be one-dimensional.
            Frequencies should follow the same structure-balanced sampling
            distribution as training, including multiple labels per structure.
        eps : float, default 1e-6
            Clip frequencies to [eps, 1 - eps] before computing log odds.
            Must be finite, at least float64 machine epsilon, and less than
            0.5. Clipping makes absent and always-present bits finite.

        Notes
        -----
        Copies log(p / (1 - p)) into output_head.bias without gradients.
        Output weights, other parameters and the caller's input are unchanged.
        Sets a persistent initialization flag. An explicit call always applies
        the supplied frequencies; the training wrapper can use the flag to
        avoid resetting the bias of an already initialized or loaded model.
        """
        if (
            isinstance(eps, bool) or not isinstance(eps, Real)
            or not math.isfinite(eps) or not torch.finfo(torch.float64).eps <= eps < 0.5
        ):
            raise ValueError("eps must be finite, at least float64 epsilon, and less than 0.5.")
        frequencies = torch.as_tensor(bit_frequencies, device=self.output_head.bias.device)
        if frequencies.is_complex():
            raise TypeError("bit_frequencies must contain real numbers.")
        if frequencies.ndim != 1 or frequencies.shape[0] != self.fingerprint_size:
            raise ValueError("bit_frequencies must have shape (2048,).")
        if not bool(torch.isfinite(frequencies).all()) or bool(((frequencies < 0) | (frequencies > 1)).any()):
            raise ValueError("bit_frequencies must be finite and lie in [0, 1].")
        with torch.no_grad():
            probabilities = frequencies.to(dtype=torch.float64).clamp(float(eps), 1.0 - float(eps))
            bias = torch.logit(probabilities).to(dtype=self.output_head.bias.dtype)
            if not bool(torch.isfinite(bias).all()):
                raise ValueError("Frequency log odds must be finite in the model parameter dtype.")
            self.output_head.bias.copy_(bias)
            self._output_bias_initialized.fill_(True)

    def _prepare_inputs(self, encoded: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Validate encoded inputs and move only model features to its device."""
        if not isinstance(encoded, dict):
            raise TypeError("encoded must be a dictionary from SpectrumFourierEncoder.")
        if encoded.get("feature_config_signature", self._feature_signature) != self._feature_signature:
            raise ValueError("Encoded feature configuration does not match the model.")
        for name in ("peak_features", "condition_features", "padding_mask"):
            if name not in encoded:
                raise KeyError(f"Missing encoded field: {name!r}")
            if not isinstance(encoded[name], torch.Tensor):
                raise TypeError(f"encoded[{name!r}] must be a tensor.")

        peaks = encoded["peak_features"]
        conditions = encoded["condition_features"]
        mask = encoded["padding_mask"]
        if not peaks.is_floating_point() or not conditions.is_floating_point():
            raise TypeError("Peak and condition features must be real floating-point tensors.")
        if peaks.ndim != 3 or peaks.shape[-1] != self.peak_feature_dim:
            raise ValueError(f"peak_features must have shape (B, L, {self.peak_feature_dim}).")
        size, length, _ = peaks.shape
        if length > self.max_peaks:
            raise ValueError(f"Encoded peak length exceeds config max_peaks={self.max_peaks}.")
        if conditions.shape != (size, self.condition_feature_dim):
            raise ValueError(f"condition_features must have shape (B, {self.condition_feature_dim}).")
        if mask.dtype != torch.bool or mask.shape != (size, length + 1):
            raise ValueError("padding_mask must be bool with shape (B, L+1).")

        mask = mask.to(device=self.device)
        if mask[:, 0].any() or (mask[:, :-1] & ~mask[:, 1:]).any():
            raise ValueError("The condition position must be valid and peak padding must be trailing.")
        if size and (length == 0 or mask[:, 1:].all(dim=1).any()):
            raise ValueError("Each retained spectrum must have at least one valid peak.")

        peaks = peaks.to(device=self.device, dtype=self.dtype)
        conditions = conditions.to(device=self.device, dtype=self.dtype)
        # Clear padding before either linear layer; 0 * NaN is still NaN.
        peaks = peaks.masked_fill(mask[:, 1:].unsqueeze(-1), 0)
        if not torch.isfinite(peaks).all() or not torch.isfinite(conditions).all():
            raise ValueError("Valid peak features and condition features must be finite.")
        return peaks, conditions, mask

    def _project_tokens(
        self, peaks: torch.Tensor, conditions: torch.Tensor, mask: torch.Tensor,
    ) -> torch.Tensor:
        """Apply the two MLPs and prepend the condition token to peak tokens."""
        peak_tokens = self.peak_mlp(peaks)
        # Linear biases can make padded tokens nonzero even from zero inputs.
        peak_tokens = peak_tokens.masked_fill(mask[:, 1:].unsqueeze(-1), 0)
        condition_token = self.condition_mlp(conditions).unsqueeze(1)
        return torch.cat((condition_token, peak_tokens), dim=1)

    def encode_tokens(self, encoded: dict) -> torch.Tensor:
        """Inspect the two MLP outputs before Transformer attention.

        Parameters
        ----------
        encoded : dict
            Fourier output accepted by forward. This method performs the
            same shape, mask, numerical and optional configuration checks.

        Returns
        -------
        tokens : torch.Tensor
            Shape (B, L+1, 384) on the model device. Position zero is the
            condition token; remaining positions are peak tokens. Padded
            peak tokens are zero. No attention or output head is applied.

        Notes
        -----
        Tokens depend on trainable MLP parameters and are not fixed Fourier
        features. This method does not change or add entries to encoded.
        """
        peaks, conditions, mask = self._prepare_inputs(encoded)
        return self._project_tokens(peaks, conditions, mask)

    def forward(self, encoded: dict) -> torch.Tensor:
        """Return one 2048-bit fingerprint logit vector per retained spectrum.

        Parameters
        ----------
        encoded : dict
            Output from SpectrumFourierEncoder. Required floating tensors
            are peak_features (B, L, peak_feature_dim) and condition_features
            (B, condition_feature_dim). padding_mask must be bool (B, L+1),
            with False at position zero, False for real peaks and True for
            trailing padding. Nonempty batches require at least one valid
            peak per spectrum and L <= config['max_peaks'].
            Features move to the model's device and parameter dtype without
            changing the input dictionary. targets and association fields
            are optional and ignored; they remain with the caller.

        Returns
        -------
        logits : torch.Tensor
            Shape (B, 2048), on the model device, in the same row order as
            encoded. No sigmoid or threshold is applied. An empty batch
            returns shape (0, 2048) without entering attention layers.

        Raises
        ------
        KeyError
            If a required feature field is missing.
        TypeError
            If encoded or its feature tensors have unsupported types.
        ValueError
            If shapes, padding, finite values or a supplied configuration
            signature do not match this model's input contract.

        Notes
        -----
        Use model.eval() with torch.inference_mode() for output inspection.
        As with other PyTorch modules, construction alone does not select
        evaluation mode; training-mode attention uses dropout. This method
        never skips or reorders rows. Row-level issues should be inspected
        in encoded['df_issues'] before model execution.
        """
        peaks, conditions, mask = self._prepare_inputs(encoded)
        tokens = self._project_tokens(peaks, conditions, mask)
        if tokens.shape[0]:
            for layer in self.transformer:
                tokens = layer(tokens, src_key_padding_mask=mask)
        return self.output_head(self.output_norm(tokens[:, 0]))
