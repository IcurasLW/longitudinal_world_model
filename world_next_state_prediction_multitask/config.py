from dataclasses import dataclass
from typing import Optional


@dataclass
class ModelConfig:
    modalities: tuple = ("image", "time_series", "text", "ecg")
    dim: int = 128
    compact_tokens: int = 32
    patient_tokens: int = 4
    heads: int = 4
    # 独立参数的 Transformer block 数量。
    backbone_layers: int = 2
    dropout: float = 0.1
    text_dim: int = 768
    ts_features: int = 17
    ecg_channels: int = 12
    image_patch: int = 16
    image_step: int = 8
    image_encoder: str = "vit_patch"
    image_cnn_channels: int = 256  # 仅兼容旧配置字段；ViT patch encoder 不使用。
    ecg_patch: int = 64
    ecg_step: int = 32
    time_scale_hours: float = 24.0
    dynamics_step_hours: float = 6.0
    dynamics_max_steps: int = 32
    ema_decay: float = 0.996
    prototype_decay: float = 0.99
    dynamics: bool = True
    imputation: bool = True
    cross_modal_update: bool = True
    use_patient_state: bool = True
    # Target-state pretraining encodes all history together by default.
    history_encoding: str = "parallel"
    backbone_ffn_dim: Optional[int] = None
    backbone_attention_dropout: Optional[float] = None
    encoder_layers: int = 1

    def __post_init__(self):
        if self.image_encoder != "vit_patch":
            raise ValueError("image_encoder must be vit_patch")
        if self.history_encoding not in ("parallel", "recurrent"):
            raise ValueError("history_encoding must be parallel or recurrent")
        self.modalities = tuple(self.modalities)
        known = {"image", "time_series", "text", "ecg"}
        if not self.modalities or len(set(self.modalities)) != len(self.modalities):
            raise ValueError("modalities must be nonempty and unique")
        if set(self.modalities) - known:
            raise ValueError("Unsupported modality")
        if self.dim < 2 or self.heads < 1 or self.dim % self.heads:
            raise ValueError("dim must be divisible by heads")
        if type(self.encoder_layers) is not int or self.encoder_layers < 1:
            raise ValueError("encoder_layers must be a positive integer")
        for name in ("compact_tokens", "patient_tokens", "backbone_layers", "image_patch",
                     "image_step", "image_cnn_channels", "ecg_patch", "ecg_step", "dynamics_max_steps",
                     "text_dim", "ts_features", "ecg_channels"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        for name in ("image", "ecg"):
            patch, step = getattr(self, f"{name}_patch"), getattr(self, f"{name}_step")
            if any(not isinstance(value, int) or isinstance(value, bool) for value in (patch, step)):
                raise ValueError(f"{name}_patch and {name}_step must be integers")
            if step > patch:
                raise ValueError(f"{name}_step must not exceed {name}_patch")
        if self.time_scale_hours <= 0 or self.dynamics_step_hours <= 0:
            raise ValueError("Time scales must be positive")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if self.backbone_ffn_dim is not None and (
            type(self.backbone_ffn_dim) is not int or self.backbone_ffn_dim < 1
        ):
            raise ValueError("backbone_ffn_dim must be a positive integer")
        if self.backbone_attention_dropout is not None and not 0 <= self.backbone_attention_dropout < 1:
            raise ValueError("backbone_attention_dropout must be in [0, 1)")
        if not 0 <= self.ema_decay < 1 or not 0 <= self.prototype_decay < 1:
            raise ValueError("EMA decays must be in [0, 1)")

    @classmethod
    def from_checkpoint(cls, values):
        if "ts_patch" in values:
            raise ValueError("Checkpoint uses the previous time-series encoder; "
                             "train a new checkpoint with unpatched hourly inputs")
        if "backbone_layers" not in values:
            raise ValueError("Checkpoint uses the previous state-updater architecture; "
                             "train a new PatientStateTransformer checkpoint")
        if values.get("image_encoder") != "vit_patch":
            raise ValueError("Checkpoint uses the previous image CNN; train a new ViT-patch checkpoint")
        values = dict(values)
        values.pop("experts", None)
        values.pop("top_k", None)
        # Existing checkpoints used non-overlapping patches.
        values.setdefault("image_step", values.get("image_patch", 32))
        values.setdefault("ecg_step", values.get("ecg_patch", 24))
        values.setdefault("image_patch", 32)
        values.setdefault("ecg_patch", 24)
        return cls(**values)


@dataclass
class LossConfig:
    # Predict one future target from history; retain the earlier experiment opt-in.
    objective: str = "target_state"
    prediction: float = 1.0
    update: float = 1.0
    anchor: float = 1.0
    # Classification is opt-in; pretraining uses no outcome labels.
    task: float = 0.0
    variance: float = 0.1
    covariance: float = 0.01
    balance: float = 0.01
    inferred_target_weight: float = 0.25
    hide_probability: float = 0.3
    whole_modality_probability: float = 0.1
    block_probability: float = 0.2
    block_hours: float = 12.0
    # Only supervise the main causal trajectory by default. Extra open-loop
    # future branches are opt-in, and disabled in the supplied run configs.
    rollout_horizons_hours: tuple = ()

    def __post_init__(self):
        if self.objective not in ("target_state", "masked_history", "joint"):
            raise ValueError("Unsupported JEPA objective")
        if self.objective == "target_state" and self.task > 0:
            raise ValueError("target_state pretraining does not use classification; set task=0")
        self.rollout_horizons_hours = tuple(self.rollout_horizons_hours)
        for name in ("hide_probability", "whole_modality_probability", "block_probability",
                     "inferred_target_weight"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        for name in ("prediction", "update", "anchor", "task", "variance", "covariance",
                     "balance", "block_hours"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be nonnegative")
        if any(h <= 0 for h in self.rollout_horizons_hours):
            raise ValueError("Rollout horizons must be positive")
