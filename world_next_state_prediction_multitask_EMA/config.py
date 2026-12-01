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
    history_steps: int = 24
    time_scale_hours: float = 24.0
    dynamics_step_hours: float = 6.0
    dynamics_max_steps: int = 32
    ema_schedule: str = "fixed"
    ema_decay: float = 0.996
    ema_end: float = 1.0
    prototype_decay: float = 0.99
    dynamics: bool = True
    imputation: bool = True
    cross_modal_update: bool = True
    use_patient_state: bool = True
    history_encoding: str = "parallel"
    backbone_ffn_dim: Optional[int] = None
    backbone_attention_dropout: Optional[float] = None
    encoder_layers: int = 1

    def __post_init__(self):
        self.modalities = tuple(self.modalities)

    @classmethod
    def from_checkpoint(cls, values):
        values = dict(values)
        values.pop("experts", None)
        values.pop("top_k", None)
        values.setdefault("image_step", values.get("image_patch", 32))
        values.setdefault("ecg_step", values.get("ecg_patch", 24))
        values.setdefault("image_patch", 32)
        values.setdefault("ecg_patch", 24)
        values.setdefault("history_steps", 24)
        values.setdefault("ema_schedule", "fixed")
        values.setdefault("ema_end", 1.0)
        return cls(**values)


@dataclass
class LossConfig:
    objective: str = "target_state"
    prediction: float = 1.0
    prediction_targets: int = 1
    update: float = 1.0
    anchor: float = 1.0
    task: float = 0.0
    variance: float = 0.1
    covariance: float = 0.01
    balance: float = 0.01
    inferred_target_weight: float = 0.25
    hide_probability: float = 0.3
    whole_modality_probability: float = 0.1
    block_probability: float = 0.2
    block_hours: float = 12.0
    rollout_horizons_hours: tuple = ()

    def __post_init__(self):
        self.rollout_horizons_hours = tuple(self.rollout_horizons_hours)
