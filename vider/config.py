from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import yaml


@dataclass(frozen=True)
class ViDeRConfig:
    votes_per_prompt: int = 32
    training_slots: int = 16
    occlusion_ratio: float = 0.6
    weight_delta: float = 1e-6
    min_scoreable: int = 2
    backfill: bool = False
    require_answer_span: bool = False
    temperature: float = 1.0

    @classmethod
    def from_yaml(cls, path):
        with Path(path).open(encoding="utf-8") as stream:
            return cls(**yaml.safe_load(stream))

    def __post_init__(self):
        if not 1 <= self.training_slots <= self.votes_per_prompt:
            raise ValueError("The number of training slots must be between one and the number of votes")
        if not 0 <= self.min_scoreable <= self.training_slots:
            raise ValueError("The minimum scoreable count must fit in the training slots")
        if not 0 <= self.occlusion_ratio <= 1 or not isfinite(self.weight_delta) or self.weight_delta <= 0:
            raise ValueError("The occlusion ratio must be in [0, 1] and the weight stabilizer must be positive")
        if not isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("The scoring temperature must be positive")


DEFAULT_CONFIG = ViDeRConfig()