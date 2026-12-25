"""Turn a classifier's raw scores into class names with percentages.

Names and the scoring rule come from the ``classification`` section of the
model's manifest. The rule cannot be inferred: raw scores and probabilities have
the same shape, and applying softmax to probabilities gives believable, wrong
percentages.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

TOP_CLASSES = 5
_ACTIVATIONS = ("softmax", "sigmoid", "none")


@dataclass(frozen=True)
class ClassLabels:
    names: tuple[str, ...]
    activation: str

    @classmethod
    def from_manifest(cls, settings: Any, output_elems: int) -> "ClassLabels":
        if not isinstance(settings, Mapping) or set(settings) != {"activation", "labels"}:
            raise ValueError("manifest classification needs exactly activation and labels")
        activation, names = settings["activation"], settings["labels"]
        if activation not in _ACTIVATIONS:
            raise ValueError(
                f"classification activation must be one of {', '.join(_ACTIVATIONS)}"
            )
        if not isinstance(names, list) or not all(
            isinstance(name, str) and name.strip() for name in names
        ):
            raise ValueError("classification labels must be a list of non-empty names")
        if len(names) != output_elems:
            raise ValueError(
                f"classification has {len(names)} labels but the model has "
                f"{output_elems} outputs"
            )
        return cls(names=tuple(names), activation=activation)

    def check_probe(self, output: np.ndarray) -> None:
        """Catch raw scores declared as probabilities, using a real output."""
        if self.activation == "none" and (output.min() < -1e-3 or output.max() > 1 + 1e-3):
            raise ValueError(
                "classification activation is none, but the model's outputs are not "
                "probabilities; use softmax or sigmoid"
            )

    def top(self, output: np.ndarray) -> list[dict[str, Any]]:
        """The most likely classes, best first."""
        scores = np.asarray(output, dtype=np.float64).reshape(-1)
        # Rank the raw scores: they still differ where percentages round to a tie.
        best = np.argsort(-scores, kind="stable")[:TOP_CLASSES]
        if self.activation == "softmax":
            # Subtracting the maximum keeps exp() from overflowing.
            scores = np.exp(scores - scores.max())
            scores /= scores.sum()
        elif self.activation == "sigmoid":
            scores = 1.0 / (1.0 + np.exp(-np.clip(scores, -500, 500)))
        return [
            {
                "label": self.names[index],
                "percent": round(float(scores[index]) * 100, 2),
                "class_index": int(index),
            }
            for index in best
        ]
