"""Cartesian state vectors, frame-tagged to prevent silent frame misuse."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np

from .frames import Frame


@dataclass(frozen=True)
class StateVector:
    """A position/velocity pair tagged with its reference frame.

    Tagging the frame on the dataclass -- rather than passing bare
    `np.ndarray` position/velocity pairs around -- is the single
    highest-value defensive-design decision in this codebase: it makes
    it impossible to silently feed an ECEF vector into a function that
    expects ECI (or vice versa) without an explicit, visible conversion.
    """

    r: np.ndarray
    v: np.ndarray
    epoch: datetime
    frame: Frame = Frame.ECI

    def __post_init__(self) -> None:
        r = np.asarray(self.r, dtype=float).reshape(3)
        v = np.asarray(self.v, dtype=float).reshape(3)
        object.__setattr__(self, "r", r)
        object.__setattr__(self, "v", v)
        if self.epoch.tzinfo is None:
            object.__setattr__(self, "epoch", self.epoch.replace(tzinfo=timezone.utc))

    def as_array(self) -> np.ndarray:
        """Return the 6-vector [r, v] concatenation (for integrators)."""
        return np.concatenate([self.r, self.v])

    @classmethod
    def from_array(
        cls, y: np.ndarray, epoch: datetime, frame: Frame = Frame.ECI
    ) -> "StateVector":
        y = np.asarray(y, dtype=float).reshape(6)
        return cls(r=y[:3], v=y[3:], epoch=epoch, frame=frame)
