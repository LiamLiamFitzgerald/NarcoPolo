"""Time split with an embargo. Every fit takes a Split and refuses data at or after the cutoff."""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

import pandas as pd

from core.config import PATH, load, section

_S = section(load(PATH)[0], "split")


@dataclass(frozen=True)
class Split:
    cutoff: date
    embargo_days: int = _S["embargo_days"]
    test_days: int = _S["test_days"]

    def _d(self, frame: pd.DataFrame) -> pd.Series:
        return pd.to_datetime(frame["date"])

    def train(self, frame: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(frame[self._d(frame) < pd.Timestamp(self.cutoff)])

    def test(self, frame: pd.DataFrame) -> pd.DataFrame:
        lo = pd.Timestamp(self.cutoff + timedelta(days=self.embargo_days))
        hi = lo + pd.Timedelta(days=self.test_days)
        d = self._d(frame)
        return pd.DataFrame(frame[(d >= lo) & (d < hi)])

    def assert_train(self, frame: pd.DataFrame) -> None:
        late = self._d(frame) >= pd.Timestamp(self.cutoff)
        if late.any():
            raise ValueError(
                f"{int(late.sum())} training rows are at or after the cutoff {self.cutoff}: look-ahead"
            )


def folds(T: date, k_max: int) -> list[Split]:
    """Fold k tests days [T-wk+1, T-wk+w] (w = split.test_days); its cutoff is split.embargo_days before that."""
    w, e = _S["test_days"], _S["embargo_days"]
    return [Split(T - timedelta(days=w * k - 1 + e)) for k in range(1, k_max + 1)]


def small_boat_split(T: date, split: Mapping[str, Any] = _S) -> Split:
    """The level-2 split every small-boat fit uses: the oldest dark_small backtest fold's cut-off."""
    return Split(
        folds(T, split["n_folds_small"])[-1].cutoff, split["embargo_days"], split["test_days"]
    )
