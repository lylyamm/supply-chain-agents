"""Evaluation protocol: time-based folds, horizons and the demand matrix.

A fold is a forecast origin: the model may use every day up to and including the origin, and
is scored on the next 28 days. Nothing after the origin is ever used for training, and the
test fold is never used to choose a method or a setting.

    validation  origins 2016-01-31, 2016-02-28, 2016-03-27  (choose and tune)
    test        origin  2016-04-24, scored on 2016-04-25 to 2016-05-22  (report once)

Horizons: 7 days (days 1 to 7 after the origin) and 28 days (days 1 to 28). Both are read
from the same 28-day forecast, so the 7-day score is the first week of the 28-day one.
"""

from __future__ import annotations

import datetime as dt
import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd

HORIZONS = (7, 28)
MAX_HORIZON = max(HORIZONS)
INTERVAL_LEVEL = 0.90  # prediction intervals are central 90% intervals
HISTORY_START = dt.date(2011, 1, 29)
HISTORY_END = dt.date(2016, 5, 22)


@dataclass(frozen=True)
class Fold:
    name: str
    role: str  # "validation" or "test"
    origin: dt.date  # last day the model may see

    @property
    def first_day(self) -> dt.date:
        return self.origin + dt.timedelta(days=1)

    @property
    def last_day(self) -> dt.date:
        return self.origin + dt.timedelta(days=MAX_HORIZON)


FOLDS = (
    Fold("val_1", "validation", dt.date(2016, 1, 31)),
    Fold("val_2", "validation", dt.date(2016, 2, 28)),
    Fold("val_3", "validation", dt.date(2016, 3, 27)),
    Fold("test", "test", dt.date(2016, 4, 24)),
)


def check_folds(folds: tuple[Fold, ...] = FOLDS) -> None:
    """Folds are ordered, do not overlap, fit in the history, and the test fold is last."""
    for earlier, later in itertools.pairwise(folds):
        if not earlier.last_day <= later.origin:
            raise ValueError(
                f"{earlier.name} is scored on days {later.name} may train on"
            )
    if folds[-1].role != "test" or any(f.role == "test" for f in folds[:-1]):
        raise ValueError("Exactly one test fold, and it must be the last one.")
    if folds[-1].last_day != HISTORY_END:
        raise ValueError("The test fold must end on the last day of history.")


@dataclass
class DemandMatrix:
    """Daily units, one row per series (store x item), one column per day.

    Days before a product's first sale in a store are 0: M5 starts each series at its
    first sale, and a product not yet listed sells nothing.
    """

    # Columns store_id, item_id, dept_id, cat_id; row i describes matrix row i.
    series: pd.DataFrame
    days: pd.DatetimeIndex
    # Shape (n_series, n_days), float.
    units: np.ndarray

    @classmethod
    def from_long(cls, sales: pd.DataFrame) -> DemandMatrix:
        keys = ["store_id", "item_id", "dept_id", "cat_id"]
        days = pd.date_range(HISTORY_START, HISTORY_END, freq="D")
        frame = sales.assign(date=pd.to_datetime(sales["date"])).pivot_table(
            index=keys, columns="date", values="units", aggfunc="sum", fill_value=0
        )
        frame = frame.reindex(columns=days, fill_value=0).sort_index()
        return cls(
            series=frame.index.to_frame(index=False),
            days=days,
            units=frame.to_numpy(dtype=float),
        )

    def day_index(self, day: dt.date) -> int:
        return int(self.days.get_loc(pd.Timestamp(day)))

    def history(self, fold: Fold) -> np.ndarray:
        """Everything the model may see for this fold: days up to and including the origin."""
        return self.units[:, : self.day_index(fold.origin) + 1]

    def actuals(self, fold: Fold) -> np.ndarray:
        """The 28 days the fold is scored on."""
        start = self.day_index(fold.first_day)
        return self.units[:, start : start + MAX_HORIZON]
