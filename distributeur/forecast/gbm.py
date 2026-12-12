"""Global gradient-boosting forecaster: one LightGBM model for all series and horizons.

Direct multi-horizon: one training row per series x origin x horizon day (1 to 28). The
model sees, at the origin, the recent level of the series (means over 7 to 112 days, same
weekday means, zero share, days since the last sale), its price at the origin compared with
its recent prices, the store and department, and, for the target day, what the calendar
already knows: weekday, month, events and SNAP days.

No leak: every feature of a row is computed from days up to its origin, except the calendar
of the target day, which is known in advance. Prices after the origin are never used (the
price of the target day is assumed unchanged). Training origins are taken every 7 days over
the two years before the fold origin, with targets that end on or before it.

Intervals come from two quantile models (5% and 95%) trained on the same rows.
"""

from __future__ import annotations

import dataclasses
import warnings

import numpy as np
import pandas as pd

from .baselines import Forecast
from .protocol import INTERVAL_LEVEL, MAX_HORIZON, DemandMatrix

WINDOWS = (7, 14, 28, 56, 112)
SAME_WEEKDAY_WEEKS = (4, 8)
TRAIN_ORIGINS = 104
ORIGIN_STEP = 7
MIN_HISTORY = (
    8 * 7 * 2
)  # days before the first training origin, for the longest features

# Promotions are not labelled in M5: a price at least 10% under the highest price of the last
# 8 weeks (the "regular" price) is read as one.
PROMO_FEATURES = False
PROMO_DEPTH = 0.10
# Suspected stock-outs (7+ zero days in a row on a product that sold 1+ unit a day over the 28
# days before) are censored demand: drop those days from the training targets.
CLEAN_STOCKOUTS = False
STOCKOUT_MIN_DAYS = 7
STOCKOUT_MIN_RATE = 1.0

PARAMS = {
    "objective": "tweedie",
    "tweedie_variance_power": 1.5,
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 200,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbose": -1,
    "num_threads": 0,
    "seed": 20161,
}
NUM_ROUNDS = 400
QUANTILE_ROUNDS = 200


@dataclasses.dataclass
class Inputs:
    """Everything the features need, aligned on the matrix series and on calendar days."""

    matrix: DemandMatrix
    # Calendar, one row per day from the first matrix day, beyond the history (known ahead).
    calendar: pd.DataFrame
    # Daily shelf price per series (n_series, n_matrix_days), NaN before a product is listed.
    price: np.ndarray

    @classmethod
    def build(
        cls, matrix: DemandMatrix, calendar: pd.DataFrame, prices: pd.DataFrame
    ) -> Inputs:
        cal = calendar.assign(date=pd.to_datetime(calendar["date"])).sort_values("date")
        cal = cal[cal["date"] >= matrix.days[0]].reset_index(drop=True)
        event = cal["event_name_1"].notna() | cal["event_name_2"].notna()
        cal = pd.DataFrame(
            {
                "date": cal["date"],
                "wm_yr_wk": cal["wm_yr_wk"].astype(int),
                "weekday": cal["date"].dt.day_of_week,
                "month": cal["date"].dt.month,
                "day_of_month": cal["date"].dt.day,
                "event": event.astype(int),
                "event_type": cal["event_type_1"]
                .fillna("none")
                .astype("category")
                .cat.codes,
                "snap": cal["snap"].astype(int),
            }
        )
        # Daily price: the weekly price of the day's Walmart week, for days of the history.
        weeks = cal["wm_yr_wk"].to_numpy()[: len(matrix.days)]
        keys = matrix.series[["store_id", "item_id"]]
        wide = prices.pivot_table(
            index=["store_id", "item_id"], columns="wm_yr_wk", values="sell_price"
        )
        wide = wide.reindex(pd.MultiIndex.from_frame(keys))
        wide = wide.reindex(columns=np.unique(weeks))
        col = {w: i for i, w in enumerate(wide.columns)}
        price = wide.to_numpy(dtype=float)[:, [col[w] for w in weeks]]
        return cls(matrix=matrix, calendar=cal, price=price)


def _codes(values: pd.Series) -> np.ndarray:
    return values.astype("category").cat.codes.to_numpy()


def features(inputs: Inputs, origin: int) -> pd.DataFrame:
    """Rows for every series x horizon day (1..28), using days up to index `origin`."""
    units = inputs.matrix.units
    n = units.shape[0]
    h = np.arange(1, MAX_HORIZON + 1)
    past = units[:, : origin + 1]

    cs = np.concatenate([np.zeros((n, 1)), past.cumsum(axis=1)], axis=1)
    per_series = {}
    for w in WINDOWS:
        per_series[f"mean_{w}"] = (cs[:, -1] - cs[:, -1 - w]) / w
    last28 = past[:, -28:]
    per_series["std_28"] = last28.std(axis=1)
    per_series["zero_share_28"] = (last28 == 0).mean(axis=1)
    sold = past > 0
    last_sale = np.where(
        sold.any(axis=1), past.shape[1] - 1 - np.argmax(sold[:, ::-1], axis=1), -1
    )
    first_sale = np.where(sold.any(axis=1), np.argmax(sold, axis=1), past.shape[1])
    per_series["days_since_sale"] = np.where(last_sale >= 0, origin - last_sale, 9999)
    per_series["age_days"] = np.maximum(origin - first_sale, -1)

    price = inputs.price[:, : origin + 1]
    now = price[:, -1]
    recent = price[:, -364:]
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        # All-NaN rows (product not listed in the last year) give NaN, which LightGBM handles.
        warnings.simplefilter("ignore", RuntimeWarning)
        mean_year = np.nanmean(recent, axis=1)
        per_series["price"] = now
        per_series["price_vs_year"] = now / mean_year
        per_series["price_vs_4w"] = now / price[:, -29]
        if PROMO_FEATURES:
            regular = np.nanmax(price[:, -56:], axis=1)
            per_series["price_vs_regular"] = now / regular
            per_series["promo"] = (now <= (1 - PROMO_DEPTH) * regular).astype(int)
    series = inputs.matrix.series
    per_series["store"] = _codes(series["store_id"])
    per_series["dept"] = _codes(series["dept_id"])
    per_series["cat"] = _codes(series["cat_id"])

    frame = pd.DataFrame({k: np.repeat(v, MAX_HORIZON) for k, v in per_series.items()})

    # Same weekday as the target day, over the last k weeks seen at the origin.
    for weeks in SAME_WEEKDAY_WEEKS:
        cols = []
        for hh in h:
            first_back = int(np.ceil(hh / 7))
            idx = origin + hh - 7 * np.arange(first_back, first_back + weeks)
            cols.append(units[:, idx].mean(axis=1))
        frame[f"same_weekday_{weeks}w"] = np.stack(cols, axis=1).ravel()

    cal = inputs.calendar.iloc[origin + h]
    for col in ("weekday", "month", "day_of_month", "event", "event_type", "snap"):
        frame[col] = np.tile(cal[col].to_numpy(), n)
    frame["horizon"] = np.tile(h, n)
    return frame


CATEGORICAL = ["store", "dept", "cat", "weekday", "event_type"]


def suspected_stockouts(units: np.ndarray) -> np.ndarray:
    """Boolean mask of days inside a suspected stock-out run (same rule as the data agent's
    suspected_stockout term). Only the days given are used, so a run is judged on the past."""
    mask = np.zeros(units.shape, bool)
    cum = np.concatenate([np.zeros((units.shape[0], 1)), units.cumsum(axis=1)], axis=1)
    for i, row in enumerate(units):
        zero = np.concatenate([[False], row == 0, [False]])
        edges = np.flatnonzero(np.diff(zero.astype(int)))
        for start, end in zip(edges[::2], edges[1::2], strict=True):
            if end - start < STOCKOUT_MIN_DAYS or start < 28:
                continue
            if (cum[i, start] - cum[i, start - 28]) / 28 >= STOCKOUT_MIN_RATE:
                mask[i, start:end] = True
    return mask


def training_set(inputs: Inputs, origin: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Rows from origins every 7 days before `origin`, whose 28 targets end by `origin`."""
    last = origin - MAX_HORIZON
    origins = [last - ORIGIN_STEP * k for k in range(TRAIN_ORIGINS)]
    origins = [o for o in origins if o >= MIN_HISTORY]
    censored = (
        suspected_stockouts(inputs.matrix.units[:, : origin + 1])
        if CLEAN_STOCKOUTS
        else None
    )
    xs, ys = [], []
    for o in origins:
        x = features(inputs, o)
        y = inputs.matrix.units[:, o + 1 : o + 1 + MAX_HORIZON].ravel()
        if censored is not None:
            keep = ~censored[:, o + 1 : o + 1 + MAX_HORIZON].ravel()
            x, y = x[keep], y[keep]
        xs.append(x)
        ys.append(y)
    return pd.concat(xs, ignore_index=True), np.concatenate(ys)


def fit(
    x: pd.DataFrame, y: np.ndarray, params: dict | None = None, rounds: int = NUM_ROUNDS
):
    import lightgbm as lgb

    data = lgb.Dataset(x, y, categorical_feature=CATEGORICAL, free_raw_data=False)
    return lgb.train(params or PARAMS, data, num_boost_round=rounds)


def predict_days(model, inputs: Inputs, origins) -> np.ndarray:
    """Daily forecasts from each origin, shape (n_series, len(origins), 28)."""
    n = inputs.matrix.units.shape[0]
    x = pd.concat([features(inputs, o) for o in origins], ignore_index=True)
    pred = np.clip(model.predict(x), 0, None).reshape(len(origins), n, MAX_HORIZON)
    return pred.transpose(1, 0, 2)


def forecast(inputs: Inputs, origin: int, intervals: bool = True) -> Forecast:
    """Train on the history up to `origin` (a day index) and forecast the next 28 days."""
    x, y = training_set(inputs, origin)
    model = fit(x, y)
    x_now = features(inputs, origin)
    n = inputs.matrix.units.shape[0]
    point = np.clip(model.predict(x_now), 0, None).reshape(n, MAX_HORIZON)
    if not intervals:
        return Forecast(point, point, point)
    tail = (1 - INTERVAL_LEVEL) / 2
    bounds = []
    for alpha in (tail, 1 - tail):
        params = PARAMS | {"objective": "quantile", "alpha": alpha}
        q = fit(x, y, params, QUANTILE_ROUNDS)
        bounds.append(np.clip(q.predict(x_now), 0, None).reshape(n, MAX_HORIZON))
    lower = np.minimum(bounds[0], point)
    upper = np.maximum(bounds[1], point)
    return Forecast(point, lower, upper)
