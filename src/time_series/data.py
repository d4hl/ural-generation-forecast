from dataclasses import dataclass
from warnings import catch_warnings, simplefilter

import holidays
import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import MSTL
from statsmodels.tsa.stattools import adfuller, kpss

TZ = "Europe/Moscow"
START, END = "2024-01-01", "2026-12-01"
VAL_START = pd.Timestamp("2026-01-01", tz=TZ)
TEST_START = pd.Timestamp("2026-06-01", tz=TZ)
VALIDATION_PERIOD = ("2026-01-01", "2026-06-01")
TEST_PERIOD = ("2026-06-01", END)

HISTORY, HORIZON = 168, 24
SCALES = (12, 24, 168, 496)
MAX_HORIZON = max(SCALES)
MEAN, DAY, WEEK = "Простое среднее", "Как вчера", "Как неделю назад"


@dataclass(frozen=True)
class Dataset:
    series: pd.Series
    train: pd.Series
    refit: pd.Series
    validation: dict
    test: dict
    audit: pd.Series


def load_dataset(path):
    frame = pd.read_csv(path)
    times = pd.DatetimeIndex(
        pd.to_datetime(frame["timestamp_msk"], utc=True)
    ).tz_convert(TZ)
    values = pd.to_numeric(frame["generation_mw"], errors="coerce").to_numpy()
    grid = pd.date_range(START, END, freq="h", inclusive="left", tz=TZ)

    audit = pd.Series(
        {
            "Часов": len(grid),
            "Дубли": times.duplicated().sum(),
            "Пропуски": len(grid.difference(times)),
            "Часы вне сетки": len(times.difference(grid)),
            "Некорректные значения": (~np.isfinite(values) | (values <= 0)).sum(),
        },
        dtype=int,
    )
    issues = audit.iloc[1:]
    if issues.any():
        raise ValueError(f"CSV не прошёл проверку часовой сетки. {issues.to_dict()}")

    series = pd.Series(values, index=times, name="МВт").reindex(grid).astype(float)
    return Dataset(
        series=series,
        train=series.loc[series.index < VAL_START],
        refit=series.loc[series.index < TEST_START],
        validation=evaluation_window(series, VALIDATION_PERIOD),
        test=evaluation_window(series, TEST_PERIOD),
        audit=audit,
    )


def evaluation_window(series, period):
    upper = pd.Timestamp(period[1], tz=TZ)
    view = make_eval(series.loc[series.index < upper], period)
    for hours, eligible in view["eligible"].items():
        expected = view["origins"] + pd.Timedelta(hours=hours - 1) < upper
        np.testing.assert_array_equal(eligible, expected)
    return view


def stationarity_checks(train):
    decomposition = MSTL(train, periods=(24, 168), stl_kwargs={"robust": True}).fit()
    series_for_tests = {
        "Исходный уровень": train,
        "Разность за 24 часа": train.diff(24).dropna(),
        "Остаток MSTL": decomposition.resid.dropna(),
    }
    rows = []
    for name, series in series_for_tests.items():
        with catch_warnings():
            simplefilter("ignore")
            adf_stat, adf_p, *_ = adfuller(series, maxlag=48, autolag="AIC")
            kpss_stat, kpss_p, *_ = kpss(series, regression="c", nlags="auto")
        rows.append((name, adf_stat, adf_p, kpss_stat, kpss_p))
    return pd.DataFrame(
        rows, columns=["Ряд", "ADF", "p ADF", "KPSS", "p KPSS"]
    ).set_index("Ряд")


def russian_calendar(index):
    return holidays.country_holidays(
        "RU",
        years=range(index[0].year - 1, index[-1].year + 2),
        observed=True,
        expand=False,
        language="ru",
    )


def make_holiday_features(index):
    calendar = russian_calendar(index)
    days = pd.date_range(
        index[0].normalize() - pd.Timedelta(days=1),
        index[-1].normalize() + pd.Timedelta(hours=MAX_HORIZON + 48),
        freq="D",
    )
    holidays_by_day = pd.Series([day in calendar for day in days.date], index=days)
    working_weekend = [
        day.weekday() >= 5 and calendar.is_working_day(day) for day in days.date
    ]
    table = (
        pd.DataFrame(
            {
                "Праздник": holidays_by_day,
                "Вчера был праздник": holidays_by_day.shift(1),
                "Завтра праздник": holidays_by_day.shift(-1),
                "Рабочий выходной": working_weekend,
            }
        )
        .iloc[1:-1]
        .astype(bool)
    )
    flags = table.to_numpy()

    def features(times):
        positions = table.index.get_indexer(times.tz_convert(TZ).normalize())
        if (positions < 0).any():
            raise ValueError(
                "Цели прогноза выходят за границы подготовленного календаря"
            )
        return flags[positions]

    return features


def forecast_origins(period):
    return pd.date_range(*period, freq="D", tz=TZ, inclusive="left")


def forecast_inputs(series, origins):
    positions = series.index.get_indexer(origins)
    if (positions < HISTORY).any():
        raise ValueError("Для выпуска нужна предшествующая неделя на часовой сетке")
    offsets = np.arange(-HISTORY, 0)
    history = series.to_numpy()[positions[:, None] + offsets]
    if not np.isfinite(history).all():
        raise ValueError("В истории выпуска есть пропуски")
    target_times = horizon_timestamps(origins, HORIZON)
    return history, target_times


def phase(index):
    hour = index.hour.to_numpy()
    hour_of_week = index.day_of_week.to_numpy() * 24 + hour
    return 2 * np.pi * hour / 24, 2 * np.pi * hour_of_week / 168


def known_calendar(times, n_origins, horizon=HORIZON):
    daily, weekly = phase(times)
    columns = [
        np.sin(daily),
        np.cos(daily),
        np.sin(weekly),
        np.cos(weekly),
        times.day_of_week.to_numpy() >= 5,
        np.tile(np.linspace(0, 1, horizon), n_origins),
    ]
    return np.column_stack(columns).reshape(n_origins, horizon, -1)


def simple_forecasts(series, origins, history):
    available_mean = series.expanding().mean().shift().reindex(origins).to_numpy()
    return {
        MEAN: np.broadcast_to(available_mean[:, None], (len(history), HORIZON)),
        DAY: history[:, -HORIZON:],
        WEEK: history[:, :HORIZON],
    }


def horizon_timestamps(origins, horizon, offset=0):
    steps = np.tile(np.arange(offset, offset + horizon), len(origins))
    return origins.repeat(horizon) + pd.to_timedelta(steps, unit="h")


def make_eval(series, period):
    origins = forecast_origins(period)
    histories, _ = forecast_inputs(series, origins)
    targets = series.reindex(horizon_timestamps(origins, MAX_HORIZON)).to_numpy()
    targets = targets.reshape(len(origins), MAX_HORIZON)
    eligible = {h: np.isfinite(targets[:, :h]).all(axis=1) for h in SCALES}
    assert all(mask.any() for mask in eligible.values())
    baselines = simple_forecasts(series, origins, histories)
    return {
        "origins": origins,
        "histories": histories,
        "targets": targets,
        "eligible": eligible,
        "baseline": {
            name: np.tile(
                values, (1, (MAX_HORIZON + values.shape[1] - 1) // values.shape[1])
            )[:, :MAX_HORIZON]
            for name, values in baselines.items()
        },
    }
