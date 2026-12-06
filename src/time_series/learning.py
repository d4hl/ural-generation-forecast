from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from torch import nn

from .data import (
    HISTORY,
    HORIZON,
    MAX_HORIZON,
    SCALES,
    START,
    TEST_START,
    TZ,
    VAL_START,
    forecast_inputs,
    horizon_timestamps,
    known_calendar,
    make_holiday_features,
)
from .evaluation import evaluation_score

FULL_BATCH = 256


class GenerationGRU(nn.Module):
    def __init__(self, known_size=8):
        super().__init__()
        self.encode = nn.GRU(1, 16, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(16 + known_size, 24), nn.ReLU(), nn.Linear(24, 1)
        )

    def forward(self, history, known):
        _, hidden = self.encode(history.unsqueeze(-1))
        state = hidden[-1].unsqueeze(1).expand(-1, known.shape[1], -1)
        return self.head(torch.cat([state, known], dim=-1)).squeeze(-1)


DIRECT_CHECKPOINTS = (4, 8, 12, 18, 24, 32, 40, 48)


def horizon_training_set(prior):
    origins = prior.index[HISTORY : len(prior) - MAX_HORIZON + 1 : 3]
    history, _ = forecast_inputs(prior, origins)
    times = horizon_timestamps(origins, MAX_HORIZON)
    assert times.max() <= prior.index[-1]
    truth = prior.reindex(times).to_numpy().reshape(len(origins), MAX_HORIZON)
    assert np.isfinite(truth).all()
    return history, times, truth


def direct_horizon_inputs(history, times, center, scale):
    normalized = ((history - center) / scale).astype(np.float32)
    leads = np.arange(MAX_HORIZON)
    yesterday = normalized[:, -HORIZON + leads % HORIZON]
    previous_week = normalized[:, leads % HISTORY]
    known = np.concatenate(
        [
            known_calendar(times, len(history), MAX_HORIZON).astype(np.float32),
            yesterday[:, :, None],
            previous_week[:, :, None],
        ],
        axis=-1,
    )
    return torch.from_numpy(normalized), torch.from_numpy(known)


def predict_direct_horizon(
    bundle, history, times, *, feature_builder=direct_horizon_inputs
):
    model, center, scale = bundle
    inputs = feature_builder(history, times, center, scale)
    model.eval()
    with torch.inference_mode():
        adjustment = model(*inputs).numpy()
    baseline = history[:, -HORIZON:][:, np.arange(MAX_HORIZON) % HORIZON]
    return baseline + scale * adjustment


def fit_direct_horizon(
    prior,
    total_epochs,
    validation=None,
    *,
    feature_builder=direct_horizon_inputs,
    seed=17,
    return_best=False,
):
    history, times, truth = horizon_training_set(prior)
    center, scale = float(prior.mean()), max(float(prior.std()), 1e-6)
    train_history, train_known = feature_builder(history, times, center, scale)
    baseline = history[:, -HORIZON:][:, np.arange(MAX_HORIZON) % HORIZON]
    target = torch.as_tensor((truth - baseline) / scale, dtype=torch.float32)
    torch.manual_seed(seed)
    batch_rng = torch.Generator().manual_seed(seed)
    model = GenerationGRU(known_size=train_known.shape[-1])
    bundle = model, center, scale
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.002)
    criterion = nn.SmoothL1Loss(beta=0.25, reduction="none")
    band_weights = torch.empty(MAX_HORIZON, dtype=torch.float32)
    for left, right in zip((0, *SCALES[:-1]), SCALES):
        band_weights[left:right] = 1 / (len(SCALES) * (right - left))
    if validation is not None:
        valid_times = horizon_timestamps(validation["origins"], MAX_HORIZON)
    scores = {}
    best_state = None
    for epoch in range(1, total_epochs + 1):
        model.train()
        for batch in torch.randperm(len(history), generator=batch_rng).split(
            FULL_BATCH
        ):
            optimizer.zero_grad()
            step_losses = criterion(
                model(train_history[batch], train_known[batch]), target[batch]
            )
            loss = (step_losses * band_weights).sum(dim=1).mean()
            loss.backward()
            optimizer.step()
        if validation is not None and epoch in DIRECT_CHECKPOINTS:
            forecast = predict_direct_horizon(
                bundle,
                validation["histories"],
                valid_times,
                feature_builder=feature_builder,
            )
            scores[epoch] = evaluation_score(validation, forecast)
            if return_best and scores[epoch] == min(scores.values()):
                best_state = {
                    key: value.detach().clone()
                    for key, value in model.state_dict().items()
                }
    if best_state is not None:
        model.load_state_dict(best_state)
    return bundle, scores


@dataclass(frozen=True)
class GRUCalendarSpec:
    mean24: bool = True
    weekday_phase: bool = True
    annual_phase: bool = True
    weekend: bool = False
    holiday: bool = False


GRU_CAL_WEEKDAY = "Час и день недели"
GRU_CAL_HOLIDAY = "Час, день недели, год и праздник"
GRU_CALENDAR_SPECS = {
    GRU_CAL_WEEKDAY: GRUCalendarSpec(annual_phase=False, weekend=True),
    GRU_CAL_HOLIDAY: GRUCalendarSpec(holiday=True),
}


def gru_calendar_inputs(history, times, center, scale, *, spec, holiday_features):
    encoded, original = direct_horizon_inputs(history, times, center, scale)
    features = original.new_zeros((*original.shape[:2], 12))
    features[:, :, : original.shape[-1]] = original

    if spec.weekday_phase:
        day_angle = 2 * np.pi * times.day_of_week.to_numpy() / 7
        day_pair = np.column_stack((np.sin(day_angle), np.cos(day_angle)))
        features[:, :, 2:4] = torch.as_tensor(
            day_pair.reshape(len(history), MAX_HORIZON, 2)
        )
    if not spec.weekend:
        features[:, :, 4] = 0
    if spec.mean24:
        features[:, :, 8] = encoded[:, -24:].mean(dim=1, keepdim=True)
    if spec.annual_phase:
        days = (times - pd.Timestamp(START, tz=TZ)).total_seconds().to_numpy() / 86400
        year_angle = 2 * np.pi * days / 365.2425
        year_pair = np.column_stack((np.sin(year_angle), np.cos(year_angle)))
        features[:, :, 9:11] = torch.as_tensor(
            year_pair.reshape(len(history), MAX_HORIZON, 2)
        )
    if spec.holiday:
        flag = holiday_features(times)[:, 0]
        features[:, :, 11] = torch.as_tensor(flag.reshape(len(history), MAX_HORIZON))
    return encoded, features


GRU_BIAS_BANDS = ((0, 24), (24, 168), (168, MAX_HORIZON))
GRU_BIAS_WINDOWS = (1, 2, 7)
GRU_BIAS_WEIGHTS = (0.25, 0.5, 0.75, 1.0)


def issue_error_levels(view, forecast):
    origins = view["origins"]
    assert (origins[1:] - origins[:-1] == pd.Timedelta(days=1)).all()
    errors = forecast - view["targets"]
    levels = np.empty((len(origins), len(GRU_BIAS_BANDS)))
    for column, (left, right) in enumerate(GRU_BIAS_BANDS):
        totals = np.zeros(len(origins))
        counts = np.zeros(len(origins), dtype=int)
        for start in range(left, right, 24):
            days_after_issue = start // 24
            if days_after_issue >= len(origins):
                break
            block = errors[
                : len(origins) - days_after_issue, start : min(start + 24, right)
            ]
            totals[days_after_issue:] += np.nansum(block, axis=1)
            counts[days_after_issue:] += np.isfinite(block).sum(axis=1)
        levels[:, column] = np.divide(
            totals, counts, out=np.full(len(origins), np.nan), where=counts > 0
        )
    # Ошибки становятся известны на следующий день
    return pd.DataFrame(levels, index=origins).shift(1)


def issue_bias_signals(view, forecast):
    levels = issue_error_levels(view, forecast)
    signals = {
        ("ближние", days): levels[0]
        .rolling(days, min_periods=1)
        .mean()
        .fillna(0)
        .to_numpy()[:, None]
        for days in GRU_BIAS_WINDOWS
    }
    for days in GRU_BIAS_WINDOWS:
        matched = levels.rolling(days, min_periods=1).mean()
        matched = matched.apply(
            lambda band, short=matched[0]: band.fillna(short)
        ).fillna(0)
        signals[("свой диапазон", days)] = matched.to_numpy()
    return signals


def apply_gru_level_correction(forecast, bias, weight):
    corrected = forecast.copy()
    for col, (left, right) in enumerate(GRU_BIAS_BANDS):
        signal_col = col if bias.shape[1] > 1 else 0
        corrected[:, left:right] -= weight * bias[:, signal_col : signal_col + 1]
    return corrected


def fit_gru_level_correction(view, forecast):
    signals = issue_bias_signals(view, forecast)
    scores = {("без поправки", 0, 0.0): evaluation_score(view, forecast)}
    for (mode, days), bias in signals.items():
        for weight in GRU_BIAS_WEIGHTS:
            corrected = apply_gru_level_correction(forecast, bias, weight)
            scores[mode, days, weight] = evaluation_score(view, corrected)
    return min(scores, key=scores.get), scores


def calibrate_gru_levels(view, forecast, config):
    mode, days, weight = config
    if weight == 0:
        return forecast.copy()
    return apply_gru_level_correction(
        forecast, issue_bias_signals(view, forecast)[mode, days], weight
    )


def zero_mean_daily_shape(forecast):
    result = forecast.copy()
    for left in range(0, MAX_HORIZON, 24):
        block = result[:, left : left + 24]
        block -= block.mean(axis=1, keepdims=True)
    return result


def gru_on_dhr_level(gru, dhr, weight):
    return dhr + weight * zero_mean_daily_shape(gru - dhr)


def rollout(history, origins, predict_block, max_horizon=MAX_HORIZON):
    state = history.copy()
    blocks = []
    for offset in range(0, max_horizon, HORIZON):
        times = horizon_timestamps(origins, HORIZON, offset=offset)
        prediction = predict_block(state, times)
        blocks.append(prediction)
        state = np.concatenate([state[:, HORIZON:], prediction], axis=1)
    return np.concatenate(blocks, axis=1)[:, :max_horizon]


def forecast_targets(series, target_times):
    targets = series.reindex(target_times).to_numpy().reshape(-1, HORIZON)
    if not np.isfinite(targets).all():
        raise ValueError("В целях выпуска есть пропуски")
    return targets


def training_set(series, cutoff):
    past = series[series.index < cutoff]
    complete_at_end = (
        past.notna().rolling(HISTORY + HORIZON).sum().eq(HISTORY + HORIZON)
    )
    origins = past.index[complete_at_end] - pd.Timedelta(hours=HORIZON - 1)
    origins = origins[origins.hour % 3 == 0]
    if not len(origins):
        raise ValueError("Нет полных обучающих окон")
    history, times = forecast_inputs(past, origins)
    return past, history, times, forecast_targets(past, times)


def tree_features(history, times, extra_calendar=None):
    calendar = known_calendar(times, len(history))
    past_profiles = np.stack(
        [
            history[:, -HORIZON:],
            history[:, -2 * HORIZON : -HORIZON],
            history[:, :HORIZON],
            history.reshape(-1, 7, HORIZON).mean(axis=1),
        ],
        axis=-1,
    )
    recent = np.column_stack(
        [
            history[:, -1],
            history[:, -6:].mean(axis=1),
            history[:, -24:].mean(axis=1),
            history[:, -24:].std(axis=1),
            history.mean(axis=1),
        ]
    )
    recent = np.broadcast_to(
        recent[:, None, :], (len(history), HORIZON, recent.shape[1])
    )
    features = np.concatenate([calendar, past_profiles, recent], axis=-1)
    flat = features.reshape(-1, features.shape[-1])
    if extra_calendar is not None:
        flat = np.column_stack([flat, extra_calendar(times)])
    return flat


def fit_ml(history, times, truth, depth, rounds, *, extra_calendar=None):
    residual = truth - history[:, -HORIZON:]
    features = xgb.DMatrix(
        tree_features(history, times, extra_calendar),
        label=residual.ravel(),
        nthread=1,
    )
    parameters = {
        "objective": "reg:squarederror",
        "max_depth": depth,
        "eta": 0.06,
        "min_child_weight": 12,
        "lambda": 4.0,
        "tree_method": "hist",
        "nthread": 1,
        "seed": 17,
    }
    return xgb.train(parameters, features, num_boost_round=rounds)


def predict_ml(model, history, times, *, extra_calendar=None):
    features = xgb.DMatrix(tree_features(history, times, extra_calendar), nthread=1)
    return history[:, -HORIZON:] + model.predict(features).reshape(-1, HORIZON)


def rollout_xgb(view, model, calendar=None):
    return rollout(
        view["histories"],
        view["origins"],
        lambda history, times: predict_ml(
            model, history, times, extra_calendar=calendar
        ),
    )


GRU_MODEL = "GRU с поправкой"
GRU_RAW_MODEL = "GRU до поправки"
XGB_MODEL = "XGBoost"
HYBRID_MODEL = "DHR + GRU"


@dataclass(frozen=True)
class GRUFit:
    models: dict
    validation: dict
    selected: str
    correction: tuple
    selection: pd.DataFrame


@dataclass(frozen=True)
class XGBFit:
    model: xgb.Booster
    calendar: Callable[[pd.DatetimeIndex], np.ndarray] | None
    selection: pd.DataFrame


def fit_gru(dataset):
    torch.set_num_threads(1)
    calendar = make_holiday_features(dataset.series.index)
    validation = dataset.validation
    times = horizon_timestamps(validation["origins"], MAX_HORIZON)
    candidates = ((GRU_CAL_WEEKDAY, 17), (GRU_CAL_HOLIDAY, 17), (GRU_CAL_HOLIDAY, 41))
    models, validation_forecasts, configurations = {}, {}, {}
    rows = []
    for name, seed in candidates:
        label = name if seed == 17 else f"{name}, seed {seed}"
        builder = partial(
            gru_calendar_inputs,
            spec=GRU_CALENDAR_SPECS[name],
            holiday_features=calendar,
        )
        val_model, scores = fit_direct_horizon(
            dataset.train,
            max(DIRECT_CHECKPOINTS),
            validation=validation,
            feature_builder=builder,
            seed=seed,
            return_best=True,
        )
        epoch = min(scores, key=scores.get)
        raw = predict_direct_horizon(
            val_model, validation["histories"], times, feature_builder=builder
        )
        np.testing.assert_allclose(
            evaluation_score(validation, raw), scores[epoch], atol=1e-6
        )

        configuration, correction_scores = fit_gru_level_correction(validation, raw)
        score = correction_scores[configuration]
        mode, days, weight = configuration
        rows.append((label, epoch, scores[epoch], days, weight, mode, score))
        configurations[label] = configuration
        validation_forecasts[label] = raw

        final, _ = fit_direct_horizon(
            dataset.refit, epoch, feature_builder=builder, seed=seed
        )
        models[label] = (final, builder)

    selection = pd.DataFrame(
        rows,
        columns=[
            "Вариант",
            "Эпохи",
            "До поправки",
            "Дней",
            "Вес",
            "Ошибки",
            "После поправки",
        ],
    ).set_index("Вариант")
    best = selection["После поправки"].idxmin()
    selection["Выбран"] = selection.index == best
    return GRUFit(models, validation_forecasts, best, configurations[best], selection)


def predict_gru(fitted, window):
    times = horizon_timestamps(window["origins"], MAX_HORIZON)
    candidates = {
        name: predict_direct_horizon(
            model, window["histories"], times, feature_builder=builder
        )
        for name, (model, builder) in fitted.models.items()
    }
    raw = candidates[fitted.selected]
    corrected = calibrate_gru_levels(window, raw, fitted.correction)
    return raw, corrected, candidates


def fit_xgboost(dataset):
    holiday_features = make_holiday_features(dataset.series.index)
    training = training_set(dataset.train, VAL_START)
    refit = training_set(dataset.refit, TEST_START)

    candidates = (
        (2, 60, False),
        (2, 150, False),
        (3, 60, False),
        (3, 150, False),
        (3, 150, True),
    )
    scores = {}
    for depth, rounds, holidays in candidates:
        calendar = holiday_features if holidays else None
        fitted = fit_ml(*training[1:], depth, rounds, extra_calendar=calendar)
        prediction = rollout_xgb(dataset.validation, fitted, calendar)
        scores[depth, rounds, holidays] = evaluation_score(
            dataset.validation, prediction
        )

    depth, rounds, holidays = min(scores, key=scores.get)
    calendar = holiday_features if holidays else None
    fitted = fit_ml(*refit[1:], depth, rounds, extra_calendar=calendar)
    selection = (
        pd.Series(scores, name="Норм. MAE")
        .rename_axis(
            ["Глубина", "Деревьев", "Праздники"],
        )
        .sort_values()
        .to_frame()
    )
    return XGBFit(fitted, calendar, selection)


def predict_xgboost(fitted, window):
    return rollout_xgb(window, fitted.model, fitted.calendar)


def fit_hybrid(window, gru_forecasts, dhr_forecast):
    scores = {(None, 0.0): evaluation_score(window, dhr_forecast)}
    for name in (GRU_CAL_WEEKDAY, GRU_CAL_HOLIDAY):
        for weight in GRU_BIAS_WEIGHTS:
            forecast = gru_on_dhr_level(gru_forecasts[name], dhr_forecast, weight)
            scores[name, weight] = evaluation_score(window, forecast)
    return min(scores, key=scores.get)


def predict_hybrid(configuration, gru_forecasts, dhr_forecast):
    name, weight = configuration
    source = dhr_forecast if name is None else gru_forecasts[name]
    return gru_on_dhr_level(source, dhr_forecast, weight)
