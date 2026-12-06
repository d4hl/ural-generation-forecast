from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.optimize import minimize
from scipy.signal import lfilter

from .data import (
    MAX_HORIZON,
    START,
    TZ,
    VALIDATION_PERIOD,
    evaluation_window,
    horizon_timestamps,
    phase,
)
from .evaluation import evaluation_score

AR_LAGS = np.array([1, 2, 3, 24, 25, 48, 168, 169])
ANNUAL_ORDER = 2
MA_CONTEXT = 84 * 24
MA_FIT_BURN = 576


def annual_fourier(index, harmonics):
    days = (index - pd.Timestamp(START, tz=TZ)) / pd.Timedelta(days=1)
    angles = (
        2 * np.pi * days.to_numpy()[:, None] * np.arange(1, harmonics + 1) / 365.2425
    )
    return np.column_stack([np.sin(angles), np.cos(angles)])


def fit_annual_level(training, harmonics):
    daily = training.resample("D").mean()
    midpoints = daily.index + pd.Timedelta(hours=11, minutes=30)
    design = np.column_stack(
        [np.ones(len(daily)), annual_fourier(midpoints, harmonics)]
    )
    weights = np.linalg.lstsq(design, daily.to_numpy(), rcond=None)[0][1:]
    return weights


def lagged_fit(block, difference, penalty, lags=AR_LAGS):
    levels = block.to_numpy() / 1000
    values = levels[24:] - levels[:-24] if difference else levels
    targets = np.arange(lags.max(), len(values))
    design = values[targets[:, None] - lags]
    mean_x = design.mean(axis=0)
    mean_y = values[targets].mean()
    centered = design - mean_x
    beta = np.linalg.solve(
        centered.T @ centered + penalty * np.eye(len(lags)),
        centered.T @ (values[targets] - mean_y),
    )
    intercept = mean_y - mean_x @ beta
    residuals = values[targets] - intercept - design @ beta
    return (intercept, beta), residuals, True


LAG_COUNTS = (8, 12, 16, 20, 23, 28, 32, 40, 48)
LAG_PENALTIES = (0.1, 10.0, 100.0)
LAG_FOLDS = (
    ("2025-04-01", "2025-07-01"),
    ("2025-07-01", "2025-10-01"),
    ("2025-10-01", "2026-01-01"),
)
LAGS_V09 = np.union1d(AR_LAGS, [11, 12, 22, 23, 47, 49, 72, 96, 120, 167, 192, 336])
LAG_POOL = np.union1d(
    np.arange(1, 49),
    [
        49,
        71,
        72,
        73,
        95,
        96,
        97,
        119,
        120,
        121,
        143,
        144,
        145,
        166,
        167,
        168,
        169,
        170,
        191,
        192,
        193,
        239,
        240,
        241,
        335,
        336,
        337,
    ],
)
PREVIOUS_AR = ("Прежние 20", 20, 100.0)
OLD_AR = ("Прежние 8", 8, 0.1)
EXTENDED_AR = ("Прежние 20 + 3", 23, 100.0)
RANKED_AR = tuple(
    ("Ранжирование", count, penalty)
    for count in LAG_COUNTS
    for penalty in LAG_PENALTIES
)
MA_START = LAG_POOL.max()


def lag_training_data(training):
    annual = fit_annual_level(training, ANNUAL_ORDER)
    levels = training - annual_fourier(training.index, ANNUAL_ORDER) @ annual
    return levels, annual


def lag_moments(adjusted):
    scaled = adjusted.to_numpy() / 1000
    change = scaled[24:] - scaled[:-24]
    valid = np.arange(LAG_POOL.max(), len(change))
    features = change[valid[:, None] - LAG_POOL]
    features -= features.mean(axis=0)
    target = change[valid] - change[valid].mean()
    return features.T @ features, features.T @ target


def ranked_lags(gram, cross, penalty, count, initial=()):
    regularized = gram + penalty * np.eye(len(LAG_POOL))
    selected = list(np.searchsorted(LAG_POOL, initial))
    diagonal = np.diag(regularized)
    while len(selected) < count:
        if selected:
            sub = regularized[np.ix_(selected, selected)]
            interaction = regularized[selected]
            conditional_cross = cross - interaction.T @ solve(
                sub, cross[selected], assume_a="pos"
            )
            conditional_diagonal = diagonal - (
                interaction * solve(sub, interaction, assume_a="pos")
            ).sum(axis=0)
            conditional_diagonal[selected] = 1.0
        else:
            conditional_cross, conditional_diagonal = cross, diagonal
        gain = conditional_cross**2 / conditional_diagonal
        gain[selected] = -np.inf
        selected.append(int(gain.argmax()))
    return LAG_POOL[selected]


def lag_choices(adjusted):
    gram, cross = lag_moments(adjusted)
    ordered = {p: ranked_lags(gram, cross, p, max(LAG_COUNTS)) for p in LAG_PENALTIES}
    return {
        OLD_AR: AR_LAGS,
        PREVIOUS_AR: LAGS_V09,
        EXTENDED_AR: np.sort(ranked_lags(gram, cross, 100.0, 23, initial=LAGS_V09)),
        **{spec: np.sort(ordered[spec[2]][: spec[1]]) for spec in RANKED_AR},
    }


def fit_ranked_ar(adjusted, annual, lags, penalty):
    (intercept, coefficients), _, _ = lagged_fit(adjusted, True, penalty, lags)
    return lags, np.r_[intercept, coefficients], np.array([1.0]), annual


def fit_ar_recipe(prior, recipe):
    adjusted, annual = lag_training_data(prior)
    return fit_ranked_ar(adjusted, annual, lag_choices(adjusted)[recipe], recipe[2])


def ma_factor(parameters, lags):
    # Ограничиваем сумму модулей коэффициентов для обратимости MA
    smooth = np.sqrt(parameters**2 + 1e-12)
    scale = 1 + smooth.sum()
    coeff = 0.96 * parameters / scale
    derivative = 0.96 * (
        np.eye(len(lags)) / scale - np.outer(parameters, parameters / smooth) / scale**2
    )
    polynomial = np.zeros(max(lags) + 1)
    polynomial[0] = 1.0
    polynomial[list(lags)] = coeff
    jacobian = np.zeros((len(polynomial), len(lags)))
    jacobian[list(lags)] = derivative
    return polynomial, jacobian


def ma_polynomial(parameters, groups):
    polynomial = np.ones(1)
    jacobian = np.empty((1, 0))
    offset = 0
    for lags in groups:
        factor, derivative = ma_factor(parameters[offset : offset + len(lags)], lags)
        size = len(polynomial) + len(factor) - 1
        jacobian = np.column_stack(
            [
                *[np.convolve(column, factor) for column in jacobian.T],
                *[np.convolve(polynomial, column) for column in derivative.T],
            ]
        ).reshape(size, -1)
        polynomial = np.convolve(polynomial, factor)
        offset += len(lags)
    return polynomial, jacobian


def ma_regression_profile(design, ridge, polynomial, burn):
    filtered = lfilter([1.0], polynomial, design, axis=0)
    x, y = filtered[burn:, :-1], filtered[burn:, -1]
    beta = solve(x.T @ x + ridge, x.T @ y, assume_a="pos")
    innovations = filtered[:, -1] - filtered[:, :-1] @ beta
    return beta, innovations


def ma_objective(raw, groups, design, ridge, burn):
    polynomial, jacobian = ma_polynomial(raw, groups)
    beta, innovations = ma_regression_profile(design, ridge, polynomial, burn)
    residuals = innovations[burn:]
    loss = (residuals @ residuals + beta @ ridge @ beta) / len(residuals)
    inverse_innovations = lfilter([1.0], polynomial, innovations)
    grad = np.zeros(len(polynomial))
    for lag in np.flatnonzero(np.any(jacobian, axis=1)):
        start = max(lag, burn)
        grad[lag] = (
            -2
            * (
                innovations[start:]
                @ inverse_innovations[start - lag : len(innovations) - lag]
            )
            / len(residuals)
        )
    return loss, grad @ jacobian


def prepare_ma_training(training, lags, penalty):
    adjusted, annual = lag_training_data(training)
    level = adjusted.to_numpy() / 1000
    difference = level[24:] - level[:-24]
    rows = np.arange(MA_START, len(difference))
    design = np.column_stack(
        [np.ones(len(rows)), difference[rows[:, None] - lags], difference[rows]]
    )
    ridge = penalty * np.diag(np.r_[0.0, np.ones(len(lags))])
    return lags, annual, design, ridge


def fit_ma_variant(prepared, groups):
    lags, annual, design, ridge = prepared
    n_params = sum(map(len, groups))
    raw = np.zeros(n_params)
    converged = True
    if n_params:
        solution = minimize(
            ma_objective,
            raw,
            args=(groups, design, ridge, MA_FIT_BURN),
            jac=True,
            method="L-BFGS-B",
            options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 150},
        )
        raw, converged = solution.x, solution.success
    polynomial, _ = ma_polynomial(raw, groups)
    beta, innovations = ma_regression_profile(design, ridge, polynomial, MA_FIT_BURN)
    return (lags, beta, polynomial, annual), innovations[MA_FIT_BURN:] * 1000, converged


def issue_ma_variant(series, origins, fitted):
    lags, beta, polynomial, annual = fitted
    width = MA_CONTEXT
    past_times = horizon_timestamps(origins, width, offset=-width)
    future = horizon_timestamps(origins, MAX_HORIZON)
    harmonics = ANNUAL_ORDER
    past = (
        series.reindex(past_times).to_numpy()
        - annual_fourier(past_times, harmonics) @ annual
    ) / 1000
    assert np.isfinite(past).all()
    known = past.reshape(len(origins), width)
    levels = np.empty((len(origins), width + MAX_HORIZON))
    changes = np.empty((len(origins), width - 24 + MAX_HORIZON))
    levels[:, :width] = known
    changes[:, : width - 24] = known[:, 24:] - known[:, :-24]
    rows = np.arange(MA_START, width - 24)
    one_step_error = (
        changes[:, rows] - beta[0] - changes[:, rows[:, None] - lags] @ beta[1:]
    )
    past_innovations = lfilter([1.0], polynomial, one_step_error, axis=1)
    ma_lags = np.flatnonzero(polynomial[1:]) + 1
    for lead in range(MAX_HORIZON):
        i = width - 24 + lead
        changes[:, i] = beta[0] + changes[:, i - lags] @ beta[1:]
        observed_ma_lags = ma_lags[ma_lags > lead]
        if observed_ma_lags.size:
            changes[:, i] += (
                past_innovations[:, lead - observed_ma_lags]
                @ polynomial[observed_ma_lags]
            )
        levels[:, width + lead] = levels[:, i] + changes[:, i]
    return 1000 * levels[:, width:] + (
        annual_fourier(future, harmonics) @ annual
    ).reshape(len(origins), MAX_HORIZON)


DHR_TRANSFER = "DHR + ARIMA · 32 AR-лага, MA на 168 ч"
DHR_SIMPLE = "DHR + ARIMA(1,d,1)"
DHR_ORDERS = (0, 1, 2)
DHR_FOURIER = (3, 2, 2)
DHR_REF_RIDGE = 10.0
DHR_SEASONAL = 24


def dhr_design(index):
    daily, weekly = phase(index)
    terms = [np.ones(len(index))]
    for angle, order in zip((daily, weekly), DHR_FOURIER[:2]):
        for k in range(1, order + 1):
            terms.extend((np.sin(k * angle), np.cos(k * angle)))
    return np.column_stack([*terms, annual_fourier(index, DHR_FOURIER[2])])


def dhr_history(training):
    design = dhr_design(training.index)
    y_gw = training.to_numpy() / 1000
    coefficients = np.linalg.lstsq(design, y_gw, rcond=None)[0]
    return coefficients, y_gw - design @ coefficients


def ordinary_input(residuals, period):
    if period:
        return residuals[..., period:] - residuals[..., :-period]
    return residuals


def fit_dhr_transfer(harmonic_fit, structure, d, transferred_lags, period=0):
    coefficients, residual_levels = harmonic_fit
    if structure == DHR_TRANSFER:
        lags, groups = transferred_lags, ((168,),)
    else:
        lags, groups = np.array([1]), ((1,),)
    return fit_sparse_error_model(
        residual_levels, lags, groups, coefficients, d, period
    )


def dhr_first_row(d, period):
    # Начинаем расчёт после самого длинного допустимого AR-лага
    return MA_START + max(DHR_ORDERS) - d + max(DHR_SEASONAL - period, 0)


def fit_sparse_error_model(residual_levels, lags, groups, coefficients, d, period):
    z = np.diff(ordinary_input(residual_levels, period), n=d)
    rows = np.arange(dhr_first_row(d, period), len(z))
    design = np.column_stack([z[rows[:, None] - lags], z[rows]])
    ridge = DHR_REF_RIDGE * np.eye(len(lags))
    fitted, innovations, converged = fit_ma_variant(
        (lags, coefficients, design, ridge), groups
    )
    return fitted, innovations, converged


def issue_dhr_transfer(series, origins, fitted, d, period=0):
    coefficients = fitted[3]
    width = MA_CONTEXT
    past_times = horizon_timestamps(origins, width, offset=-width)
    future = horizon_timestamps(origins, MAX_HORIZON)
    residual_levels = (
        series.reindex(past_times).to_numpy() / 1000
        - dhr_design(past_times) @ coefficients
    )
    assert np.isfinite(residual_levels).all()
    known = residual_levels.reshape(len(origins), width)
    residual_future = forecast_sparse_error(known, fitted, d, period)
    seasonal = (dhr_design(future) @ coefficients).reshape(len(origins), MAX_HORIZON)
    return 1000 * (residual_future + seasonal)


def forecast_sparse_error(known, fitted, d, period):
    lags, beta, polynomial, _ = fitted
    seasonal_changes = ordinary_input(known, period)
    past_changes = np.diff(seasonal_changes, n=d, axis=1)
    n_past = past_changes.shape[1]
    changes = np.empty((len(known), n_past + MAX_HORIZON))
    changes[:, :n_past] = past_changes
    rows = np.arange(dhr_first_row(d, period), n_past)
    one_step_error = changes[:, rows] - changes[:, rows[:, None] - lags] @ beta
    past_innovations = lfilter([1.0], polynomial, one_step_error, axis=1)
    ma_lags = np.flatnonzero(polynomial[1:]) + 1
    for lead in range(MAX_HORIZON):
        t = n_past + lead
        changes[:, t] = changes[:, t - lags] @ beta
        available = ma_lags[ma_lags > lead]
        if available.size:
            changes[:, t] += (
                past_innovations[:, lead - available] @ polynomial[available]
            )
    residual_future = changes[:, n_past:]
    for order in reversed(range(d)):
        last = np.diff(seasonal_changes, n=order, axis=1)[:, -1:]
        residual_future = last + np.cumsum(residual_future, axis=1)
    if period:
        levels = np.empty((len(known), period + MAX_HORIZON))
        levels[:, :period] = known[:, -period:]
        for lead in range(MAX_HORIZON):
            levels[:, period + lead] = levels[:, lead] + residual_future[:, lead]
        residual_future = levels[:, period:]
    return residual_future


AR_MODEL, MA_MODEL, ARMA_MODEL, DHR_MODEL = "AR", "MA", "AR + MA", "DHR + ARIMA"
MA_SPECS = {
    "MA(1)": ((1,),),
    "MA(2)": ((1, 2),),
    "MA(12)": (tuple(range(1, 13)),),
    "MA 24 ч": ((24,),),
    "MA 168 ч": ((168,),),
    "MA 144, 168, 192, 288 ч": ((144, 168, 192, 288),),
    "MA(2) × SMA 24 ч × SMA 168 ч": ((1, 2), (24,), (168,)),
}


@dataclass(frozen=True)
class ARMAFit:
    parameters: dict
    validation_lags: np.ndarray
    recipe: tuple
    selection: pd.DataFrame


@dataclass(frozen=True)
class DHRFit:
    parameters: tuple
    order: int
    season: int
    validation_forecast: np.ndarray
    selection: pd.DataFrame


def select_ar_recipe(series):
    rows = []
    for period in LAG_FOLDS:
        window = evaluation_window(series, period)
        prior = series.loc[series.index < window["origins"][0]]
        adjusted, annual = lag_training_data(prior)
        for recipe, lags in lag_choices(adjusted).items():
            fitted = fit_ranked_ar(adjusted, annual, lags, recipe[2])
            points = issue_ma_variant(series, window["origins"], fitted)
            rows.append((*recipe, period[0], evaluation_score(window, points)))

    cv = pd.DataFrame(
        rows, columns=["Набор", "Лагов", "Ridge", "Окно", "Норм. MAE"]
    ).pivot(
        index=["Набор", "Лагов", "Ridge"],
        columns="Окно",
        values="Норм. MAE",
    )
    return cv.mean(axis=1).idxmin()


def fit_ar_ma(dataset):
    recipe = select_ar_recipe(dataset.series)
    _, count, penalty = recipe
    validation_fit = fit_ar_recipe(dataset.train, recipe)
    final_fits = {AR_MODEL: fit_ar_recipe(dataset.refit, recipe)}
    origins = dataset.validation["origins"]
    validation_ar = issue_ma_variant(dataset.series, origins, validation_fit)
    summaries = [
        (
            AR_MODEL,
            f"{count} лагов, ridge {penalty:g}",
            evaluation_score(dataset.validation, validation_ar),
        )
    ]

    no_lags = np.array([], dtype=int)
    for model, val_lags, final_lags in (
        (MA_MODEL, no_lags, no_lags),
        (ARMA_MODEL, validation_fit[0], final_fits[AR_MODEL][0]),
    ):
        prepared = prepare_ma_training(dataset.train, val_lags, penalty)
        results = {}
        for name, groups in MA_SPECS.items():
            fit, _, converged = fit_ma_variant(prepared, groups)
            if converged:
                points = issue_ma_variant(dataset.series, origins, fit)
                results[name] = evaluation_score(dataset.validation, points)
        choice = min(results, key=results.get)
        summaries.append((model, choice, results[choice]))

        refit = prepare_ma_training(dataset.refit, final_lags, penalty)
        final_fits[model], _, converged = fit_ma_variant(refit, MA_SPECS[choice])
        if not converged:
            raise RuntimeError(f"Оптимизация {model} не сошлась")

    selection = pd.DataFrame(
        summaries, columns=["Модель", "Настройки", "Норм. MAE"]
    ).set_index("Модель")
    return ARMAFit(final_fits, validation_fit[0], recipe, selection)


def predict_ar_ma(fitted, series, origins):
    return {
        model: issue_ma_variant(series, origins, parameters)
        for model, parameters in fitted.parameters.items()
    }


def select_dhr_season(series, recipe):
    scores = {}
    for period in (*LAG_FOLDS, VALIDATION_PERIOD):
        window = evaluation_window(series, period)
        prior = series.loc[series.index < window["origins"][0]]
        harmonic = dhr_history(prior)
        lags = fit_ar_recipe(prior, recipe)[0]
        scores[period[0]] = {}
        for season in (0, 24, 168):
            fitted, _, converged = fit_dhr_transfer(
                harmonic, DHR_TRANSFER, 0, lags, season
            )
            assert converged
            points = issue_dhr_transfer(series, window["origins"], fitted, 0, season)
            scores[period[0]][season] = evaluation_score(window, points)
    return int(pd.DataFrame(scores).mean(axis=1).idxmin())


def fit_dhr(dataset, ar_ma):
    season = select_dhr_season(dataset.series, ar_ma.recipe)
    harmonic = dhr_history(dataset.train)
    candidates = {}
    for structure, order in (
        (DHR_TRANSFER, 0),
        (DHR_TRANSFER, 1),
        (DHR_TRANSFER, 2),
        (DHR_SIMPLE, 0),
    ):
        fitted, _, converged = fit_dhr_transfer(
            harmonic, structure, order, ar_ma.validation_lags, season
        )
        if converged:
            points = issue_dhr_transfer(
                dataset.series, dataset.validation["origins"], fitted, order, season
            )
            candidates[structure, order] = (
                evaluation_score(dataset.validation, points),
                points,
            )
    structure, order = min(candidates, key=lambda spec: candidates[spec][0])
    score, validation = candidates[structure, order]

    fitted, _, converged = fit_dhr_transfer(
        dhr_history(dataset.refit),
        structure,
        order,
        ar_ma.parameters[AR_MODEL][0],
        season,
    )
    if not converged:
        raise RuntimeError("Оптимизация DHR + ARIMA не сошлась")
    selection = pd.DataFrame(
        {
            "Сезонная разность, ч": [season],
            "d": [order],
            "AR-лагов": [len(fitted[0])],
            "MA-лагов": [(np.flatnonzero(fitted[2][1:]) + 1).tolist()],
            "Норм. MAE": [score],
        },
        index=[DHR_MODEL],
    )
    return DHRFit(fitted, order, season, validation, selection)


def predict_dhr(fitted, series, origins):
    return issue_dhr_transfer(
        series, origins, fitted.parameters, fitted.order, fitted.season
    )


def seasonal_ranges(fitted, index):
    design = dhr_design(index)
    coefficients = fitted.parameters[3]
    columns = {"Сутки": slice(1, 7), "Неделя": slice(7, 11), "Год": slice(11, 15)}
    ranges = {
        name: np.ptp(design[:, part] @ coefficients[part]) * 1000
        for name, part in columns.items()
    }
    return pd.Series(ranges, name="Размах сезонной компоненты, МВт").to_frame()
