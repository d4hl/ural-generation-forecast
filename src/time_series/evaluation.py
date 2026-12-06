from itertools import cycle

import numpy as np
import pandas as pd
from matplotlib import colormaps
from matplotlib.dates import DateFormatter, DayLocator
from statsmodels.graphics.gofplots import qqplot
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox

from .data import DAY, HORIZON, MAX_HORIZON, MEAN, SCALES, WEEK, russian_calendar

BOOTSTRAP_BLOCKS = {12: 14, 24: 14, 168: 14, 496: 21}


def evaluation_score(window, forecast):
    ratios = []
    for horizon in SCALES:
        error = np.abs(error_matrix(window, forecast, horizon)).mean()
        baseline = np.abs(
            error_matrix(window, window["baseline"][WEEK], horizon)
        ).mean()
        ratios.append(error / max(baseline, 1e-8))
    return float(np.mean(ratios))


def error_matrix(window, forecast, horizon):
    eligible = window["eligible"][horizon]
    return forecast[eligible, :horizon] - window["targets"][eligible, :horizon]


def metric_table(window, forecasts):
    rows = []
    for model, forecast in forecasts.items():
        assert forecast.shape == window["targets"].shape and np.isfinite(forecast).all()
        for horizon in SCALES:
            error = error_matrix(window, forecast, horizon)
            rows.append(
                (model, horizon, np.abs(error).mean(), np.sqrt(np.square(error).mean()))
            )
    return pd.DataFrame(rows, columns=["Модель", "Часы", "MAE", "RMSE"])


def horizon_matrix(metrics):
    matrix = metrics.copy()
    matrix["MAE / RMSE"] = matrix.apply(
        lambda row: f"{row.MAE:.0f} / {row.RMSE:.0f}", axis=1
    )
    return matrix.pivot(index="Модель", columns="Часы", values="MAE / RMSE").reindex(
        metrics["Модель"].unique(),
    )


def plot_model_comparison(metrics, figure):
    metrics = metrics.loc[metrics["Модель"] != MEAN]
    models = metrics.loc[metrics["Часы"] == HORIZON].sort_values("MAE")["Модель"]
    baseline_styles = {DAY: ":", WEEK: "-."}
    palette = cycle(colormaps["tab10"].colors)
    colors = {
        model: "0.5" if model in baseline_styles else next(palette) for model in models
    }
    steps = np.arange(len(SCALES))
    axes = figure.subplots(1, 2, sharex=True)

    for metric, axis in zip(("MAE", "RMSE"), axes):
        scores = metrics.pivot(index="Часы", columns="Модель", values=metric).loc[
            list(SCALES)
        ]
        for model in models:
            baseline = model in baseline_styles
            axis.plot(
                steps,
                scores[model],
                label=model,
                color=colors[model],
                linestyle=baseline_styles.get(model, "-"),
                marker=None if baseline else "o",
                markersize=3.5,
                linewidth=1.6,
            )
        axis.set(title=metric, xlabel="Горизонт, ч", ylabel="Ошибка, МВт")
        axis.set_xticks(steps, SCALES)
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)

    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=4, frameon=False)


def residuals_at_lead(window, forecasts, lead=24):
    keep = window["eligible"][lead]
    errors = {
        name: error_matrix(window, points, lead)[:, -1]
        for name, points in forecasts.items()
    }
    return pd.DataFrame(errors, index=window["origins"][keep])


def residual_diagnostics(errors):
    rows = []
    for model, values in errors.items():
        pvalues = acorr_ljungbox(values, lags=[7, 14])["lb_pvalue"]
        rows.append((model, values.mean(), values.autocorr(lag=7), *pvalues))
    return pd.DataFrame(
        rows,
        columns=[
            "Модель",
            "Смещение, МВт",
            "ACF 7 дней",
            "p LB 7 дней",
            "p LB 14 дней",
        ],
    ).set_index("Модель")


def plot_residuals(errors, figure):
    axes = figure.subplots(len(errors.columns), 2, squeeze=False)
    for model, (acf_axis, qq_axis) in zip(errors, axes):
        values = errors[model]
        plot_acf(
            values,
            lags=28,
            zero=False,
            markersize=3,
            ax=acf_axis,
            title=f"{model} · ACF",
        )
        acf_axis.set(xlabel="Лаг, дней", ylim=(-0.45, 0.45))
        qqplot(values, line="s", ax=qq_axis, marker=".", alpha=0.65)
        qq_axis.set(
            title=f"{model} · Q–Q", xlabel="Нормальные квантили", ylabel="Ошибка, МВт"
        )


def peak_and_calendar_errors(dataset, forecasts):
    window = dataset.test
    eligible = window["eligible"][HORIZON]
    origins = window["origins"][eligible]
    truth = window["targets"][eligible, :HORIZON]
    calendar = russian_calendar(dataset.series.index)
    workdays = np.array([calendar.is_working_day(day) for day in origins.date])
    masks = {
        "Рабочие дни": np.broadcast_to(workdays[:, None], truth.shape),
        "Выходные и праздники": np.broadcast_to(~workdays[:, None], truth.shape),
        "Выше p95 обучения": truth > dataset.train.quantile(0.95),
    }
    slices = pd.DataFrame(
        {"Часов": {label: mask.sum() for label, mask in masks.items()}}
    )
    peaks = []
    for name, forecast in forecasts.items():
        points = forecast[eligible, :HORIZON]
        error = np.abs(points - truth)
        slices[name] = {
            label: error[mask].mean() if mask.any() else np.nan
            for label, mask in masks.items()
        }
        peak_error = np.abs(points.max(axis=1) - truth.max(axis=1))
        hour_error = np.abs(points.argmax(axis=1) - truth.argmax(axis=1))
        peaks.append(
            (
                name,
                peak_error.mean(),
                np.minimum(hour_error, HORIZON - hour_error).mean(),
            )
        )
    peak_table = pd.DataFrame(
        peaks,
        columns=[
            "Модель",
            "MAE уровня пика, МВт",
            "MAE часа пика, ч",
        ],
    ).set_index("Модель")
    return slices, peak_table


def paired_bootstrap(window, forecasts, pairs, horizons=SCALES, replications=12_000):
    rng = np.random.default_rng(2026)
    rows = []
    for horizon in SCALES:
        block_sizes = (7, 14, 21) if horizon < MAX_HORIZON else (21, 28, 42)
        errors = {
            name: error_matrix(window, points, horizon)
            for name, points in forecasts.items()
        }
        size = len(next(iter(errors.values())))
        for block in block_sizes:
            starts = rng.integers(
                0, size, size=(replications, (size + block - 1) // block)
            )
            samples = ((starts[:, :, None] + np.arange(block)) % size).reshape(
                replications, -1
            )[:, :size]
            if horizon not in horizons or block != BOOTSTRAP_BLOCKS[horizon]:
                continue
            for candidate, reference in pairs:
                delta = np.abs(errors[candidate]).mean(axis=1) - np.abs(
                    errors[reference]
                ).mean(axis=1)
                interval = np.quantile(delta[samples].mean(axis=1), [0.00625, 0.99375])
                rows.append(
                    (candidate, reference, horizon, block, delta.mean(), *interval)
                )
    return pd.DataFrame(
        rows,
        columns=[
            "Модель",
            "Контроль",
            "Часы",
            "Блок, дней",
            "Разница MAE, МВт",
            "98,75% снизу",
            "98,75% сверху",
        ],
    )


def plot_bootstrap_intervals(intervals, figure):
    comparisons = intervals.groupby(["Модель", "Контроль"], sort=False)
    axes = figure.subplots(1, len(comparisons), squeeze=False)[0]

    for ((model, reference), rows), axis in zip(comparisons, axes):
        rows = rows.set_index("Часы").sort_index()
        steps = np.arange(len(rows))
        delta = rows["Разница MAE, МВт"]
        span = np.vstack([delta - rows["98,75% снизу"], rows["98,75% сверху"] - delta])

        axis.axhline(0, color="0.45", linestyle="--", linewidth=1)
        axis.errorbar(steps, delta, yerr=span, fmt="o", capsize=4, color="#0072B2")
        axis.set_xticks(steps, rows.index)
        axis.set(
            title=f"{model}\nконтроль — {reference}",
            xlabel="Горизонт, ч",
            ylabel="Разница MAE, МВт",
        )
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)

    figure.suptitle("98,75%-е доверительные интервалы разницы MAE")


def disjoint_long_errors(window, forecasts):
    days_per_forecast = (MAX_HORIZON + HORIZON - 1) // HORIZON
    errors = {
        name: np.abs(
            error_matrix(window, points, MAX_HORIZON)[::days_per_forecast]
        ).mean(axis=1)
        for name, points in forecasts.items()
    }
    table = pd.DataFrame(errors)
    return table.mean().rename("MAE, МВт").to_frame(), len(table)


def forecast_interval_radius(validation, forecast, horizon, coverage=0.95):
    errors = np.abs(error_matrix(validation, forecast, horizon))
    return np.quantile(errors, coverage, axis=0, method="higher")


def forecast_interval_summary(
    validation, validation_forecast, test, test_forecast, coverage=0.95
):
    """Calibrate symmetric hourly intervals on the validation errors."""
    rows = []
    for horizon in SCALES:
        radius = forecast_interval_radius(
            validation, validation_forecast, horizon, coverage
        )

        test_errors = np.abs(error_matrix(test, test_forecast, horizon))
        observed_coverage = (test_errors <= radius).mean()
        rows.append(
            (horizon, 100 * coverage, 100 * observed_coverage, 2 * radius.mean())
        )

    return pd.DataFrame(
        rows,
        columns=["Часы", "Целевое покрытие, %", "Покрытие на тесте, %", "Ширина, МВт"],
    ).set_index("Часы")


def plot_forecast_intervals(window, forecast, origin, radius, summary, figure):
    horizon = len(radius)
    index = window["origins"].get_loc(origin)
    times = pd.date_range(origin, periods=horizon, freq="h")
    points = forecast[index, :horizon]
    actual = window["targets"][index, :horizon]
    layout = figure.add_gridspec(2, 2, height_ratios=(2, 1))

    timeline = figure.add_subplot(layout[0, :])
    target_coverage = summary["Целевое покрытие, %"].iat[0]
    timeline.fill_between(
        times,
        points - radius,
        points + radius,
        color="#0072B2",
        alpha=0.18,
        label=f"Интервал {target_coverage:g}%",
    )
    timeline.plot(times, points, color="#0072B2", linestyle="--", label="Прогноз")
    timeline.plot(times, actual, color="0.2", linewidth=1.2, label="Факт")
    timeline.set(
        title=f"DHR + ARIMA · выпуск {origin:%d.%m.%Y %H:%M} МСК · {horizon} ч",
        ylabel="МВт",
    )
    timeline.xaxis.set_major_locator(DayLocator(tz=times.tz))
    timeline.xaxis.set_major_formatter(DateFormatter("%d.%m", tz=times.tz))
    timeline.margins(y=0.16)
    timeline.legend(frameon=False, ncols=3, loc="upper right")

    coverage_axis = figure.add_subplot(layout[1, 0])
    width_axis = figure.add_subplot(layout[1, 1])
    horizons = summary.index.astype(str)
    coverage_axis.plot(horizons, summary["Покрытие на тесте, %"], "o-", color="#0072B2")
    coverage_axis.axhline(
        target_coverage,
        color="0.45",
        linestyle="--",
        linewidth=1,
        label=f"Цель {target_coverage:g}%",
    )
    coverage_axis.set(title="Покрытие на тесте", xlabel="Горизонт, ч", ylabel="%")
    coverage_axis.legend(frameon=False, loc="lower right")
    width_axis.plot(horizons, summary["Ширина, МВт"], "o-", color="#D55E00")
    width_axis.set(title="Средняя ширина", xlabel="Горизонт, ч", ylabel="МВт")

    for axis in (coverage_axis, width_axis):
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
