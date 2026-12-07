import warnings

import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing

warnings.simplefilter("ignore", ConvergenceWarning)
warnings.simplefilter("ignore", UserWarning)
warnings.simplefilter("ignore", RuntimeWarning)


def fit_predict(model, train, steps):
    train = np.asarray(train, dtype=float)
    if model == "naive":
        mean = np.repeat(train[-1], steps)
        resid = np.diff(train)
    elif model == "holt":
        fit = ExponentialSmoothing(train, trend="add", damped_trend=True, initialization_method="estimated").fit()
        mean = fit.forecast(steps)
        resid = fit.resid
    else:
        fit = ARIMA(train, order=(1, 1, 0)).fit()
        res = fit.get_forecast(steps)
        ci = res.conf_int(alpha=0.05)
        return np.clip(res.predicted_mean, 0, None), np.clip(ci[:, 0], 0, None), np.clip(ci[:, 1], 0, None)
    sd = np.std(resid) if len(resid) > 1 else 0.0
    spread = 1.96 * sd * np.sqrt(np.arange(1, steps + 1))
    return np.clip(mean, 0, None), np.clip(mean - spread, 0, None), mean + spread


def metrics(actual, pred):
    actual, pred = np.asarray(actual, float), np.asarray(pred, float)
    err = actual - pred
    nonzero = actual != 0
    denom = np.abs(actual) + np.abs(pred)
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "MAPE": float(np.mean(np.abs(err[nonzero] / actual[nonzero])) * 100) if nonzero.any() else None,
        "SMAPE": float(np.mean(np.where(denom == 0, 0, 2 * np.abs(err) / np.where(denom == 0, 1, denom))) * 100),
    }


def rolling_origin(series, model, test_points):
    preds, actual = [], []
    for t in range(len(series) - test_points, len(series)):
        preds.append(fit_predict(model, series[:t], 1)[0][0])
        actual.append(series[t])
    return metrics(actual, preds)


def forecast_skills(monthly, skills, horizon=12, test_points=3, min_points=8, models=("naive", "holt", "arima")):
    metric_rows, forecast_rows = [], []
    for skill in skills:
        grp = monthly[monthly["skill"] == skill].sort_values("month")
        series = grp["postings"].to_numpy(dtype=float)
        if len(series) < min_points:
            continue
        scores = {}
        for model in models:
            try:
                scores[model] = rolling_origin(series, model, test_points)
            except Exception as e:
                print(f"  {model} failed for {skill}: {e}")
                continue
            metric_rows.append({"skill": skill, "model": model, "n_months": len(series), **scores[model]})
        if not scores:
            continue
        best = min(scores, key=lambda m: scores[m]["MAE"])
        mean, lower, upper = fit_predict(best, series, horizon)
        last = pd.Period(grp["month"].iloc[-1], "M")
        for h in range(horizon):
            forecast_rows.append({"skill": skill, "month": str(last + h + 1), "model": best,
                                  "forecast": round(float(mean[h]), 2), "lower": round(float(lower[h]), 2),
                                  "upper": round(float(upper[h]), 2)})
        for _, r in grp.iterrows():
            forecast_rows.append({"skill": skill, "month": r["month"], "model": "observed",
                                  "forecast": float(r["postings"]), "lower": None, "upper": None})
    m = pd.DataFrame(metric_rows)
    if not m.empty:
        m["best"] = m["MAE"] == m.groupby("skill")["MAE"].transform("min")
        m = m.round(3)
    return m, pd.DataFrame(forecast_rows)
