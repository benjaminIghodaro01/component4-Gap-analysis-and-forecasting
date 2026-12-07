import math

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from gap import NATIONAL


def mann_kendall(values):
    x = np.asarray(values, dtype=float)
    n = len(x)
    s = sum(np.sign(x[j] - x[i]) for i in range(n - 1) for j in range(i + 1, n))
    _, counts = np.unique(x, return_counts=True)
    var = (n * (n - 1) * (2 * n + 5) - sum(c * (c - 1) * (2 * c + 5) for c in counts)) / 18
    if var <= 0:
        return 0.0, 1.0, 0.0
    z = (s - np.sign(s)) / math.sqrt(var)
    p = math.erfc(abs(z) / math.sqrt(2))
    return float(s / (n * (n - 1) / 2)), float(p), float(z)


def monthly_shares(demand, min_month_postings=30):
    totals = demand.drop_duplicates(["rsa_region", "month"])[["rsa_region", "month", "region_month_postings"]]
    nat_tot = totals.groupby("month", as_index=False)["region_month_postings"].sum().assign(rsa_region=NATIONAL)
    totals = pd.concat([totals, nat_tot], ignore_index=True)
    counts = demand.groupby(["rsa_region", "month", "skill"], as_index=False)["postings"].sum()
    nat = counts.groupby(["month", "skill"], as_index=False)["postings"].sum().assign(rsa_region=NATIONAL)
    counts = pd.concat([counts, nat], ignore_index=True)
    totals = totals[totals["region_month_postings"] >= min_month_postings]
    grid = totals.merge(pd.DataFrame({"skill": counts["skill"].unique()}), how="cross")
    m = grid.merge(counts, on=["rsa_region", "month", "skill"], how="left").fillna({"postings": 0})
    m["share"] = m["postings"] / m["region_month_postings"]
    return m.sort_values(["rsa_region", "skill", "month"])


def detect_trends(monthly, window=3, min_points=6, alpha=0.05):
    rows = []
    for (region, skill), grp in monthly.groupby(["rsa_region", "skill"]):
        series = grp["share"].rolling(window, min_periods=1).mean().to_numpy()
        n = len(series)
        if n < min_points or grp["postings"].sum() == 0:
            rows.append({"rsa_region": region, "skill": skill, "n_months": n, "tau": None, "p_value": None,
                         "trend": "insufficient data"})
            continue
        tau, p, _ = mann_kendall(series)
        trend = "emerging" if p < alpha and tau > 0 else "declining" if p < alpha and tau < 0 else "stable"
        rows.append({"rsa_region": region, "skill": skill, "n_months": n, "tau": round(tau, 4),
                     "p_value": round(p, 4), "trend": trend, "first_share": round(series[0], 5),
                     "last_share": round(series[-1], 5)})
    return pd.DataFrame(rows)


def cluster_trajectories(monthly, k=4, window=3, seed=42):
    nat = monthly[monthly["rsa_region"] == NATIONAL]
    wide = nat.pivot_table(index="skill", columns="month", values="share", fill_value=0)
    wide = wide.T.rolling(window, min_periods=1).mean().T
    wide = wide[wide.sum(axis=1) > 0]
    if len(wide) < k * 2 or wide.shape[1] < 3:
        return pd.DataFrame(columns=["skill", "trajectory_cluster"])
    z = wide.sub(wide.mean(axis=1), axis=0).div(wide.std(axis=1).fillna(0).replace(0, 1), axis=0).fillna(0)
    labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(z.to_numpy())
    return pd.DataFrame({"skill": wide.index, "trajectory_cluster": labels})
