import numpy as np
import pandas as pd

from forecast import fit_predict, metrics
from gap import NATIONAL, gap_index
from run_gap_analysis import load_config, run
from trends import mann_kendall


def tables():
    demand = pd.DataFrame([
        {"rsa_region": "Tayside", "month": "2026-01", "skill": "SQL", "skill_group": "Digital", "postings": 30, "region_month_postings": 100},
        {"rsa_region": "Tayside", "month": "2026-01", "skill": "nursing", "skill_group": "Health", "postings": 10, "region_month_postings": 100},
    ])
    supply = pd.DataFrame([
        {"rsa_region": "Tayside", "year": 2026, "skill": "SQL", "skill_group": "Digital", "weighted_hours": 100, "share": 0.5},
        {"rsa_region": "Tayside", "year": 2026, "skill": "nursing", "skill_group": "Health", "weighted_hours": 100, "share": 0.5},
    ])
    return demand, supply


def test_gap_is_demand_minus_supply_share():
    g = gap_index(*tables(), min_region_postings=1, min_cell_postings=1)
    row = g[(g["rsa_region"] == "Tayside") & (g["skill"] == "SQL")].iloc[0]
    assert row["demand_share"] == 0.75 and row["supply_share"] == 0.5 and row["gap"] == 0.25
    assert abs(g[g["rsa_region"] == NATIONAL]["gap"].sum()) < 1e-9


def test_mann_kendall_detects_increase():
    tau, p, _ = mann_kendall(range(10))
    assert tau == 1.0 and p < 0.01
    assert mann_kendall([5, 5, 5, 5, 5, 5])[1] == 1.0


def test_naive_forecast_and_metrics():
    mean, lower, upper = fit_predict("naive", [1, 2, 3], 2)
    assert list(mean) == [3, 3]
    assert metrics([2, 4], [2, 2])["MAE"] == 1.0


def test_run_on_sample(tmp_path):
    cfg = load_config()
    cfg["demand_input"] = "missing.csv"
    cfg["supply_input"] = "missing.csv"
    gaps = run(cfg, tmp_path)
    assert NATIONAL in set(gaps["rsa_region"])
    for name in ("gap_index.csv", "gap_index_by_group.csv", "trends.csv", "forecasts.csv", "forecast_metrics.csv"):
        assert (tmp_path / name).exists()
