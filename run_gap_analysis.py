from pathlib import Path

import pandas as pd
import yaml

from forecast import forecast_skills
from gap import NATIONAL, gap_by_year, gap_index
from trends import cluster_trajectories, detect_trends, monthly_shares

ROOT = Path(__file__).resolve().parent


def load_config(path=ROOT / "config.yaml"):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def pick(primary, fallback, label):
    p = ROOT / primary
    if p.exists():
        return p
    print(f"{label} not found at {p}, using sample_data instead.")
    return ROOT / fallback


def run(cfg, out_dir=None):
    out = Path(out_dir) if out_dir else ROOT / cfg["output_dir"]
    out.mkdir(parents=True, exist_ok=True)
    demand = pd.read_csv(pick(cfg["demand_input"], cfg["demand_sample"], "Demand table"), dtype={"month": str})
    supply = pd.read_csv(pick(cfg["supply_input"], cfg["supply_sample"], "Supply table"))
    print(f"Demand rows {len(demand)}, supply rows {len(supply)}")

    gaps = gap_index(demand, supply, cfg["min_region_postings"], cfg["min_cell_postings"])
    groups = gap_index(demand, supply, cfg["min_region_postings"], cfg["min_cell_postings"], level="skill_group")
    gaps.to_csv(out / "gap_index.csv", index=False)
    groups.to_csv(out / "gap_index_by_group.csv", index=False)
    gap_by_year(demand, supply).to_csv(out / "gap_by_year.csv", index=False)

    monthly = monthly_shares(demand, cfg["min_month_postings"])
    trends = detect_trends(monthly, cfg["smoothing_window"], cfg["min_trend_points"], cfg["trend_alpha"])
    clusters = cluster_trajectories(monthly, cfg["clusters"], cfg["smoothing_window"])
    trends = trends.merge(clusters, on="skill", how="left")
    trends.to_csv(out / "trends.csv", index=False)
    monthly.to_csv(out / "monthly_demand.csv", index=False)

    f = cfg["forecast"]
    nat = monthly[monthly["rsa_region"] == NATIONAL]
    top = nat.groupby("skill")["postings"].sum().sort_values(ascending=False).head(f["top_skills"]).index
    metrics, forecasts = forecast_skills(nat, top, f["horizon"], f["test_points"], f["min_points"])
    metrics.to_csv(out / "forecast_metrics.csv", index=False)
    forecasts.to_csv(out / "forecasts.csv", index=False)

    national = gaps[gaps["rsa_region"] == NATIONAL]
    print("Largest national gaps (demand share minus supply share):")
    print(national.head(10)[["skill", "demand_share", "supply_share", "gap"]].to_string(index=False))
    print(trends[trends["rsa_region"] == NATIONAL]["trend"].value_counts().to_string())
    if not metrics.empty:
        print(metrics.groupby("model")[["MAE", "RMSE", "SMAPE"]].mean().round(2).to_string())
    print(f"Wrote {out / 'gap_index.csv'}")
    return gaps


if __name__ == "__main__":
    run(load_config())
