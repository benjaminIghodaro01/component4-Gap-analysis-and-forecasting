import numpy as np
import pandas as pd

from gap import NATIONAL
from report_style import PALETTE, Reporter, hbar
from run_gap_analysis import ROOT, load_config

CAVEAT = "Months come from posting dates; trends firm up as weekly snapshots accumulate."


def read(path, **kw):
    try:
        return pd.read_csv(path, **kw)
    except (pd.errors.EmptyDataError, FileNotFoundError):
        return pd.DataFrame()


def curriculum_is_sample():
    c3 = ROOT.parent / "Curriculum-Skills"
    return not ((c3 / "input" / "descriptors" / "manifest.csv").exists() or (c3 / "input" / "learning_outcomes.csv").exists()
                or any((c3 / "input" / "collected").glob("*.csv")))


def main():
    cfg = load_config()
    out = ROOT / cfg["output_dir"]
    if not (out / "gap_index.csv").exists():
        raise SystemExit("Run python run_gap_analysis.py first.")
    sample = not (ROOT / cfg["demand_input"]).exists()
    supply_sample = sample or curriculum_is_sample()
    gaps = pd.read_csv(out / "gap_index.csv")
    groups = pd.read_csv(out / "gap_index_by_group.csv")
    trends = read(out / "trends.csv")
    monthly = pd.read_csv(out / "monthly_demand.csv", dtype={"month": str})
    fc = read(out / "forecasts.csv", dtype={"month": str})
    metrics = read(out / "forecast_metrics.csv")
    r = Reporter(ROOT, "Gap-Analysis")
    note = "Supply uses sample curriculum data." if supply_sample and not sample else None

    nat = gaps[gaps["rsa_region"] == NATIONAL].sort_values("gap", ascending=False)
    both = pd.concat([nat.head(12), nat.tail(12)])
    fig, ax = r.figure(8, 7.5)
    colours = [PALETTE["coral"] if v > 0 else PALETTE["sand"] for v in both["gap"]]
    hbar(ax, both["skill"].tolist(), (both["gap"] * 100).tolist(), colour=colours, fmt="{:+.1f}")
    ax.axvline(0, color=PALETTE["brown"], linewidth=0.8)
    ax.set_xlabel("Gap (percentage points): demand share minus taught share")
    ax.set_title("Largest skill gaps and surpluses, All Scotland")
    r.save(fig, "top_gaps_scotland", "Top gaps, All Scotland", "12 skills most under-taught and 12 most over-taught relative to demand",
           supply_sample, note)

    piv = groups.pivot_table(index="skill_group", columns="rsa_region", values="gap") * 100
    cols = [NATIONAL] + sorted(c for c in piv.columns if c != NATIONAL)
    piv = piv[cols]
    lim = float(np.nanmax(np.abs(piv.to_numpy())) or 1)
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("warm", [PALETTE["sage"], "#ffffff", PALETTE["coral"]])
    fig, ax = r.figure(10, 6.5)
    im = ax.imshow(piv.to_numpy(), cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(len(cols)), [c.replace(" and ", " & ").replace("South East Scotland", "SE") for c in cols], rotation=35, ha="right")
    ax.set_yticks(range(len(piv.index)), piv.index)
    ax.grid(False)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.iat[i, j]
            if v == v:
                ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=7, color=PALETTE["brown"])
    fig.colorbar(im, ax=ax, shrink=0.7, label="Gap (percentage points)")
    ax.set_title("Gap by skill group and region")
    r.save(fig, "gap_heatmap", "Gap heatmap", "Gap in percentage points for each skill group and region", supply_sample, note)

    if trends.empty or "trend" not in trends:
        trends = pd.DataFrame(columns=["rsa_region", "skill", "trend", "tau", "trajectory_cluster"])
    has_trends = not trends.empty and "trend" in trends and (trends["trend"] != "insufficient data").any()
    tc = []
    mn = monthly[monthly["rsa_region"] == NATIONAL] if not monthly.empty else monthly
    if has_trends:
        tc = trends[trends["trend"] != "insufficient data"].groupby(["rsa_region", "trend"]).size().unstack(fill_value=0)
        tc = tc.reindex(columns=["emerging", "stable", "declining"], fill_value=0)
        tc = tc.loc[[NATIONAL] + sorted(i for i in tc.index if i != NATIONAL)]
        fig, ax = r.figure(8, 4.6)
        left = np.zeros(len(tc))
        for col, colour in zip(tc.columns, [PALETTE["coral"], PALETTE["sand"], PALETTE["brown"]]):
            ax.barh(tc.index, tc[col], left=left, color=colour, label=col.capitalize(), height=0.62)
            left += tc[col].to_numpy()
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Skills")
        ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
        ax.set_title("Trend classification by region (Mann-Kendall, α = 0.05)")
        r.save(fig, "trend_summary", "Trend summary", "Number of emerging, stable and declining skills per region", sample, CAVEAT)

        tn = trends[(trends["rsa_region"] == NATIONAL) & trends["tau"].notna()].sort_values("tau", ascending=False)
        picks = tn.head(4)["skill"].tolist() + tn.tail(2)["skill"].tolist()
        mn = monthly[monthly["rsa_region"] == NATIONAL]
        fig, ax = r.figure(9, 4.8)
        for i, s in enumerate(picks):
            ser = mn[mn["skill"] == s].sort_values("month")
            ax.plot(ser["month"], ser["share"].rolling(cfg["smoothing_window"], min_periods=1).mean(), marker="o", markersize=3,
                    label=s, linestyle="-" if i < 4 else "--")
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.1%}")
        step = max(1, len(mn["month"].unique()) // 8)
        ax.set_xticks(sorted(mn["month"].unique())[::step])
        ax.set_ylabel("Share of adverts (3-month moving average)")
        ax.legend(fontsize=8, ncol=2)
        ax.set_title("Strongest rising (solid) and falling (dashed) skills, All Scotland")
        r.save(fig, "trend_examples", "Trend examples", "Monthly demand share of the strongest rising and falling skills", sample, CAVEAT)

    for s in (fc[fc["model"] != "observed"]["skill"].drop_duplicates().head(3) if not fc.empty else []):
        f = fc[fc["skill"] == s]
        obs = f[f["model"] == "observed"].sort_values("month")
        fut = f[f["model"] != "observed"].sort_values("month")
        fig, ax = r.figure(9, 4.4)
        ax.plot(obs["month"], obs["forecast"], color=PALETTE["brown"], marker="o", markersize=3, label="Observed")
        ax.plot(fut["month"], fut["forecast"], color=PALETTE["coral"], linestyle="--", label=f"Forecast ({fut['model'].iloc[0]})")
        ax.fill_between(fut["month"], fut["lower"], fut["upper"], color=PALETTE["coral"], alpha=0.2, label="95% interval")
        months = list(obs["month"]) + list(fut["month"])
        ax.set_xticks(months[::max(1, len(months) // 9)])
        ax.set_ylabel("Adverts per month")
        ax.legend(fontsize=8)
        ax.set_title(f"12-month forecast: {s}")
        r.save(fig, f"forecast_{s.replace(' ', '_').replace('/', '_')[:30]}", f"Forecast: {s}",
               "Observed monthly adverts and 12-month forecast with 95% interval", True,
               "Forecast from few snapshots: method demonstration only.")

    if not metrics.empty and "model" in metrics:
        mm = metrics.groupby("model")[["MAE", "RMSE", "SMAPE"]].mean().reindex(["naive", "holt", "arima"]).dropna(how="all")
        fig, axes = r.figure(10, 3.8, ncols=3)
        for ax, col in zip(axes, ["MAE", "RMSE", "SMAPE"]):
            bars = ax.bar(mm.index, mm[col], color=[PALETTE["sand"], PALETTE["coral"], PALETTE["amber"]][:len(mm)])
            ax.bar_label(bars, labels=[f"{v:,.1f}" for v in mm[col]], fontsize=8, padding=2)
            ax.set_title(col + (" (%)" if col == "SMAPE" else ""), fontsize=10)
            ax.grid(axis="x", visible=False)
        fig.suptitle(f"Rolling-origin forecast accuracy, mean over {metrics['skill'].nunique()} skills (lower is better)",
                     x=0.01, ha="left", fontsize=12, color=PALETTE["brown"])
        fig.tight_layout()
        r.save(fig, "model_accuracy", "Forecast model accuracy", "Mean MAE, RMSE and SMAPE of naive, Holt and ARIMA models", sample, CAVEAT)

        best = metrics[metrics["best"]]["model"].value_counts().reindex(["naive", "holt", "arima"], fill_value=0)
        fig, ax = r.figure(6, 3.4)
        hbar(ax, best.index.tolist(), best.tolist(), colour=PALETTE["brown"], fmt="{:.0f}")
        ax.set_xlabel("Skills where the model had the lowest MAE")
        ax.set_title("Best forecasting model per skill")
        r.save(fig, "best_model_counts", "Best model counts", "How often each model was most accurate", sample, CAVEAT)
        r.table(mm.round(3).reset_index(), "model_accuracy", "Model accuracy", "Mean error metrics per model", sample)

    if len(tc) and "trajectory_cluster" in trends and trends["trajectory_cluster"].notna().any():
        wide = mn.pivot_table(index="skill", columns="month", values="share", fill_value=0)
        wide = wide.T.rolling(cfg["smoothing_window"], min_periods=1).mean().T
        z = wide.sub(wide.mean(axis=1), axis=0).div(wide.std(axis=1).replace(0, 1), axis=0)
        cl = trends[trends["rsa_region"] == NATIONAL].set_index("skill")["trajectory_cluster"].dropna()
        fig, ax = r.figure(9, 4.4)
        for k in sorted(cl.unique()):
            members = cl[cl == k].index.intersection(z.index)
            ax.plot(z.columns, z.loc[members].mean(), linewidth=2, label=f"Cluster {int(k)} ({len(members)} skills)")
        ax.set_xticks(list(z.columns)[::max(1, len(z.columns) // 8)])
        ax.set_ylabel("Standardised demand share")
        ax.legend(fontsize=8)
        ax.set_title("Average demand trajectory of each k-means cluster")
        r.save(fig, "trajectory_clusters", "Trajectory clusters", "Mean standardised monthly share for each skill cluster", sample, CAVEAT)

    r.table(nat[["skill", "skill_group", "postings", "demand_share", "supply_share", "gap", "rank_in_region"]],
            "gap_index_scotland", "Gap index, All Scotland", "Gap per skill for Scotland as a whole", supply_sample)
    if has_trends:
        r.table(trends[trends["trend"].isin(["emerging", "declining"])], "significant_trends", "Significant trends",
                "Skills with significant Mann-Kendall trends", sample)
    r.tests()
    r.finish()


if __name__ == "__main__":
    main()
