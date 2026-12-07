import pandas as pd

NATIONAL = "All Scotland"


def with_national(df, keys, value):
    nat = df.groupby([k for k in keys if k != "rsa_region"], as_index=False)[value].sum()
    nat["rsa_region"] = NATIONAL
    return pd.concat([df, nat], ignore_index=True)


def region_postings(demand):
    per = demand.drop_duplicates(["rsa_region", "month"]).groupby("rsa_region")["region_month_postings"].sum()
    per[NATIONAL] = per.sum()
    return per


def demand_shares(demand, keys=("rsa_region", "skill", "skill_group")):
    keys = list(keys)
    d = demand.groupby(keys, as_index=False)["postings"].sum()
    d = with_national(d, keys, "postings")
    d["demand_share"] = d["postings"] / d.groupby("rsa_region")["postings"].transform("sum")
    return d


def latest_supply(supply):
    latest = supply[supply["year"] == supply.groupby("rsa_region")["year"].transform("max")]
    s = latest.groupby(["rsa_region", "skill", "skill_group"], as_index=False)["weighted_hours"].sum()
    s = with_national(s, ["rsa_region", "skill", "skill_group"], "weighted_hours")
    s["supply_share"] = s["weighted_hours"] / s.groupby("rsa_region")["weighted_hours"].transform("sum")
    return s


def gap_index(demand, supply, min_region_postings=200, min_cell_postings=10, level="skill"):
    d = demand_shares(demand)
    s = latest_supply(supply)
    if level == "skill_group":
        d = d.groupby(["rsa_region", "skill_group"], as_index=False)[["postings", "demand_share"]].sum()
        s = s.groupby(["rsa_region", "skill_group"], as_index=False)[["weighted_hours", "supply_share"]].sum()
        keys = ["rsa_region", "skill_group"]
    else:
        keys = ["rsa_region", "skill", "skill_group"]
    g = d.merge(s, on=keys, how="outer")
    g[["postings", "demand_share", "weighted_hours", "supply_share"]] = g[
        ["postings", "demand_share", "weighted_hours", "supply_share"]].fillna(0)
    g = g[g["rsa_region"].isin(set(d["rsa_region"]))]
    g["gap"] = g["demand_share"] - g["supply_share"]
    totals = region_postings(demand)
    g["region_postings"] = g["rsa_region"].map(totals).fillna(0).astype(int)
    g["has_supply_data"] = g["rsa_region"].isin(set(s["rsa_region"]))
    g["small_cell"] = (g["region_postings"] < min_region_postings) | (g["postings"] < min_cell_postings)
    g["rank_in_region"] = g.groupby("rsa_region")["gap"].rank(ascending=False, method="first").astype(int)
    for col in ("demand_share", "supply_share", "gap"):
        g[col] = g[col].round(5)
    return g.sort_values(["rsa_region", "rank_in_region"]).reset_index(drop=True)


def gap_by_year(demand, supply):
    d = demand.assign(year=demand["month"].str[:4].astype(int))
    d = d.groupby(["rsa_region", "year", "skill", "skill_group"], as_index=False)["postings"].sum()
    d["demand_share"] = d["postings"] / d.groupby(["rsa_region", "year"])["postings"].transform("sum")
    years = sorted(supply["year"].unique())
    d["supply_year"] = d["year"].map(lambda y: max([v for v in years if v <= y], default=min(years)))
    s = supply.groupby(["rsa_region", "year", "skill"], as_index=False)["share"].sum().rename(
        columns={"year": "supply_year", "share": "supply_share"})
    g = d.merge(s, on=["rsa_region", "supply_year", "skill"], how="left").fillna({"supply_share": 0})
    g["gap"] = (g["demand_share"] - g["supply_share"]).round(5)
    return g
