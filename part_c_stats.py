"""Part C, Tasks 1-4: Descriptives, outliers, sampling, CLT, hypothesis tests, CIs, error rates."""
import json
import math
import os

import numpy as np
import pandas as pd
from scipy import stats

METRO_CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def load_closed_tickets():
    df = pd.read_csv("data/clean/tickets.csv")
    closed = df.loc[df["resolution_hours"].notna()].copy()
    closed["resolution_hours"] = closed["resolution_hours"].astype(float)
    return closed


def compute_descriptives(closed):
    s = closed["resolution_hours"]
    rows = [
        ("n", int(len(s))),
        ("mean", round(float(s.mean()), 2)),
        ("median", round(float(s.median()), 2)),
        ("std_sample", round(float(s.std(ddof=1)), 2)),
        ("std_population", round(float(s.std(ddof=0)), 2)),
        ("skew", round(float(s.skew()), 2)),
        ("q1", round(float(s.quantile(0.25)), 2)),
        ("q3", round(float(s.quantile(0.75)), 2)),
    ]
    return pd.DataFrame(rows, columns=["metric", "value"])


def compute_outliers(closed):
    s = closed["resolution_hours"]
    q1 = float(s.quantile(0.25))
    q3 = float(s.quantile(0.75))
    iqr = q3 - q1

    rows = []
    for k in (1.0, 1.5, 3.0):
        fence = q3 + k * iqr
        cnt = int((s > fence).sum())
        rows.append({"method": "iqr", "parameter": k, "count": cnt})

    pop_sd = float(s.std(ddof=0))
    z_abs = np.abs((s - float(s.mean())) / pop_sd)
    rows.append({"method": "z_score", "parameter": 3, "count": int((z_abs > 3).sum())})
    return pd.DataFrame(rows, columns=["method", "parameter", "count"])


def tvd(sample_series, pop_series):
    p_samp = sample_series.value_counts(normalize=True)
    p_pop = pop_series.value_counts(normalize=True)
    idx = p_samp.index.union(p_pop.index)
    diff = (p_samp.reindex(idx, fill_value=0.0) - p_pop.reindex(idx, fill_value=0.0)).abs()
    return float(0.5 * diff.sum())


def compute_sampling_and_clt(closed):
    pop_mean = float(closed["resolution_hours"].mean())

    srs = closed.sample(400, random_state=7)
    stratified = closed.groupby("city", group_keys=False).sample(frac=400 / len(closed), random_state=7)
    convenience = closed.sort_values(["city", "ticket_id"]).head(400)

    samp_rows = [
        {
            "method": "srs",
            "n": len(srs),
            "mean_error": round(abs(float(srs["resolution_hours"].mean()) - pop_mean), 4),
            "city_tvd": round(tvd(srs["city"], closed["city"]), 4),
        },
        {
            "method": "stratified",
            "n": len(stratified),
            "mean_error": round(abs(float(stratified["resolution_hours"].mean()) - pop_mean), 4),
            "city_tvd": round(tvd(stratified["city"], closed["city"]), 4),
        },
        {
            "method": "convenience",
            "n": len(convenience),
            "mean_error": round(abs(float(convenience["resolution_hours"].mean()) - pop_mean), 4),
            "city_tvd": round(tvd(convenience["city"], closed["city"]), 4),
        },
    ]
    samp_df = pd.DataFrame(samp_rows, columns=["method", "n", "mean_error", "city_tvd"])

    values = closed["resolution_hours"].to_numpy(dtype=float)
    rng = np.random.default_rng(42)
    sample_means = np.array([rng.choice(values, size=50, replace=True).mean() for _ in range(500)])

    pop_sd = float(np.std(values, ddof=0))
    theo_se = pop_sd / math.sqrt(50)
    emp_sd = float(np.std(sample_means, ddof=1))

    clt = {
        "empirical_sd_of_means": round(emp_sd, 4),
        "theoretical_se": round(theo_se, 4),
        "ratio": round(emp_sd / theo_se, 4),
        "skew_of_means": round(float(pd.Series(sample_means).skew()), 4),
        "skew_of_population": round(float(closed["resolution_hours"].skew()), 4),
    }
    return samp_df, clt


def compute_hypothesis_tests(closed):
    alpha = 0.05
    rows = []

    # T1: one-sample t-test vs 24
    x1 = closed["resolution_hours"].to_numpy(dtype=float)
    n1 = len(x1)
    t1 = (x1.mean() - 24.0) / (x1.std(ddof=1) / math.sqrt(n1))
    df1 = n1 - 1
    p1 = float(2 * stats.t.sf(abs(t1), df=df1))
    rows.append({
        "test_id": "T1",
        "description": "One-sample t-test: mean resolution hours vs 24",
        "statistic": round(float(t1), 4),
        "df": df1,
        "p_value": p1,
        "decision": "reject_H0" if p1 < alpha else "fail_to_reject_H0",
    })

    # T2: weekday vs weekend with Welch SE and df = n1 + n2 - 2
    dt = pd.to_datetime(closed["created_at"])
    wk = closed.loc[dt.dt.dayofweek < 5, "resolution_hours"].to_numpy(dtype=float)
    we = closed.loc[dt.dt.dayofweek >= 5, "resolution_hours"].to_numpy(dtype=float)
    n_wk, n_we = len(wk), len(we)
    se2 = math.sqrt(wk.var(ddof=1) / n_wk + we.var(ddof=1) / n_we)
    t2 = (wk.mean() - we.mean()) / se2
    df2 = n_wk + n_we - 2
    p2 = float(2 * stats.t.sf(abs(t2), df=df2))
    rows.append({
        "test_id": "T2",
        "description": "Two-sample t-test: weekday vs weekend resolution hours",
        "statistic": round(float(t2), 4),
        "df": df2,
        "p_value": p2,
        "decision": "reject_H0" if p2 < alpha else "fail_to_reject_H0",
    })

    # T3: paired t-test on agents hours_before - hours_after
    agents = pd.read_csv("data/agents.csv")
    diff = (agents["hours_before"] - agents["hours_after"]).to_numpy(dtype=float)
    n3 = len(diff)
    t3 = diff.mean() / (diff.std(ddof=1) / math.sqrt(n3))
    df3 = n3 - 1
    p3 = float(2 * stats.t.sf(abs(t3), df=df3))
    rows.append({
        "test_id": "T3",
        "description": "Paired t-test: agent hours_before minus hours_after",
        "statistic": round(float(t3), 4),
        "df": df3,
        "p_value": p3,
        "decision": "reject_H0" if p3 < alpha else "fail_to_reject_H0",
    })

    # T4: one-way ANOVA across 4 metro cities
    metro = closed.loc[closed["city"].isin(METRO_CITIES)].copy()
    groups = [metro.loc[metro["city"] == c, "resolution_hours"].to_numpy(dtype=float) for c in METRO_CITIES]
    f_stat, p4 = stats.f_oneway(*groups)
    df4 = len(METRO_CITIES) - 1
    rows.append({
        "test_id": "T4",
        "description": "One-way ANOVA: resolution hours across 4 metro cities",
        "statistic": round(float(f_stat), 4),
        "df": df4,
        "p_value": float(p4),
        "decision": "reject_H0" if p4 < alpha else "fail_to_reject_H0",
    })

    # T5: chi-square test of independence (4 metro cities vs channel)
    ct = pd.crosstab(metro["city"], metro["channel"])
    chi2, p5, dof5, _ = stats.chi2_contingency(ct)
    rows.append({
        "test_id": "T5",
        "description": "Chi-square test: metro city vs ticket channel",
        "statistic": round(float(chi2), 4),
        "df": int(dof5),
        "p_value": float(p5),
        "decision": "reject_H0" if p5 < alpha else "fail_to_reject_H0",
    })

    return pd.DataFrame(rows, columns=["test_id", "description", "statistic", "df", "p_value", "decision"])


def compute_confidence_intervals(closed):
    rows = []
    for city in METRO_CITIES:
        vals = closed.loc[closed["city"] == city, "resolution_hours"].to_numpy(dtype=float)
        n = len(vals)
        mean = float(vals.mean())
        se = float(vals.std(ddof=1) / math.sqrt(n))
        t_crit = float(stats.t.ppf(0.975, df=n - 1))
        rows.append({
            "city": city,
            "n": n,
            "mean": round(mean, 2),
            "ci_low": round(mean - t_crit * se, 2),
            "ci_high": round(mean + t_crit * se, 2),
        })
    return pd.DataFrame(rows, columns=["city", "n", "mean", "ci_low", "ci_high"])


def compute_error_rates(closed):
    base = closed["resolution_hours"].to_numpy(dtype=float)
    base_mean = float(base.mean())
    scenarios = [(24, 40), (28, 40), (24, 160), (28, 160)]
    rows = []

    for true_mean, n in scenarios:
        pop = base + (true_mean - base_mean)
        rng = np.random.default_rng(11)
        t_crit = float(stats.t.ppf(0.975, df=n - 1))
        rejections = 0
        for _ in range(2000):
            sample = rng.choice(pop, size=n, replace=True)
            se = float(np.std(sample, ddof=1) / math.sqrt(n))
            t_stat = abs((float(np.mean(sample)) - 24.0) / se)
            if t_stat > t_crit:
                rejections += 1
        rows.append({
            "true_mean": true_mean,
            "sample_size": n,
            "rejection_rate": round(rejections / 2000.0, 4),
        })
    return pd.DataFrame(rows, columns=["true_mean", "sample_size", "rejection_rate"])


def main():
    os.makedirs("outputs", exist_ok=True)
    closed = load_closed_tickets()

    desc_df = compute_descriptives(closed)
    desc_df.to_csv("outputs/descriptives.csv", index=False)

    out_df = compute_outliers(closed)
    out_df.to_csv("outputs/outliers.csv", index=False)

    samp_df, clt = compute_sampling_and_clt(closed)
    samp_df.to_csv("outputs/sampling.csv", index=False)
    with open("outputs/clt.json", "w", encoding="utf-8") as f:
        json.dump(clt, f, indent=2)

    ht_df = compute_hypothesis_tests(closed)
    ht_df.to_csv("outputs/hypothesis_tests.csv", index=False)

    ci_df = compute_confidence_intervals(closed)
    ci_df.to_csv("outputs/confidence_intervals.csv", index=False)

    err_df = compute_error_rates(closed)
    err_df.to_csv("outputs/error_rates.csv", index=False)

    print("Part C complete.")
    print(desc_df.to_string(index=False))
    print("\nHypothesis tests:\n", ht_df.to_string(index=False))
    print("\nError rates:\n", err_df.to_string(index=False))


if __name__ == "__main__":
    main()
