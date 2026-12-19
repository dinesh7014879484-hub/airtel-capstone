"""Part B, Task 4: Reconcile SQLite queries against pandas and DuckDB, copy subscriber_features.csv,
record unpaged q01 row count, and benchmark q07/q08 across engines.

Note on rounding tolerance (0.01 + 1e-9):
SQLite rounds a half away from zero while pandas rounds a half to the nearest even digit,
so the two engines can differ by exactly 0.01 on an exact half (e.g., S1861 in q08: -15.63 vs -15.62).
"""
import re
import shutil
import sqlite3
import time

import duckdb
import numpy as np
import pandas as pd

TOL = 0.01 + 1e-9


def frames_match(df_sql, df_other):
    if len(df_sql) != len(df_other) or list(df_sql.columns) != list(df_other.columns):
        return False
    a = df_sql.reset_index(drop=True)
    b = df_other.reset_index(drop=True)
    for col in a.columns:
        if pd.api.types.is_numeric_dtype(a[col]) and pd.api.types.is_numeric_dtype(b[col]):
            if not np.allclose(a[col].astype(float), b[col].astype(float), atol=TOL, rtol=0, equal_nan=True):
                return False
        else:
            if not (a[col].astype(str).values == b[col].astype(str).values).all():
                return False
    return True


def load_named_queries():
    text = open("queries.sql", encoding="utf-8").read()
    parts = re.split(r"^-- name: (\w+)\s*$", text, flags=re.M)
    return {name: sql.strip().rstrip(";") for name, sql in zip(parts[1::2], parts[2::2])}


def pandas_q02(plans, subs):
    m = plans.merge(subs, on="plan_id", how="inner")
    out = (
        m.groupby("plan_id", as_index=False)
        .agg(
            subscribers=("subscriber_id", "count"),
            avg_charges_inr=("monthly_charges_inr", "mean"),
            churn_rate_pct=("churned", lambda s: 100.0 * s.sum() / len(s)),
        )
        .sort_values("plan_id")
    )
    out["avg_charges_inr"] = out["avg_charges_inr"].round(2)
    out["churn_rate_pct"] = out["churn_rate_pct"].round(2)
    return out


def pandas_q03(plans, subs):
    m = plans.merge(subs[["subscriber_id", "plan_id"]], on="plan_id", how="left")
    out = (
        m.groupby(["plan_id", "plan_name"], as_index=False)
        .agg(subscribers=("subscriber_id", "count"))
        .sort_values("plan_id")
    )
    return out


def pandas_q05(tickets):
    billing = set(tickets.loc[tickets["category"] == "billing", "subscriber_id"])
    router = set(tickets.loc[tickets["category"] == "router", "subscriber_id"])
    return pd.DataFrame([{
        "n_union_all": len(billing) + len(router),
        "n_union": len(billing | router),
        "n_intersect": len(billing & router),
        "n_billing_only": len(billing - router),
    }])


def pandas_q07(subs):
    df = subs[["city", "subscriber_id", "monthly_charges_inr"]].copy()
    df["city_avg_charges_inr"] = df.groupby("city")["monthly_charges_inr"].transform("mean").round(2)
    df = df.sort_values(["city", "monthly_charges_inr", "subscriber_id"], ascending=[True, False, True])
    df["row_num"] = df.groupby("city").cumcount() + 1
    df["rnk"] = df.groupby("city")["monthly_charges_inr"].rank(method="min", ascending=False).astype(int)
    df["dense_rnk"] = df.groupby("city")["monthly_charges_inr"].rank(method="dense", ascending=False).astype(int)
    out = df.loc[df["row_num"] <= 3, [
        "city", "subscriber_id", "monthly_charges_inr", "row_num", "rnk", "dense_rnk", "city_avg_charges_inr"
    ]]
    return out.sort_values(["city", "row_num"]).reset_index(drop=True)


def pandas_q08(usage):
    df = usage.sort_values(["subscriber_id", "month"]).copy()
    df["usage_sep_gb"] = df.groupby("subscriber_id")["data_gb"].shift(1)
    df["usage_3m_avg_gb"] = (
        df.groupby("subscriber_id")["data_gb"]
        .transform(lambda s: s.rolling(3, min_periods=1).mean())
        .round(2)
    )
    oct_df = df.loc[df["month"] == "2026-10"].copy()
    oct_df["usage_oct_gb"] = oct_df["data_gb"]
    oct_df["usage_change_pct"] = (100.0 * (oct_df["usage_oct_gb"] - oct_df["usage_sep_gb"]) / oct_df["usage_sep_gb"]).round(2)
    return oct_df[["subscriber_id", "usage_oct_gb", "usage_sep_gb", "usage_change_pct", "usage_3m_avg_gb"]].sort_values(
        "subscriber_id"
    ).reset_index(drop=True)


def main():
    # Copy q09_features to outputs/subscriber_features.csv
    shutil.copyfile("outputs/sql_q09_features.csv", "outputs/subscriber_features.csv")

    con = sqlite3.connect("data/care.db")
    con.execute("PRAGMA foreign_keys = ON")

    plans = pd.read_sql_query("SELECT * FROM plans", con)
    subscribers = pd.read_sql_query("SELECT * FROM subscribers", con)
    tickets = pd.read_sql_query("SELECT * FROM tickets", con)
    monthly_usage = pd.read_sql_query("SELECT * FROM monthly_usage", con)
    queries = load_named_queries()

    # Unpaged q01 count
    q01_unpaged = con.execute(
        """
        SELECT COUNT(*) FROM subscribers
        WHERE city IN ('Delhi', 'Pune')
          AND monthly_charges_inr BETWEEN 600 AND 900
          AND name LIKE 'A%'
        """
    ).fetchone()[0]
    with open("outputs/q01_unpaged_rows.txt", "w", encoding="utf-8") as f:
        f.write(f"{q01_unpaged}\n")

    # Reconcile pandas (q02, q03, q05, q07, q08) + DuckDB (q07)
    reconcile_rows = []
    pd_funcs = {
        "q02_plan_summary": lambda: pandas_q02(plans, subscribers),
        "q03_plan_leftjoin": lambda: pandas_q03(plans, subscribers),
        "q05_set_operations": lambda: pandas_q05(tickets),
        "q07_top_per_city": lambda: pandas_q07(subscribers),
        "q08_usage_trend": lambda: pandas_q08(monthly_usage),
    }

    for qname, fn in pd_funcs.items():
        df_sql = pd.read_csv(f"outputs/sql_{qname}.csv")
        df_pd = fn()
        reconcile_rows.append({
            "query": qname,
            "engine": "pandas",
            "rows_sql": len(df_sql),
            "rows_other": len(df_pd),
            "match": frames_match(df_sql, df_pd),
        })

    df_sql_q07 = pd.read_csv("outputs/sql_q07_top_per_city.csv")
    df_duck_q07 = duckdb.sql(queries["q07_top_per_city"]).df()
    reconcile_rows.append({
        "query": "q07_top_per_city",
        "engine": "duckdb",
        "rows_sql": len(df_sql_q07),
        "rows_other": len(df_duck_q07),
        "match": frames_match(df_sql_q07, df_duck_q07),
    })

    rec_df = pd.DataFrame(reconcile_rows)
    rec_df.to_csv("outputs/sql_pandas_reconciliation.csv", index=False)

    # Benchmark q07 and q08 across SQLite, pandas, DuckDB
    bench_rows = []
    for qname, pd_fn in [("q07_top_per_city", lambda: pandas_q07(subscribers)), ("q08_usage_trend", lambda: pandas_q08(monthly_usage))]:
        t0 = time.perf_counter()
        pd.read_sql_query(queries[qname], con)
        bench_rows.append({"engine": "sqlite", "query": qname, "seconds": round(time.perf_counter() - t0, 6)})

        t0 = time.perf_counter()
        pd_fn()
        bench_rows.append({"engine": "pandas", "query": qname, "seconds": round(time.perf_counter() - t0, 6)})

        t0 = time.perf_counter()
        duckdb.sql(queries[qname]).df()
        bench_rows.append({"engine": "duckdb", "query": qname, "seconds": round(time.perf_counter() - t0, 6)})

    bench_df = pd.DataFrame(bench_rows)
    bench_df.to_csv("outputs/engine_comparison.csv", index=False)
    con.close()

    print("Part B reconciliation:\n", rec_df.to_string(index=False))
    print("\nq01 unpaged rows:", q01_unpaged)
    print("\nEngine comparison:\n", bench_df.to_string(index=False))


if __name__ == "__main__":
    main()
