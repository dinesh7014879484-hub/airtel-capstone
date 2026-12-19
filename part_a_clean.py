"""Part A, Tasks 3–6: Audit, validate, clean, verify repeatability, and run imputation experiment."""
import hashlib
import json
import os
import random
import re
from collections import Counter

import numpy as np
import pandas as pd

from mock_api import MockTicketAPI
from part_a_ingest import deduplicate_tickets, fetch_all
from schema_check import MISSING_TOKENS, SCHEMA, is_missing, safe_float, safe_int, validate_record

CLEAN_SUB_COLS = [
    "subscriber_id",
    "name",
    "phone",
    "city",
    "plan_id",
    "contract",
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "signup_date",
    "cancellation_reason",
    "retention_offer_declined",
    "churned",
    "tenure_months_imputed",
    "monthly_charges_inr_imputed",
    "support_calls_30d_imputed",
    "billing_mismatch",
    "signup_date_invalid",
]

TICKET_COLS = [
    "ticket_id",
    "subscriber_id",
    "created_at",
    "category",
    "channel",
    "priority",
    "city",
    "agent_id",
    "resolution_hours",
    "text",
]


def collapse_spaces(val):
    return re.sub(r"\s+", " ", str(val).strip())


def audit_raw_subscribers(raw_df, valid_plan_ids):
    """Run the 14 required audit checks on raw_subscribers.csv."""
    df = raw_df.copy()
    n_rows = len(df)
    exact_dups = int(df.duplicated().sum())
    dedup_exact = df.drop_duplicates()
    key_dups_after_exact = int(dedup_exact.duplicated(subset=["subscriber_id"]).sum())

    missing_tenure = int(df["tenure_months"].apply(is_missing).sum())
    missing_charges = int(df["monthly_charges_inr"].apply(is_missing).sum())
    missing_calls = int(df["support_calls_30d"].apply(is_missing).sum())
    missing_plan = int(df["plan_id"].apply(is_missing).sum())

    contract_distinct_raw = int(df["contract"].nunique())
    city_distinct_raw = int(df["city"].nunique())

    tenure_out_of_range = 0
    charges_not_positive = 0
    billing_mismatch = 0
    unknown_plan = 0

    for _, row in df.iterrows():
        t_val, t_ok = safe_int(row["tenure_months"]) if not is_missing(row["tenure_months"]) else (None, False)
        c_val, c_ok = safe_float(row["monthly_charges_inr"]) if not is_missing(row["monthly_charges_inr"]) else (None, False)
        b_val, b_ok = safe_float(row["total_billed_inr"]) if not is_missing(row["total_billed_inr"]) else (None, False)

        t_in_range = t_ok and (1 <= t_val <= 72)
        c_positive = c_ok and (c_val > 0)

        if t_ok and not t_in_range:
            tenure_out_of_range += 1
        if c_ok and not c_positive:
            charges_not_positive += 1
        if t_in_range and c_positive and b_ok:
            if abs(b_val - (t_val * c_val)) > 1e-6:
                billing_mismatch += 1

        pid = row["plan_id"].strip()
        if not is_missing(pid) and pid not in valid_plan_ids:
            unknown_plan += 1

    unparseable_dates = int(pd.to_datetime(df["signup_date"], errors="coerce").isna().sum())

    checks = [
        ("rows", n_rows),
        ("exact_duplicate_rows", exact_dups),
        ("key_duplicate_rows_after_exact", key_dups_after_exact),
        ("missing_tenure_months", missing_tenure),
        ("missing_monthly_charges_inr", missing_charges),
        ("missing_support_calls_30d", missing_calls),
        ("missing_plan_id", missing_plan),
        ("contract_distinct_raw", contract_distinct_raw),
        ("city_distinct_raw", city_distinct_raw),
        ("tenure_out_of_range", tenure_out_of_range),
        ("monthly_charges_not_positive", charges_not_positive),
        ("billing_total_mismatch", billing_mismatch),
        ("unparseable_signup_date", unparseable_dates),
        ("unknown_plan_id", unknown_plan),
    ]
    return pd.DataFrame(checks, columns=["check", "value"])


def validate_dataframe(df, stage):
    """Run validate_record on every row and return summary rows."""
    counts = Counter()
    rows_with_any = 0
    for rec in df.to_dict(orient="records"):
        v = validate_record(rec, SCHEMA)
        if v:
            rows_with_any += 1
            for field, rule in v:
                counts[(field, rule)] += 1

    out = [
        {"stage": stage, "field": field, "rule": rule, "violations": count}
        for (field, rule), count in sorted(counts.items())
    ]
    out.append({"stage": stage, "field": "ALL", "rule": "rows_with_any_violation", "violations": rows_with_any})
    return out


def clean_subscribers(raw_df, valid_plan_ids):
    """Apply all 10 cleaning steps in exact order on a copy of raw_df."""
    df = raw_df.copy()

    # Step 1: Trim and collapse inner spaces
    for col in df.columns:
        df[col] = df[col].map(collapse_spaces)

    # Step 2: Turn missing tokens into NaN except in cancellation_reason
    for col in df.columns:
        if col == "cancellation_reason":
            continue
        df[col] = df[col].apply(lambda x: np.nan if x in MISSING_TOKENS else x)

    # Step 3: Standardise name, phone, contract, city
    df["name"] = df["name"].str.title()
    df["phone"] = df["phone"].apply(lambda x: re.sub(r"\D", "", x)[-10:] if pd.notna(x) else np.nan)
    df["contract"] = (
        df["contract"]
        .str.lower()
        .str.replace(" ", "-", regex=False)
        .replace({"mnth-to-month": "month-to-month"})
    )
    df["city"] = df["city"].str.title()

    # Step 4: Drop exact duplicates, then stale subscriber_id duplicates
    before_exact = len(df)
    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    exact_dropped = before_exact - len(df)

    before_key = len(df)
    df["_row_pos"] = range(len(df))
    df = df.sort_values(by=["last_updated", "_row_pos"], ascending=[True, True], kind="mergesort")
    df = df.drop_duplicates(subset=["subscriber_id"], keep="last").drop(columns=["_row_pos"]).reset_index(drop=True)
    stale_dropped = before_key - len(df)

    # Step 5: Reject missing or unknown plan_id
    rejected = []
    keep_mask = []
    for _, row in df.iterrows():
        pid = row["plan_id"]
        if pd.isna(pid):
            rejected.append(("subscriber", row["subscriber_id"], "missing_plan_id"))
            keep_mask.append(False)
        elif pid not in valid_plan_ids:
            rejected.append(("subscriber", row["subscriber_id"], "unknown_plan_id"))
            keep_mask.append(False)
        else:
            keep_mask.append(True)
    df = df.loc[keep_mask].reset_index(drop=True)

    # Step 6: Convert numerics and mark impossible values as missing
    df["tenure_months"] = pd.to_numeric(df["tenure_months"], errors="coerce")
    df["monthly_charges_inr"] = pd.to_numeric(df["monthly_charges_inr"], errors="coerce")
    df["support_calls_30d"] = pd.to_numeric(df["support_calls_30d"], errors="coerce")
    df["total_billed_inr"] = pd.to_numeric(df["total_billed_inr"], errors="coerce")
    df["retention_offer_declined"] = pd.to_numeric(df["retention_offer_declined"], errors="coerce").astype(int)
    df["churned"] = pd.to_numeric(df["churned"], errors="coerce").astype(int)

    df.loc[(df["tenure_months"] < 1) | (df["tenure_months"] > 72), "tenure_months"] = np.nan
    df.loc[df["monthly_charges_inr"] <= 0, "monthly_charges_inr"] = np.nan

    # Step 7: Impute with medians and record *_imputed flags
    df["tenure_months_imputed"] = df["tenure_months"].isna()
    df["monthly_charges_inr_imputed"] = df["monthly_charges_inr"].isna()
    df["support_calls_30d_imputed"] = df["support_calls_30d"].isna()

    df["tenure_months"] = df["tenure_months"].fillna(df["tenure_months"].median())
    df["support_calls_30d"] = df["support_calls_30d"].fillna(df["support_calls_30d"].median())
    plan_medians = df.groupby("plan_id")["monthly_charges_inr"].transform("median")
    df["monthly_charges_inr"] = df["monthly_charges_inr"].fillna(plan_medians)

    # Step 8: Parse signup_date
    parsed_dates = pd.to_datetime(df["signup_date"], errors="coerce")
    df["signup_date_invalid"] = parsed_dates.isna()
    df["signup_date"] = parsed_dates.dt.strftime("%Y-%m-%d").fillna("")

    # Step 9: Flag billing_mismatch only where neither tenure nor charges were imputed
    neither_imputed = (~df["tenure_months_imputed"]) & (~df["monthly_charges_inr_imputed"])
    expected_total = df["tenure_months"] * df["monthly_charges_inr"]
    df["billing_mismatch"] = neither_imputed & (df["total_billed_inr"].sub(expected_total).abs() > 1e-6)

    # Step 10: Cast integer columns, sort by subscriber_id, select final columns
    df["tenure_months"] = df["tenure_months"].round().astype(int)
    df["support_calls_30d"] = df["support_calls_30d"].round().astype(int)
    df = df.sort_values("subscriber_id").reset_index(drop=True)
    clean_df = df[CLEAN_SUB_COLS].copy()

    stats = {
        "exact_duplicates_dropped": exact_dropped,
        "stale_key_duplicates_dropped": stale_dropped,
        "rejected_subscribers": len(rejected),
        "imputed_tenure_months": int(clean_df["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(clean_df["monthly_charges_inr_imputed"].sum()),
        "imputed_support_calls_30d": int(clean_df["support_calls_30d_imputed"].sum()),
        "billing_mismatch_flagged": int(clean_df["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(clean_df["signup_date_invalid"].sum()),
        "subscribers_out": len(clean_df),
    }
    return clean_df, rejected, stats


def clean_tickets_and_usage(clean_sub_ids):
    """Fetch tickets and filter tickets + monthly_usage against clean subscriber IDs."""
    raw_tickets, _ = fetch_all(MockTicketAPI(), per_page=50, sleep=lambda s: None)
    unique_tickets = deduplicate_tickets(raw_tickets)
    tickets_df = pd.DataFrame(unique_tickets)

    orphan_t_mask = ~tickets_df["subscriber_id"].isin(clean_sub_ids)
    rejected_tickets = [
        ("ticket", tid, "orphan_subscriber")
        for tid in tickets_df.loc[orphan_t_mask, "ticket_id"].tolist()
    ]
    clean_tickets = tickets_df.loc[~orphan_t_mask].copy()
    clean_tickets["created_at"] = pd.to_datetime(clean_tickets["created_at"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
    clean_tickets = clean_tickets.sort_values("ticket_id").reset_index(drop=True)[TICKET_COLS]

    usage_df = pd.read_csv("data/monthly_usage.csv", dtype={"subscriber_id": str, "month": str})
    orphan_u_mask = ~usage_df["subscriber_id"].isin(clean_sub_ids)
    rejected_usage = [
        ("monthly_usage", f"{r.subscriber_id}|{r.month}", "orphan_subscriber")
        for r in usage_df.loc[orphan_u_mask].itertuples(index=False)
    ]
    clean_usage = usage_df.loc[~orphan_u_mask].reset_index(drop=True)

    return clean_tickets, clean_usage, rejected_tickets, rejected_usage


def run_imputation_experiment(clean_df):
    """Task 6: Compare global_mean, global_median, and plan_median MAE on 200 hidden charges."""
    eligible = clean_df.loc[~clean_df["monthly_charges_inr_imputed"], ["subscriber_id", "plan_id", "monthly_charges_inr"]].reset_index(drop=True)
    rng = random.Random(7)
    hidden_idx = set(rng.sample(range(len(eligible)), 200))

    train = eligible.loc[~eligible.index.isin(hidden_idx)]
    test = eligible.loc[eligible.index.isin(hidden_idx)]

    g_mean = train["monthly_charges_inr"].mean()
    g_median = train["monthly_charges_inr"].median()
    p_medians = train.groupby("plan_id")["monthly_charges_inr"].median()

    actual = test["monthly_charges_inr"]
    mae_mean = float((actual - g_mean).abs().mean())
    mae_median = float((actual - g_median).abs().mean())
    mae_plan = float((actual - test["plan_id"].map(p_medians)).abs().mean())

    return pd.DataFrame(
        [
            {"strategy": "global_mean", "mae_inr": round(mae_mean, 4)},
            {"strategy": "global_median", "mae_inr": round(mae_median, 4)},
            {"strategy": "plan_median", "mae_inr": round(mae_plan, 4)},
        ]
    )


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def main():
    os.makedirs("data/clean", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    raw_df = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)
    plans_df = pd.read_csv("data/plans.csv", dtype=str, keep_default_na=False)
    valid_plan_ids = set(plans_df["plan_id"])

    # Task 3: Audit
    audit_df = audit_raw_subscribers(raw_df, valid_plan_ids)
    audit_df.to_csv("outputs/audit_report.csv", index=False)

    # Task 5: Run cleaning twice to prove repeatability
    clean_df_1, rejected_subs, sub_stats = clean_subscribers(raw_df, valid_plan_ids)
    clean_df_1.to_csv("data/clean/subscribers.csv", index=False)
    sha1 = file_sha256("data/clean/subscribers.csv")

    clean_df_2, _, _ = clean_subscribers(raw_df, valid_plan_ids)
    clean_df_2.to_csv("data/clean/subscribers.csv", index=False)
    sha2 = file_sha256("data/clean/subscribers.csv")

    # Task 4: Schema validation on raw and clean (read back as strings)
    clean_as_str = pd.read_csv("data/clean/subscribers.csv", dtype=str, keep_default_na=False)
    val_rows = validate_dataframe(raw_df, "raw") + validate_dataframe(clean_as_str, "clean")
    pd.DataFrame(val_rows).to_csv("outputs/validation_report.csv", index=False)

    # Clean tickets and monthly_usage
    clean_sub_ids = set(clean_df_1["subscriber_id"])
    clean_tickets, clean_usage, rej_tickets, rej_usage = clean_tickets_and_usage(clean_sub_ids)
    clean_tickets.to_csv("data/clean/tickets.csv", index=False)
    clean_usage.to_csv("data/clean/monthly_usage.csv", index=False)

    # Rejected rows
    all_rejected = rejected_subs + rej_tickets + rej_usage
    pd.DataFrame(all_rejected, columns=["entity", "record_id", "reason"]).to_csv(
        "outputs/rejected_rows.csv", index=False
    )

    # Clean log
    clean_log = {
        **sub_stats,
        "tickets_out": len(clean_tickets),
        "usage_rows_out": len(clean_usage),
        "rejected_tickets": len(rej_tickets),
        "rejected_usage_rows": len(rej_usage),
        "sha256_run1": sha1,
        "sha256_run2": sha2,
    }
    with open("outputs/clean_log.json", "w", encoding="utf-8") as f:
        json.dump(clean_log, f, indent=2)

    # Task 6: Imputation experiment
    imp_df = run_imputation_experiment(clean_df_1)
    imp_df.to_csv("outputs/imputation_experiment.csv", index=False)

    print("Part A complete. SHA-256 match:", sha1 == sha2)


if __name__ == "__main__":
    main()
