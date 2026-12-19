"""Part E5: Build urgency-only and risk-aware priority queues and evaluate churn lift."""
import json
import os

import pandas as pd

URGENCY_RANK = {"urgent": 0, "normal": 1, "low": 2}
BAND_RANK = {"High": 0, "Medium": 1, "Low": 2}


def main():
    os.makedirs("outputs", exist_ok=True)

    ext_df = pd.read_csv("outputs/extraction_results.csv", keep_default_na=False)
    accepted = ext_df[ext_df["status"] == "accepted"].copy()

    tickets_df = pd.read_csv("data/clean/tickets.csv", keep_default_na=False)[["ticket_id", "subscriber_id", "created_at"]]
    scores_df = pd.read_csv("outputs/churn_scores.csv", keep_default_na=False)
    features_df = pd.read_csv("outputs/subscriber_features.csv", keep_default_na=False)

    merged = (
        accepted.merge(tickets_df, on="ticket_id", how="left")
        .merge(scores_df, on="subscriber_id", how="left")
    )
    merged["churn_probability"] = merged["churn_probability"].astype(float)

    # Urgency-only queue (top 25)
    urgency_only = merged.sort_values(
        by=["urgency", "created_at", "ticket_id"],
        key=lambda col: col.map(URGENCY_RANK) if col.name == "urgency" else col,
    ).head(25)

    # Risk-aware queue (top 25)
    risk_aware = merged.sort_values(
        by=["urgency", "risk_band", "created_at", "ticket_id"],
        key=lambda col: (
            col.map(URGENCY_RANK)
            if col.name == "urgency"
            else col.map(BAND_RANK)
            if col.name == "risk_band"
            else col
        ),
    ).head(25)

    queue_cols = ["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band", "churn_probability"]
    risk_aware[queue_cols].to_csv("outputs/priority_queue.csv", index=False)

    churn_map = dict(zip(features_df["subscriber_id"], features_df["churned"].astype(int)))
    base_churn_rate = round(float(features_df["churned"].astype(int).mean()), 4)

    urg_subs = set(urgency_only["subscriber_id"])
    urg_churn_rate = round(sum(churn_map[s] for s in urg_subs) / len(urg_subs), 4)

    risk_subs = set(risk_aware["subscriber_id"])
    risk_churn_rate = round(sum(churn_map[s] for s in risk_subs) / len(risk_subs), 4)

    lift = round(risk_churn_rate / base_churn_rate, 2) if base_churn_rate > 0 else 0.0
    urg_low_band_tickets = int((urgency_only["risk_band"] == "Low").sum())

    eval_data = {
        "base_churn_rate": base_churn_rate,
        "urgency_only_distinct_subscribers": len(urg_subs),
        "urgency_only_churn_rate": urg_churn_rate,
        "risk_aware_distinct_subscribers": len(risk_subs),
        "risk_aware_churn_rate": risk_churn_rate,
        "risk_aware_lift": lift,
        "urgency_only_low_band_tickets": urg_low_band_tickets,
    }
    with open("outputs/queue_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(eval_data, f, indent=2)

    print("Part E5 complete.")
    print("Queue evaluation:", eval_data)
    print("\nTop 5 risk-aware rows:\n", risk_aware[queue_cols].head(5).to_string(index=False))


if __name__ == "__main__":
    main()
