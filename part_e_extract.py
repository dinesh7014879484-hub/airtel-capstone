"""Part E1: Validated ticket extraction with retry feedback and trade-off measurements."""
import json
import os

import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract

CATEGORY_TO_ISSUE = {
    "billing": "billing",
    "router": "technical",
    "roaming": "technical",
    "sim": "technical",
    "cancellation": "cancellation",
    "other": "other",
}


def extract(ticket_id, text, max_attempts):
    feedback = ""
    last_reason = ""
    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback=feedback)
        raw = mock_extract(prompt, ticket_id, attempt)
        try:
            obj = parse(raw)
        except ValueError as exc:
            last_reason = "parse"
            feedback = f"Your previous response was invalid: parse error ({exc})."
            continue

        problems = check(obj)
        if not problems:
            return {
                "ticket_id": ticket_id,
                "status": "accepted",
                "attempts": attempt,
                "failure_reason": "",
                "issue_type": obj["issue_type"],
                "urgency": obj["urgency"],
                "prompt_chars": len(prompt),
                "calls": attempt,
            }
        last_reason = "validation"
        feedback = f"Your previous response was invalid: {', '.join(problems)}."

    # Count total prompt chars sent across all max_attempts calls
    total_chars = 0
    fb = ""
    for _ in range(1, max_attempts + 1):
        p = build_prompt(text, feedback=fb)
        total_chars += len(p)
        fb = f"Your previous response was invalid: {last_reason} error."

    return {
        "ticket_id": ticket_id,
        "status": "rejected",
        "attempts": max_attempts,
        "failure_reason": last_reason,
        "issue_type": "",
        "urgency": "",
        "prompt_chars": total_chars,
        "calls": max_attempts,
    }


def main():
    os.makedirs("outputs", exist_ok=True)
    tickets = pd.read_csv("data/clean/tickets.csv").sort_values("ticket_id").head(300).reset_index(drop=True)

    raw_texts = tickets["text"].astype(str).tolist()
    cleaned_texts = [clean_for_prompt(t) for t in raw_texts]
    chars_before = sum(len(t) for t in raw_texts)
    chars_after = sum(len(t) for t in cleaned_texts)
    reduction_pct = round(100.0 * (chars_before - chars_after) / chars_before, 2)

    with open("outputs/prompt_cleaning.json", "w", encoding="utf-8") as f:
        json.dump({
            "chars_before": chars_before,
            "chars_after": chars_after,
            "reduction_pct": reduction_pct,
        }, f, indent=2)

    tradeoff_rows = []
    results_max2 = []

    for max_attempts in (1, 2, 3):
        accepted = 0
        rejected = 0
        total_calls = 0
        total_prompt_chars = 0

        for row, ctext in zip(tickets.itertuples(index=False), cleaned_texts):
            # Recompute exact cumulative prompt chars for every attempt including retries
            fb = ""
            attempt_chars = 0
            outcome = None
            for attempt in range(1, max_attempts + 1):
                prompt = build_prompt(ctext, feedback=fb)
                attempt_chars += len(prompt)
                raw = mock_extract(prompt, row.ticket_id, attempt)
                try:
                    obj = parse(raw)
                except ValueError as exc:
                    reason = "parse"
                    fb = f"Your previous response was invalid: parse error ({exc})."
                    outcome = ("rejected", attempt, reason, "", "")
                    continue
                problems = check(obj)
                if not problems:
                    outcome = ("accepted", attempt, "", obj["issue_type"], obj["urgency"])
                    break
                reason = "validation"
                fb = f"Your previous response was invalid: {', '.join(problems)}."
                outcome = ("rejected", attempt, reason, "", "")

            status, attempts, reason, issue_type, urgency = outcome
            total_calls += attempts
            total_prompt_chars += attempt_chars
            if status == "accepted":
                accepted += 1
            else:
                rejected += 1

            if max_attempts == 2:
                results_max2.append({
                    "ticket_id": row.ticket_id,
                    "status": status,
                    "attempts": attempts,
                    "failure_reason": reason,
                    "issue_type": issue_type,
                    "urgency": urgency,
                })

        tradeoff_rows.append({
            "max_attempts": max_attempts,
            "accepted": accepted,
            "rejected": rejected,
            "mean_attempts": round(total_calls / len(tickets), 4),
            "prompt_chars": total_prompt_chars,
        })

    pd.DataFrame(tradeoff_rows).to_csv("outputs/extraction_tradeoff.csv", index=False)
    res_df = pd.DataFrame(results_max2)
    res_df.to_csv("outputs/extraction_results.csv", index=False)

    # Quality agreement on accepted rows
    accepted_df = res_df.loc[res_df["status"] == "accepted"].merge(
        tickets[["ticket_id", "category"]], on="ticket_id", how="left"
    )
    mapped_cat = accepted_df["category"].map(CATEGORY_TO_ISSUE)
    agreement = float((accepted_df["issue_type"] == mapped_cat).mean())
    with open("outputs/extraction_quality.json", "w", encoding="utf-8") as f:
        json.dump({
            "accepted": int(len(accepted_df)),
            "issue_type_agreement": round(agreement, 4),
        }, f, indent=2)

    print("Part E1 complete.")
    print(pd.DataFrame(tradeoff_rows).to_string(index=False))
    print("Quality:", {"accepted": int(len(accepted_df)), "issue_type_agreement": round(agreement, 4)})


if __name__ == "__main__":
    main()
