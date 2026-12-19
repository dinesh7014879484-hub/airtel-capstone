"""Part B, Tasks 1 & 2: Build constrained SQLite DB data/care.db and verify integrity constraints."""
import os
import sqlite3

import pandas as pd

DB_PATH = "data/care.db"


def get_connection():
    con = sqlite3.connect(DB_PATH)
    con.execute("PRAGMA foreign_keys = ON")
    return con


def load_database():
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)

    con = get_connection()
    with open("schema.sql", encoding="utf-8") as f:
        con.executescript(f.read())
    con.execute("PRAGMA foreign_keys = ON")

    # 1. plans
    plans = pd.read_csv("data/plans.csv")
    plans.to_sql("plans", con, if_exists="append", index=False)

    # 2. subscribers (exclude bookkeeping columns; autopay Yes/No -> 1/0)
    subs = pd.read_csv("data/clean/subscribers.csv", dtype={"phone": str})
    subs["autopay"] = subs["autopay"].map({"Yes": 1, "No": 0}).astype(int)
    subs["signup_date"] = subs["signup_date"].where(subs["signup_date"].notna() & (subs["signup_date"] != ""), None)
    subs["cancellation_reason"] = subs["cancellation_reason"].where(
        subs["cancellation_reason"].notna() & (subs["cancellation_reason"] != ""), None
    )
    sub_cols = [
        "subscriber_id", "name", "phone", "city", "plan_id", "contract",
        "tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay",
        "signup_date", "cancellation_reason", "retention_offer_declined", "churned",
    ]
    subs[sub_cols].to_sql("subscribers", con, if_exists="append", index=False)

    # 3. agents
    agents = pd.read_csv("data/agents.csv")
    agents.to_sql("agents", con, if_exists="append", index=False)

    # 4. tickets
    tickets = pd.read_csv("data/clean/tickets.csv")
    tickets["resolution_hours"] = tickets["resolution_hours"].where(tickets["resolution_hours"].notna(), None)
    tickets.to_sql("tickets", con, if_exists="append", index=False)

    # 5. monthly_usage
    usage = pd.read_csv("data/clean/monthly_usage.csv")
    usage.to_sql("monthly_usage", con, if_exists="append", index=False)

    con.commit()

    tables = ["plans", "subscribers", "agents", "tickets", "monthly_usage"]
    counts = []
    for tbl in tables:
        n = con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
        counts.append({"table": tbl, "rows": n})
    con.close()
    return pd.DataFrame(counts)


def run_constraint_tests():
    con = get_connection()
    existing_phone = con.execute("SELECT phone FROM subscribers LIMIT 1").fetchone()[0]

    tests = []

    def try_insert(name, sql, params):
        raised = False
        msg = ""
        try:
            con.execute(sql, params)
        except sqlite3.IntegrityError as exc:
            raised = True
            msg = str(exc)
        finally:
            con.rollback()
        tests.append({"test": name, "raised": raised, "message": msg})

    sub_sql = """
        INSERT INTO subscribers (
            subscriber_id, name, phone, city, plan_id, contract,
            tenure_months, monthly_charges_inr, support_calls_30d, autopay,
            signup_date, cancellation_reason, retention_offer_declined, churned
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """

    try_insert(
        "fk_unknown_plan",
        sub_sql,
        ("S9991", "Test User", "9000000001", "Delhi", "P99", "month-to-month", 12, 500, 0, 1, "2025-10-01", None, 0, 0),
    )
    try_insert(
        "pk_duplicate",
        sub_sql,
        ("S0001", "Test User", "9000000002", "Delhi", "P01", "month-to-month", 12, 500, 0, 1, "2025-10-01", None, 0, 0),
    )
    try_insert(
        "unique_phone",
        sub_sql,
        ("S9992", "Test User", existing_phone, "Delhi", "P01", "month-to-month", 12, 500, 0, 1, "2025-10-01", None, 0, 0),
    )
    try_insert(
        "not_null_name",
        sub_sql,
        ("S9993", None, "9000000003", "Delhi", "P01", "month-to-month", 12, 500, 0, 1, "2025-10-01", None, 0, 0),
    )
    try_insert(
        "fk_unknown_subscriber",
        """
        INSERT INTO tickets (
            ticket_id, subscriber_id, created_at, category, channel,
            priority, city, agent_id, resolution_hours, text
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        ("T9999", "S9999", "2026-10-01T10:00:00", "billing", "app", "Low", "Delhi", "A01", 10.0, "Test"),
    )

    # 6. defaults test (insert without country and support_calls_30d, read back, rollback)
    con.execute(
        """
        INSERT INTO subscribers (
            subscriber_id, name, phone, city, plan_id, contract,
            tenure_months, monthly_charges_inr, autopay,
            signup_date, cancellation_reason, retention_offer_declined, churned
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        ("S9994", "Default Test", "9000000004", "Delhi", "P01", "month-to-month", 12, 500, 1, "2025-10-01", None, 0, 0),
    )
    country, calls = con.execute(
        "SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id = 'S9994'"
    ).fetchone()
    con.rollback()
    tests.append({"test": "defaults", "raised": False, "message": f"country={country};support_calls_30d={calls}"})

    con.close()
    return pd.DataFrame(tests)


def main():
    os.makedirs("outputs", exist_ok=True)
    counts_df = load_database()
    counts_df.to_csv("outputs/db_counts.csv", index=False)

    tests_df = run_constraint_tests()
    tests_df.to_csv("outputs/constraint_tests.csv", index=False)

    print("Database counts:\n", counts_df.to_string(index=False))
    print("\nConstraint tests:\n", tests_df.to_string(index=False))


if __name__ == "__main__":
    main()

