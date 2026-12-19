"""Part A, Task 2: Ingest tickets from the paginated, rate-limited mock API."""
import json
import os
import time

import requests

from mock_api import MockTicketAPI


def fetch_all(api, per_page=50, sleep=time.sleep, headers=None):
    """Fetch all pages from the ticket API with retry, backoff, and auth handling."""
    if headers is None:
        token = os.environ.get("CARE_API_TOKEN", "demo-key")
        headers = {"Authorization": f"Bearer {token}"}

    rows = []
    api_calls = 0
    pages_with_data = 0
    rate_limited_429 = 0
    timeouts = 0
    simulated_wait_seconds = 0

    page = 1
    while True:
        consecutive_failures = 0
        while True:
            api_calls += 1
            try:
                resp = api.get(page=page, per_page=per_page, headers=headers)
            except requests.exceptions.Timeout as exc:
                timeouts += 1
                consecutive_failures += 1
                if consecutive_failures >= 5:
                    raise RuntimeError(f"Page {page} failed after 5 consecutive timeouts") from exc
                wait = 2 ** (consecutive_failures - 1)
                simulated_wait_seconds += wait
                sleep(wait)
                continue

            if resp.status_code in (400, 401):
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.json()}")

            if resp.status_code == 429:
                rate_limited_429 += 1
                consecutive_failures += 1
                if consecutive_failures >= 5:
                    raise RuntimeError(f"Page {page} failed after 5 consecutive 429 responses")
                retry_after = resp.headers.get("Retry-After")
                wait = int(retry_after) if retry_after is not None else 2 ** (consecutive_failures - 1)
                simulated_wait_seconds += wait
                sleep(wait)
                continue

            if not resp.ok:
                raise RuntimeError(f"Unexpected HTTP {resp.status_code}")

            batch = resp.json()
            break

        if not batch:
            break

        pages_with_data += 1
        rows.extend(batch)
        page += 1

    stats = {
        "raw_rows_fetched": len(rows),
        "api_calls": api_calls,
        "pages_with_data": pages_with_data,
        "rate_limited_429": rate_limited_429,
        "timeouts": timeouts,
        "simulated_wait_seconds": simulated_wait_seconds,
    }
    return rows, stats


def deduplicate_tickets(rows):
    """Drop repeated ticket_id values, keeping the first occurrence."""
    seen = set()
    unique = []
    for row in rows:
        tid = row["ticket_id"]
        if tid not in seen:
            seen.add(tid)
            unique.append(row)
    return unique


def check_auth_failure():
    """Verify 401 handling without retrying using a fresh MockTicketAPI."""
    auth_api = MockTicketAPI()
    status_seen = None
    try:
        fetch_all(auth_api, per_page=50, sleep=lambda s: None, headers={})
    except RuntimeError as exc:
        if "401" in str(exc):
            status_seen = 401
        else:
            raise
    retried = auth_api.calls > 1
    return status_seen, retried


def main():
    os.makedirs("outputs", exist_ok=True)
    api = MockTicketAPI()
    raw_rows, stats = fetch_all(api, per_page=50, sleep=lambda s: None)
    unique_rows = deduplicate_tickets(raw_rows)
    auth_status, auth_retried = check_auth_failure()

    report = {
        "raw_rows_fetched": stats["raw_rows_fetched"],
        "unique_tickets": len(unique_rows),
        "duplicates_removed": stats["raw_rows_fetched"] - len(unique_rows),
        "api_calls": stats["api_calls"],
        "pages_with_data": stats["pages_with_data"],
        "rate_limited_429": stats["rate_limited_429"],
        "timeouts": stats["timeouts"],
        "simulated_wait_seconds": stats["simulated_wait_seconds"],
        "auth_failure_status": auth_status,
        "auth_failure_retried": auth_retried,
    }
    with open("outputs/ingest_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("Wrote outputs/ingest_report.json:", report)


if __name__ == "__main__":
    main()

