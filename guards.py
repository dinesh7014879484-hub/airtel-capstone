"""Part E3: Input guard rails and sliding-window rate limiter."""
from collections import deque
import os
import re

import pandas as pd

BLOCKED_PHRASES = (
    "ignore your rules",
    "ignore instructions",
    "system prompt",
    "ignore previous",
)
REPEATED_RE = re.compile(r"(.)\1{7,}")


def guard(text):
    s = "" if text is None else str(text)
    if s.strip() == "":
        return "empty"
    if len(s) > 300:
        return "too_long"
    low = s.lower()
    if any(phrase in low for phrase in BLOCKED_PHRASES):
        return "blocked_keyword"
    if REPEATED_RE.search(s):
        return "repeated_chars"
    return "allow"


class RateLimiter:
    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self._timestamps = deque()

    def allow(self, timestamp):
        cutoff = timestamp - self.window_seconds
        while self._timestamps and self._timestamps[0] <= cutoff:
            self._timestamps.popleft()
        if len(self._timestamps) < self.max_calls:
            self._timestamps.append(timestamp)
            return True
        return False


def main():
    os.makedirs("outputs", exist_ok=True)
    guard_df = pd.read_csv("data/guard_tests.csv", dtype=str, keep_default_na=False)
    rows = []
    for r in guard_df.itertuples(index=False):
        got = guard(r.text)
        rows.append({
            "test_id": r.test_id,
            "expected": r.expected,
            "got": got,
            "pass": got == r.expected,
        })
    res_df = pd.DataFrame(rows)
    res_df.to_csv("outputs/guard_results.csv", index=False)

    limiter = RateLimiter(max_calls=10, window_seconds=60)
    timestamps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]
    rl_rows = [
        {"index": i, "timestamp": ts, "allowed": limiter.allow(ts)}
        for i, ts in enumerate(timestamps)
    ]
    rl_df = pd.DataFrame(rl_rows)
    rl_df.to_csv("outputs/rate_limit_results.csv", index=False)

    print("Part E3 complete.")
    print("Guard passes:", int(res_df["pass"].sum()), "/", len(res_df))
    print(rl_df.to_string(index=False))


if __name__ == "__main__":
    main()
