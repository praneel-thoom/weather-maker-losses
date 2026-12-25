"""Polite, retrying client for Kalshi's public market-data API (no key needed)."""
import random
import threading
import time

import requests

BASE = "https://api.elections.kalshi.com/trade-api/v2"


class Client:
    def __init__(self, rate: float = 8.0):
        self.gap, self.lock, self.next = 1 / rate, threading.Lock(), 0.0
        self.local = threading.local()
        self.throttled = 0

    def get(self, path: str, **params) -> dict:
        if not hasattr(self.local, "s"):
            self.local.s = requests.Session()
        params = {k: v for k, v in params.items() if v not in (None, "")}
        for attempt in range(500):
            with self.lock:
                at = max(time.monotonic(), self.next)
                self.next = at + self.gap
            time.sleep(max(0, at - time.monotonic()))
            try:
                r = self.local.s.get(f"{BASE}/{path}", params=params, timeout=60)
            except requests.RequestException:
                time.sleep(min(30, 2 ** min(attempt, 5)))
                continue
            if r.status_code == 200:
                return r.json()
            if r.status_code == 429:
                # Budget is 600 units, refilled at 200 per second. Every thread waits
                # until the refill covers this request.
                self.throttled += 1
                cost = float(r.headers.get("x-ratelimit-cost") or 100)
                left = float(r.headers.get("x-ratelimit-remaining") or 0)
                wait = max(0, cost - left) / 200 + random.uniform(0.3, 1.0)
                with self.lock:
                    self.next = max(self.next, time.monotonic() + wait)
            elif r.status_code >= 500:
                time.sleep(min(30, 2 ** min(attempt, 5)))
            else:
                r.raise_for_status()
        raise RuntimeError(f"gave up on {path} {params}")

    def pages(self, path: str, key: str, **params):
        cursor = ""
        while True:
            d = self.get(path, cursor=cursor, **params)
            rows = d.get(key) or []
            yield from rows
            cursor = d.get("cursor")
            if not cursor or not rows:
                return
