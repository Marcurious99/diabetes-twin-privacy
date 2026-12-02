# SPDX-FileCopyrightText: 2026 Szigeti Mark Bence
# SPDX-License-Identifier: Apache-2.0
"""Person-held ledger: a local JSONL file that belongs to the person the twin describes.

Each entry has a PUBLIC part (the value-free receipt) and a PRIVATE part (the attacker's
log-likelihoods for this release). The private part never leaves the person's device;
with it, the person can compute how much an adversary who saw ALL past releases could
learn about each sensitive attribute. (The release DECISION uses a population bound
instead, so that the public receipts reveal nothing about the person; see pipeline.py.)
"""

import json
import math
import os
from collections import Counter

from .receipt import GENESIS, verify_chain


class Ledger:
    def __init__(self, path: str):
        self.path = path
        self.entries: list[dict] = []
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                self.entries = [json.loads(line) for line in f if line.strip()]

    # -- reading ---------------------------------------------------------------------
    def receipts(self) -> list[dict]:
        return [e["receipt"] for e in self.entries]

    @property
    def last_hash(self) -> str:
        return self.entries[-1]["receipt"]["hash"] if self.entries else GENESIS

    @property
    def withdrawn(self) -> bool:
        return any(r["event"] == "withdrawal" for r in self.receipts())

    def verify(self) -> list[str]:
        return verify_chain(self.receipts())

    @property
    def released_count(self) -> int:
        return sum(1 for r in self.receipts() if r["event"] == "run" and r["released"])

    def cumulative_loglik(self, attr: str) -> dict:
        """Sum of log-likelihoods of all RELEASED runs (withheld outputs leaked nothing)."""
        total: dict = {}
        for e in self.entries:
            if e["receipt"].get("released"):
                for v, ll in e.get("private", {}).get("loglik", {}).get(attr, {}).items():
                    total[v] = total.get(v, 0.0) + ll
        return total

    def summary(self, attackers: dict | None = None, true_values: dict | None = None) -> dict:
        rs = self.receipts()
        runs = [r for r in rs if r["event"] == "run"]
        rejected = Counter(x["reason"] for r in runs for x in r["policy"]["rejected"])
        out = {
            "runs": len(runs),
            "released": sum(r["released"] for r in runs),
            "refused_over_release_limit": sum(1 for r in rs if r["event"] == "refused_limit"),
            "refused_after_withdrawal": sum(1 for r in rs if r["event"] == "refused_withdrawn"),
            "rejected_field_attempts": dict(rejected),
            "distinct_configurations": len({r["config_id"] for r in runs}),
            "accepted_categories": sorted({c for r in runs for c in r["policy"]["accepted_categories"]}),
            "withdrawn": self.withdrawn,
            "chain_intact": not self.verify(),
        }
        if attackers and true_values:
            out["cumulative_pointwise_bits"] = {
                a: round(cumulative_bits(att, self.cumulative_loglik(a), self.released_count, true_values[a]), 3)
                for a, att in attackers.items()}
        return out

    # -- writing ---------------------------------------------------------------------
    def append(self, receipt: dict, private: dict | None = None) -> None:
        self.entries.append({"receipt": receipt, "private": private or {}})
        new = not os.path.exists(self.path)
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(self.entries[-1], ensure_ascii=False) + "\n")
        if new:
            os.chmod(self.path, 0o600)

    def export_public(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            for r in self.receipts():
                f.write(json.dumps(r, ensure_ascii=False) + "\n")


def cumulative_bits(attacker, loglik: dict, k: int, true_value) -> float:
    """log2(posterior/prior) of the true value for an adversary who saw all k releases."""
    post = attacker.posterior_from(loglik, k)
    return math.log2(max(post.get(true_value, 1e-12), 1e-12) / attacker.prior.get(true_value, 1e-12))
