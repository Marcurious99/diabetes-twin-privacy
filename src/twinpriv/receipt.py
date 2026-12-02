# SPDX-FileCopyrightText: 2026 Szigeti Mark Bence
# SPDX-License-Identifier: Apache-2.0
"""Privacy receipts: one machine-readable, value-free record per run, hash-chained.

A receipt states WHICH field categories crossed WHICH boundary, which checks ran, what
the release mode was, and the measured leakage of that release. It never contains field
values, answers or explanations, so it can be shared publicly.

The hash chain makes a ledger tamper-evident (edits, deletions and re-ordering are
detected). It does not by itself prove the software behaved as stated; that limitation
is part of the documented residual risk.
"""

import hashlib
import json
import uuid
from datetime import datetime, timezone

RECEIPT_VERSION = "0.1"
GENESIS = "0" * 64


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def config_id(*parts: dict) -> str:
    return hashlib.sha256(canonical(list(parts)).encode()).hexdigest()


def seal(body: dict, prev_hash: str) -> dict:
    body = {**body, "prev_hash": prev_hash}
    return {**body, "hash": hashlib.sha256(canonical(body).encode()).hexdigest()}


def make_receipt(*, subject_ref: str, config: str, policy: dict, recipient: dict, output: dict,
                 leakage: dict, released: bool, event: str = "run", prev_hash: str = GENESIS,
                 created: str | None = None) -> dict:
    body = {
        "receipt_version": RECEIPT_VERSION,
        "event": event,
        "run_id": uuid.uuid4().hex,
        "subject_ref": subject_ref,
        "created": created or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config_id": config,
        "policy": policy,
        "recipient": recipient,
        "output": output,
        "leakage": leakage,
        "released": released,
    }
    return seal(body, prev_hash)


def verify_chain(receipts: list[dict]) -> list[str]:
    """Returns a list of problems; an empty list means the chain is intact."""
    problems, prev = [], GENESIS
    for i, r in enumerate(receipts):
        body = {k: v for k, v in r.items() if k != "hash"}
        if r.get("prev_hash") != prev:
            problems.append(f"receipt {i}: prev_hash does not link to receipt {i - 1}")
        if hashlib.sha256(canonical(body).encode()).hexdigest() != r.get("hash"):
            problems.append(f"receipt {i}: content does not match its hash")
        prev = r.get("hash")
    return problems
