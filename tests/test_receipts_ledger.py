# SPDX-FileCopyrightText: 2026 Szigeti Mark Bence
# SPDX-License-Identifier: Apache-2.0
import json

import pytest

from twinpriv.ledger import Ledger
from twinpriv.personas import generate_persona
from twinpriv.pipeline import calibrate, default_config, governed_run
from twinpriv.receipt import verify_chain
from twinpriv.schema import SENSITIVE_FIELDS


@pytest.fixture(scope="module")
def setup():
    cfg = default_config("standard", "scores", budget_bits=1.0)
    return cfg, calibrate(cfg, n=150)


def _run(tmp_path, setup, runs=3):
    cfg, attackers = setup
    ledger = Ledger(str(tmp_path / "ledger.jsonl"))
    person = generate_persona(7, seed=0)
    for i in range(runs):
        governed_run(person.record, "pseudo-1", cfg, attackers, ledger, seed=i)
    return ledger, person


def test_receipts_contain_no_personal_values(tmp_path, setup):
    ledger, person = _run(tmp_path, setup)
    text = json.dumps(ledger.receipts())
    for name in ("name", "birth_date", "postcode", "notes", *SENSITIVE_FIELDS):
        assert f'"{person.record[name]}"' not in text, name


def test_chain_verifies_and_detects_tampering(tmp_path, setup):
    ledger, _ = _run(tmp_path, setup)
    rs = ledger.receipts()
    assert verify_chain(rs) == []
    edited = [dict(r) for r in rs]
    edited[1]["released"] = not edited[1]["released"]
    assert verify_chain(edited)
    assert verify_chain([rs[0], rs[2]])  # deletion
    assert verify_chain([rs[1], rs[0], rs[2]])  # re-ordering


def test_ledger_reloads_from_disk(tmp_path, setup):
    ledger, _ = _run(tmp_path, setup)
    again = Ledger(ledger.path)
    assert again.receipts() == ledger.receipts() and not again.verify()


def test_withdrawal_blocks_new_runs(tmp_path, setup):
    from twinpriv.receipt import make_receipt

    cfg, attackers = setup
    ledger, person = _run(tmp_path, setup, runs=1)
    ledger.append(make_receipt(subject_ref="pseudo-1", config="-", policy={}, recipient={}, output={},
                               leakage={}, released=False, event="withdrawal", prev_hash=ledger.last_hash))
    receipt, release = governed_run(person.record, "pseudo-1", cfg, attackers, ledger, seed=5)
    assert release is None and receipt["event"] == "refused_withdrawn"


def test_budget_withholds_and_withheld_runs_do_not_count(tmp_path, setup):
    cfg, attackers = setup
    cfg.budget_bits = 0.0
    try:
        ledger, _ = _run(tmp_path, setup, runs=4)
    finally:
        cfg.budget_bits = 1.0
    bits = [e["private"]["cumulative_bits"] for e in ledger.entries]
    for b, r in zip(bits, ledger.receipts()):
        assert r["released"] == all(x <= 0.0 for x in b.values())
    assert ledger.released_count == sum(r["released"] for r in ledger.receipts())
