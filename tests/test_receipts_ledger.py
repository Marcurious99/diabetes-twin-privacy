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
    cfg = default_config("standard", "scores", budget_bits=0.75)
    return cfg, calibrate(cfg, n=150, k_max=5)


def _run(tmp_path, setup, runs=3, index=7, name="ledger.jsonl"):
    cfg, cal = setup
    ledger = Ledger(str(tmp_path / name))
    person = generate_persona(index, seed=0)
    for i in range(runs):
        governed_run(person.record, "pseudo-1", cfg, cal, ledger, seed=i)
    return ledger, person


def test_receipts_contain_no_personal_values(tmp_path, setup):
    ledger, person = _run(tmp_path, setup)
    text = json.dumps(ledger.receipts())
    for name in ("name", "birth_date", "postcode", "notes", *SENSITIVE_FIELDS):
        assert f'"{person.record[name]}"' not in text, name


def test_public_decisions_do_not_depend_on_the_person(tmp_path, setup):
    """Released/refused and the leakage block must be identical for any two people."""
    public = lambda led: [(r["event"], r["released"], r["leakage"]) for r in led.receipts()]  # noqa: E731
    a, _ = _run(tmp_path, setup, runs=5, index=7, name="a.jsonl")
    for other in (8, 21, 40):
        b, _ = _run(tmp_path, setup, runs=5, index=other, name=f"b{other}.jsonl")
        assert public(a) == public(b)


def test_bound_is_monotone_and_limit_respects_budget(setup):
    _, cal = setup
    for per_k in cal.bounds.values():
        values = [per_k[k] for k in sorted(per_k)]
        assert values == sorted(values)
    limit = cal.release_limit(0.75)
    assert all(cal.bounds[a][k] <= 0.75 for a in cal.bounds for k in range(1, limit + 1))


def test_runs_over_limit_never_contact_the_model(tmp_path, setup):
    cfg, cal = setup

    class Counting(type(cfg.backend)):
        calls = 0

        def complete(self, *args, **kwargs):
            Counting.calls += 1
            return super().complete(*args, **kwargs)

    counted = type(cfg)(cfg.policy, cfg.instrument, Counting(), cfg.mode, 0.75)
    ledger = Ledger(str(tmp_path / "limit.jsonl"))
    person = generate_persona(3, seed=0)
    limit = cal.release_limit(0.75)
    for i in range(limit + 2):
        governed_run(person.record, "pseudo-1", counted, cal, ledger, seed=i)
    assert Counting.calls == limit * len(cfg.instrument.items)
    assert [r["event"] for r in ledger.receipts()][limit:] == ["refused_limit", "refused_limit"]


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

    cfg, cal = setup
    ledger, person = _run(tmp_path, setup, runs=1)
    ledger.append(make_receipt(subject_ref="pseudo-1", config="-", policy={}, recipient={}, output={},
                               leakage={}, released=False, event="withdrawal", prev_hash=ledger.last_hash))
    receipt, release = governed_run(person.record, "pseudo-1", cfg, cal, ledger, seed=5)
    assert release is None and receipt["event"] == "refused_withdrawn"
