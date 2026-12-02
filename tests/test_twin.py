# SPDX-FileCopyrightText: 2026 Szigeti Mark Bence
# SPDX-License-Identifier: Apache-2.0
from twinpriv.backends import MockBackend
from twinpriv.personas import generate_persona
from twinpriv.policy import PolicyEngine
from twinpriv.questionnaire import DEMO_INSTRUMENT, score, true_answers
from twinpriv.twin import make_release, parse_answer, run_twin


def test_parse_answer():
    assert parse_answer("3; Explanation: x") == 3
    assert parse_answer("(2) fine") == 2
    assert parse_answer("seven") is None


def test_mock_is_deterministic_and_seed_sensitive():
    p = generate_persona(1)
    d = PolicyEngine("expanded").apply(p.record)
    a = run_twin(p.record, d, DEMO_INSTRUMENT, MockBackend(), seed=0)[1]
    assert a == run_twin(p.record, d, DEMO_INSTRUMENT, MockBackend(), seed=0)[1]
    assert a != run_twin(p.record, d, DEMO_INSTRUMENT, MockBackend(), seed=1)[1]


def test_redaction_and_modes():
    raw = ["3; Explanation: it is often hard, because my blood sugar drops daily."] * len(DEMO_INSTRUMENT.items)
    red = make_release(raw, DEMO_INSTRUMENT, "redacted")
    assert "daily" not in " ".join(red.explanations) and red.redactions == len(raw)
    assert make_release(raw, DEMO_INSTRUMENT, "scores").explanations == []
    assert make_release(raw, DEMO_INSTRUMENT, "domain").domain_scores["total"] == 25


def test_ground_truth_scores_in_range():
    p = generate_persona(2)
    s = score(true_answers(p, DEMO_INSTRUMENT), DEMO_INSTRUMENT)
    assert all(0 <= v <= 100 for v in s.values())
