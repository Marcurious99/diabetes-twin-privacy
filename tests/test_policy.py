# SPDX-FileCopyrightText: 2026 Szigeti Mark Bence
# SPDX-License-Identifier: Apache-2.0
import pytest

from twinpriv.backends import parse_profile
from twinpriv.personas import generate_population
from twinpriv.policy import TIERS, PolicyEngine, PolicyViolation
from twinpriv.schema import FIELDS, PROHIBITED_ROLES
from twinpriv.twin import build_system_prompt

PEOPLE = generate_population(50, seed=3)


@pytest.mark.parametrize("tier", list(TIERS))
def test_prohibited_fields_never_reach_prompt(tier):
    engine = PolicyEngine(tier)
    for p in PEOPLE:
        d = engine.apply(p.record)
        prompt = build_system_prompt(d)
        for name, spec in FIELDS.items():
            if spec.role in PROHIBITED_ROLES:
                assert name not in d.allowed
                assert str(p.record[name]) not in prompt
        assert set(parse_profile(prompt)) == set(d.allowed) <= set(TIERS[tier])


def test_unknown_and_invalid_fields_rejected():
    d = PolicyEngine("expanded").apply({"age": 12, "comorbidity": "cancer", "favourite_food": "pizza"})
    reasons = {r["field"]: r["reason"] for r in d.rejected}
    assert reasons == {"comorbidity": "invalid_value", "favourite_food": "unknown_field"}
    assert d.allowed == {"age": 12}


def test_strict_mode_rejects_the_whole_input():
    with pytest.raises(PolicyViolation):
        PolicyEngine("minimal", strict=True).apply(PEOPLE[0].record)


def test_public_decision_has_no_values():
    p = PEOPLE[0]
    public = repr(PolicyEngine("expanded").apply(p.record).public())
    for name in ("name", "birth_date", "postcode", "notes"):
        assert str(p.record[name]) not in public
