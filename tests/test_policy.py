# SPDX-FileCopyrightText: 2026 Szigeti Mark Bence
# SPDX-License-Identifier: Apache-2.0
import pytest

from twinpriv.backends import parse_profile
from twinpriv.personas import generate_population
from twinpriv.policy import TIERS, PolicyEngine, PolicyViolation, assert_prompt_clean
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


def _scan(prompt, **record):
    d = PolicyEngine("minimal").apply(record)
    assert_prompt_clean(prompt, record, d)


@pytest.mark.parametrize("prompt", [
    "Profile: DORA, born 12.03.2014",       # reformatted date, case and accent folded
    "Name: dora",                            # partial name
    "Lives near 1053",                       # postcode
    "Note: reports daily hypos at school",   # three consecutive words of the free text
])
def test_prompt_scan_catches_reformatted_traces(prompt):
    with pytest.raises(PolicyViolation):
        _scan(prompt, name="Dóra Kiss", birth_date="2014-03-12", postcode="1053",
              notes="Synthetic note: reports daily hypos.")


def test_prompt_scan_ignores_ordinary_overlap():
    # "weekly" and "daily" are also legitimate field values; single words of the
    # free text must not trigger the scan.
    _scan("Physical activity: weekly\nHypoglycaemia: daily", notes="reports weekly hypos, daily stress")
