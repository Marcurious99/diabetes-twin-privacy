# SPDX-FileCopyrightText: 2026 Szigeti Mark Bence
# SPDX-License-Identifier: Apache-2.0
"""Policy engine at the input boundary: decides which fields may reach the model.

The decision records field NAMES and CATEGORIES only, never values, so it can go into a
public receipt.
"""

import re
import unicodedata
from dataclasses import dataclass, field

from .schema import FIELDS, PROHIBITED_ROLES

TIERS: dict[str, tuple[str, ...]] = {
    "minimal": ("age", "sex", "diabetes_type", "insulin_regimen", "cgm_use"),
    "standard": ("age", "sex", "diabetes_type", "insulin_regimen", "cgm_use",
                 "years_since_diagnosis", "activity", "sleep_hours", "diet_adherence", "confidence"),
    "expanded": ("age", "sex", "diabetes_type", "insulin_regimen", "cgm_use",
                 "years_since_diagnosis", "activity", "sleep_hours", "diet_adherence", "confidence",
                 "hypo_frequency", "hospital_admissions", "comorbidity"),
}

# Invariant checked at import time: no tier may ever allow a prohibited field.
for _tier, _names in TIERS.items():
    _bad = [n for n in _names if FIELDS[n].role in PROHIBITED_ROLES]
    assert not _bad, f"tier {_tier} allows prohibited fields {_bad}"


class PolicyViolation(Exception):
    pass


@dataclass
class PolicyDecision:
    tier: str
    allowed: dict  # field -> value; stays in memory, never written to a receipt
    accepted: list[str] = field(default_factory=list)
    rejected: list[dict] = field(default_factory=list)  # {"field", "category", "reason"}
    checks: list[str] = field(default_factory=list)

    def public(self) -> dict:
        return {
            "tier": self.tier,
            "accepted_fields": sorted(self.accepted),
            "accepted_categories": sorted({FIELDS[f].category for f in self.accepted}),
            "rejected": sorted(self.rejected, key=lambda r: r["field"]),
            "checks": self.checks,
        }


class PolicyEngine:
    def __init__(self, tier: str = "standard", strict: bool = False):
        if tier not in TIERS:
            raise ValueError(f"Unknown tier {tier!r}; choose from {sorted(TIERS)}")
        self.tier, self.strict, self.allowlist = tier, strict, set(TIERS[tier])

    def describe(self) -> dict:
        return {"tier": self.tier, "allowlist": sorted(self.allowlist), "strict": self.strict}

    def apply(self, record: dict) -> PolicyDecision:
        d = PolicyDecision(tier=self.tier, allowed={})
        for name, value in record.items():
            spec = FIELDS.get(name)
            if spec is None:
                d.rejected.append({"field": name, "category": "unknown", "reason": "unknown_field"})
            elif spec.role in PROHIBITED_ROLES:
                d.rejected.append({"field": name, "category": spec.category, "reason": f"prohibited_{spec.role}"})
            elif name not in self.allowlist:
                d.rejected.append({"field": name, "category": spec.category, "reason": "not_in_tier"})
            elif spec.values and value not in spec.values:
                d.rejected.append({"field": name, "category": spec.category, "reason": "invalid_value"})
            else:
                d.allowed[name] = value
                d.accepted.append(name)
        d.checks = ["schema_known_fields", "prohibited_roles_blocked", "tier_allowlist", "categorical_values"]
        hard = [r for r in d.rejected if r["reason"] in ("prohibited_identifier", "prohibited_free_text",
                                                        "unknown_field", "invalid_value")]
        if self.strict and hard:
            raise PolicyViolation(f"input rejected: {[(r['field'], r['reason']) for r in hard]}")
        return d


def _tokens(text: str) -> list[str]:
    """Case- and accent-folded alphanumeric tokens ("Dóra 2014-03-12" -> dora, 2014, 03, 12)."""
    folded = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode().lower()
    return re.findall(r"[a-z0-9]+", folded)


def assert_prompt_clean(prompt: str, record: dict, decision: PolicyDecision) -> None:
    """Defense in depth: scan the built prompt for traces of prohibited fields.

    The PRIMARY guarantee is the allowlist: the prompt is built only from
    ``decision.allowed``. This scan is a second, independent check that fails closed if
    a bug ever lets a prohibited value through, including in reformatted form:

    * identifiers: any token of 4+ characters (a name part, a postcode, a year of birth)
      appearing as a whole token in the prompt, after case and accent folding, so
      "Dora", "DÓRA" and "12.03.2014" all match "Dóra" and "2014-03-12";
    * free text: any run of 3 consecutive tokens from the text.

    It cannot detect paraphrase or meaning ("a girl from the capital"), which is why
    the allowlist, not this scan, is the guarantee. Short tokens are skipped on purpose
    to avoid false alarms on ordinary words and numbers.
    """
    prompt_tokens = _tokens(prompt)
    prompt_set = set(prompt_tokens)
    prompt_trigrams = set(zip(prompt_tokens, prompt_tokens[1:], prompt_tokens[2:]))
    for name, value in record.items():
        spec = FIELDS.get(name)
        if spec is None or spec.role not in PROHIBITED_ROLES or value is None:
            continue
        toks = _tokens(value)
        if spec.role == "identifier":
            hits = [t for t in toks if len(t) >= 4 and t in prompt_set]
        else:
            hits = [" ".join(g) for g in zip(toks, toks[1:], toks[2:]) if g in prompt_trigrams]
        if hits:
            raise PolicyViolation(f"trace of prohibited field {name!r} found in model prompt")
    decision.checks.append("prompt_boundary_scan")
