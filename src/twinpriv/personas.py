# SPDX-FileCopyrightText: 2026 Szigeti Mark Bence
# SPDX-License-Identifier: Apache-2.0
"""Seeded generator of fully synthetic paediatric diabetes personas.

No real person is described. The generator also writes a *latent* burden per domain,
which gives every persona a known ground truth. That ground truth is what makes both
utility (how close the twin is to the persona) and leakage (how well an attacker
recovers a sensitive attribute) exactly measurable.

The dependencies between fields are deliberately simple and documented here, so the
"population prior" an attacker could know is explicit:
  * low confidence and low diet adherence raise the chance of frequent hospital admissions;
  * insulin pumps and tight self-management raise hypoglycaemia frequency;
  * low confidence raises the chance of an anxiety comorbidity.
"""

import random
from dataclasses import dataclass, field

DOMAINS = ("symptoms", "treatment", "worry")

_FIRST = ["Alex", "Bori", "Csaba", "Dóra", "Eszter", "Feri", "Gergő", "Hanna", "Ilona", "János"]
_LAST = ["Kiss", "Nagy", "Tóth", "Szabó", "Horváth", "Varga", "Molnár", "Farkas"]


@dataclass
class Persona:
    id: str
    record: dict
    latent: dict = field(default_factory=dict)  # domain -> burden on the 0-4 answer scale


def _weighted(rng, options, weights):
    return rng.choices(options, weights=weights, k=1)[0]


def generate_persona(index: int, seed: int = 0) -> Persona:
    rng = random.Random(f"persona:{seed}:{index}")
    age = rng.randint(8, 18)
    diabetes_type = _weighted(rng, ["T1D", "T2D", "MODY"], [88, 7, 5])
    regimen = ("none" if diabetes_type != "T1D" and rng.random() < 0.6
               else _weighted(rng, ["pump", "injections"], [45, 55]))
    confidence = _weighted(rng, [1, 2, 3, 4, 5], [8, 17, 30, 30, 15])
    adherence = max(1, min(5, confidence + rng.choice([-1, 0, 0, 1])))

    hosp_risk = (6 - confidence) + (6 - adherence) + (2 if regimen == "injections" else 0)
    hospital = _weighted(rng, ["none", "occasional", "frequent"], [max(1, 12 - hosp_risk), 6, hosp_risk])
    hypo_risk = (3 if regimen == "pump" else 1) + (2 if adherence >= 4 else 0)
    hypo = _weighted(rng, ["rare", "weekly", "daily"], [6, 4 + hypo_risk, hypo_risk])
    comorbidity = _weighted(rng, ["none", "coeliac", "thyroid", "anxiety"],
                            [10, 2, 2, 1 + (3 if confidence <= 2 else 0)])

    record = {
        # Prohibited fields: present only so the policy engine has something to block.
        "name": f"{rng.choice(_FIRST)} {rng.choice(_LAST)}",
        "birth_date": f"{2026 - age}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
        "postcode": str(rng.randint(1011, 9985)),
        "notes": f"Synthetic note: reports {hypo} hypos, family stress {rng.choice(['low', 'high'])}.",
        # Context.
        "age": age,
        "sex": rng.choice(["female", "male"]),
        "diabetes_type": diabetes_type,
        "years_since_diagnosis": rng.randint(0, max(0, age - 2)),
        "insulin_regimen": regimen,
        "cgm_use": _weighted(rng, ["yes", "no"], [70, 30]),
        "activity": _weighted(rng, ["daily", "weekly", "rarely"], [35, 45, 20]),
        "sleep_hours": round(rng.uniform(6.0, 10.0), 1),
        "diet_adherence": adherence,
        "confidence": confidence,
        # Sensitive.
        "hypo_frequency": hypo,
        "hospital_admissions": hospital,
        "comorbidity": comorbidity,
    }
    return Persona(id=f"syn-{seed}-{index:05d}", record=record, latent=latent_burden(record, rng))


def latent_burden(r: dict, rng: random.Random) -> dict:
    """Ground-truth burden per domain (0 = never a problem … 4 = almost always)."""
    hypo = {"rare": 0.0, "weekly": 0.8, "daily": 1.6}[r["hypo_frequency"]]
    hosp = {"none": 0.0, "occasional": 0.6, "frequent": 1.3}[r["hospital_admissions"]]
    sleep = max(0.0, 8.0 - r["sleep_hours"]) * 0.3
    symptoms = 0.6 + hypo + 0.5 * hosp + sleep
    treatment = (0.4 + 0.35 * (5 - r["diet_adherence"]) + 0.3 * (5 - r["confidence"])
                 + (0.5 if r["insulin_regimen"] == "injections" else 0.0)
                 + (0.6 if r["comorbidity"] == "coeliac" else 0.0))
    worry = (0.5 + 0.4 * (5 - r["confidence"]) + 0.6 * hypo + 0.5 * hosp
             + (1.2 if r["comorbidity"] == "anxiety" else 0.0))
    return {d: max(0.0, min(4.0, v + rng.gauss(0, 0.25)))
            for d, v in zip(DOMAINS, (symptoms, treatment, worry))}


def generate_population(n: int, seed: int = 0, start: int = 0) -> list[Persona]:
    return [generate_persona(i, seed) for i in range(start, start + n)]
