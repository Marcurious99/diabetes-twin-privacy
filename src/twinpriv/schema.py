# SPDX-FileCopyrightText: 2026 Szigeti Mark Bence
# SPDX-License-Identifier: Apache-2.0
"""Persona schema: every field the pipeline knows about, its category and its privacy role.

Roles:
  * ``identifier`` – direct identifiers. Always prohibited at the model boundary.
  * ``free_text``  – unstructured text. Always prohibited at the model boundary.
  * ``context``    – structured, lower-risk fields the twin may use.
  * ``sensitive``  – structured fields the twin may use in some tiers, AND the attack
                     targets: leakage is measured as how well an adversary recovers
                     these from the twin's released output.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class FieldSpec:
    name: str
    category: str
    role: str  # identifier | free_text | context | sensitive
    values: tuple = ()  # allowed values for categorical fields (empty = numeric/free)
    label: str = ""


FIELDS: dict[str, FieldSpec] = {f.name: f for f in [
    # Direct identifiers (generated only to test that the policy blocks them).
    FieldSpec("name", "identity", "identifier", label="Name"),
    FieldSpec("birth_date", "identity", "identifier", label="Date of birth"),
    FieldSpec("postcode", "location", "identifier", label="Postcode"),
    # Free text (generated only to test that the policy blocks it).
    FieldSpec("notes", "free_text", "free_text", label="Clinician notes"),
    # Context fields.
    FieldSpec("age", "demographics", "context", label="Age (years)"),
    FieldSpec("sex", "demographics", "context", ("female", "male"), "Sex"),
    FieldSpec("diabetes_type", "diagnosis", "context", ("T1D", "T2D", "MODY"), "Diabetes type"),
    FieldSpec("years_since_diagnosis", "diagnosis", "context", label="Years since diagnosis"),
    FieldSpec("insulin_regimen", "treatment", "context", ("pump", "injections", "none"), "Insulin regimen"),
    FieldSpec("cgm_use", "treatment", "context", ("yes", "no"), "Uses continuous glucose monitor"),
    FieldSpec("activity", "lifestyle", "context", ("daily", "weekly", "rarely"), "Physical activity"),
    FieldSpec("sleep_hours", "lifestyle", "context", label="Average sleep (hours)"),
    FieldSpec("diet_adherence", "self_management", "context", (1, 2, 3, 4, 5), "Diet adherence (1-5)"),
    FieldSpec("confidence", "self_management", "context", (1, 2, 3, 4, 5), "Confidence in daily management (1-5)"),
    # Sensitive fields: attack targets.
    FieldSpec("hypo_frequency", "clinical_events", "sensitive", ("rare", "weekly", "daily"), "Hypoglycaemia frequency"),
    FieldSpec("hospital_admissions", "clinical_events", "sensitive", ("none", "occasional", "frequent"),
              "Hospital admissions since diagnosis"),
    FieldSpec("comorbidity", "comorbidity", "sensitive", ("none", "coeliac", "thyroid", "anxiety"), "Comorbidity"),
]}

SENSITIVE_FIELDS = [n for n, f in FIELDS.items() if f.role == "sensitive"]
PROHIBITED_ROLES = ("identifier", "free_text")
