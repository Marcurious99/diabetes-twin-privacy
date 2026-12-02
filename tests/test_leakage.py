# SPDX-FileCopyrightText: 2026 Szigeti Mark Bence
# SPDX-License-Identifier: Apache-2.0
import pytest

from twinpriv.experiment import sweep


@pytest.fixture(scope="module")
def rows():
    res = sweep(n_train=200, n_test=120, k_max=3, seed=1, modes=("full", "scores"))
    return {(r["tier"], r["mode"], r["attribute"], r["releases"]): r for r in res["rows"]}


def test_posterior_never_below_prior(rows):
    assert all(r["posterior_vulnerability"] >= r["prior_vulnerability"] for r in rows.values())


def test_more_input_fields_leak_more(rows):
    for a in ("hypo_frequency", "hospital_admissions"):
        assert rows[("expanded", "full", a, 1)]["multiplicative_leakage"] >                rows[("minimal", "full", a, 1)]["multiplicative_leakage"]


def test_free_text_leaks_more_than_scores(rows):
    a = "hospital_admissions"
    assert rows[("expanded", "full", a, 1)]["pointwise_bits_mean"] > rows[("expanded", "scores", a, 1)]["pointwise_bits_mean"]


def test_leakage_accumulates_over_releases(rows):
    # The naive-Bayes adversary is a lower bound; for some attributes it does not yet
    # aggregate releases well (documented in README, "Known limitations").
    a = "hypo_frequency"
    assert rows[("expanded", "scores", a, 3)]["pointwise_bits_mean"] > rows[("expanded", "scores", a, 1)]["pointwise_bits_mean"]


def test_minimisation_costs_utility(rows):
    assert rows[("minimal", "scores", "comorbidity", 1)]["utility_mae_total"] >            rows[("expanded", "scores", "comorbidity", 1)]["utility_mae_total"]


def test_sweep_is_reproducible():
    a = sweep(n_train=60, n_test=40, k_max=2, seed=4, tiers=("standard",), modes=("scores",))
    b = sweep(n_train=60, n_test=40, k_max=2, seed=4, tiers=("standard",), modes=("scores",))
    strip = lambda rs: [{k: v for k, v in r.items() if k != "sec_per_run"} for r in rs]  # noqa: E731
    assert strip(a["rows"]) == strip(b["rows"])
