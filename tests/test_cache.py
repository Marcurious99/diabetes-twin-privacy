# SPDX-FileCopyrightText: 2026 Szigeti Mark Bence
# SPDX-License-Identifier: Apache-2.0
import pytest

from twinpriv.backends import CachedBackend, CallLimitReached, MockBackend
from twinpriv.experiment import sweep


def test_cache_reuses_outputs_and_survives_reload(tmp_path):
    b = CachedBackend(MockBackend(), str(tmp_path))
    first = b.complete("PROFILE START\nPROFILE END", "Item (domain: worry): x", seed=1)
    assert b.new_calls == 1
    again = CachedBackend(MockBackend(), str(tmp_path))
    assert again.complete("PROFILE START\nPROFILE END", "Item (domain: worry): x", seed=1) == first
    assert again.new_calls == 0 and again.cache_hits == 1


def test_call_cap_stops_new_calls_but_not_cached_ones(tmp_path):
    b = CachedBackend(MockBackend(), str(tmp_path), max_calls=2)
    b.complete("s", "u1")
    b.complete("s", "u2")
    b.complete("s", "u1")  # cached: free
    with pytest.raises(CallLimitReached):
        b.complete("s", "u3")


def test_dry_run_calls_nothing_and_writes_nothing(tmp_path):
    class Exploding(MockBackend):
        def complete(self, *a, **k):
            raise AssertionError("model must not be called in a dry run")

    b = CachedBackend(Exploding(), str(tmp_path), dry_run=True)
    sweep(n_train=10, n_test=6, k_max=1, tiers=("standard",), modes=("scores",), backend=b)
    assert b.new_calls == (10 + 6) * 12 and not list(tmp_path.iterdir())


def test_parallel_sweep_matches_sequential():
    kw = dict(n_train=40, n_test=20, k_max=2, seed=2, tiers=("expanded",), modes=("full",))
    strip = lambda rs: [{k: v for k, v in r.items() if k != "sec_per_run"} for r in rs]  # noqa: E731
    assert strip(sweep(**kw)["rows"]) == strip(sweep(**kw, workers=8)["rows"])
