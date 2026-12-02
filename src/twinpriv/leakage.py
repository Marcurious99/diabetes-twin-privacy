# SPDX-FileCopyrightText: 2026 Szigeti Mark Bence
# SPDX-License-Identifier: Apache-2.0
"""Attribute-inference adversary and leakage metrics.

Threat model: an adversary who sees one or more releases of a person's twin (answers,
explanations or domain scores) and knows the synthetic population the twin was built
for, and wants to learn a sensitive attribute (hypoglycaemia frequency, hospital
admissions, comorbidity).

The adversary is a calibrated naive-Bayes classifier over release features. Its
accuracy on held-out personas lower-bounds the posterior Bayes vulnerability; with the
prior Bayes vulnerability (best guess without the release) this gives multiplicative
and min-entropy leakage. Per person, pointwise leakage is log2(posterior/prior) of the
person's TRUE value; it is what the person-held ledger accumulates over releases.
"""

import math
import random
from collections import Counter, defaultdict
from statistics import mean

TEMPERATURES = (1, 2, 4, 8, 16, 32, 64, math.inf)  # inf = ignore the release, guess from the prior


class Attacker:
    """Naive Bayes over release features, with a temperature per number of releases seen.

    Releases of one person are not independent given one attribute (they share the
    person's other fields), so plain naive Bayes is over-confident and gets worse as
    releases are combined. Calibrating the temperature separately for k = 1..K releases
    on held-out personas fixes this; ``inf`` lets the attacker fall back to the prior.
    """

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.temperatures: dict[int, float] = {1: 1.0}
        self.prior: dict = {}
        self.values: list = []
        self._counts: dict = {}
        self._n: Counter = Counter()

    def _fit_counts(self, people: list[list[set]], labels: list) -> None:
        flat = [(f, y) for rels, y in zip(people, labels) for f in rels]
        # Every value seen anywhere in the data keeps a (smoothed) place, so a value that
        # is rare or absent in one split never breaks the posterior.
        self._n = Counter({v: 0 for v in self.values})
        self._n.update(y for _, y in flat)
        counts = Counter(labels)
        self.prior = {v: (counts[v] + self.alpha) / (len(labels) + self.alpha * len(self.values))
                      for v in self.values}
        self._counts = defaultdict(Counter)
        for feats, y in flat:
            self._counts[y].update(feats)

    def fit(self, people: list[list[set]], labels: list, seed: int = 0) -> "Attacker":
        """``people[i]`` is the list of releases of person i (one or more)."""
        self.values = sorted(set(labels), key=str)
        idx = list(range(len(labels)))
        random.Random(seed).shuffle(idx)
        cut = int(0.8 * len(idx))
        tr, va = idx[:cut], idx[cut:]
        self._fit_counts([people[i] for i in tr], [labels[i] for i in tr])
        k_max = min(len(p) for p in people)
        for k in range(1, k_max + 1):
            lls = [(self.loglik_sum(people[i][:k]), labels[i]) for i in va]
            best = min((-mean(math.log(max(1e-12, self.posterior_from(ll, k, t)[y])) for ll, y in lls), t)
                       for t in TEMPERATURES)
            self.temperatures[k] = best[1]
        self._fit_counts(people, labels)
        return self

    def temperature(self, k: int) -> float:
        return self.temperatures[min(max(k, 1), max(self.temperatures))]

    def loglik(self, feats: set) -> dict:
        """Untempered log P(release | value), from the features present in the release."""
        return {v: sum(math.log((self._counts[v][f] + self.alpha) / (n + 2 * self.alpha)) for f in feats)
                for v, n in self._n.items()}

    def loglik_sum(self, releases: list[set]) -> dict:
        total = {v: 0.0 for v in self._n}
        for feats in releases:
            for v, ll in self.loglik(feats).items():
                total[v] += ll
        return total

    def posterior_from(self, loglik_sum: dict, k: int, t: float | None = None) -> dict:
        t = self.temperature(k) if t is None else t
        logp = {v: math.log(p) + (0.0 if k == 0 or math.isinf(t) else loglik_sum.get(v, 0.0) / t)
                for v, p in self.prior.items()}
        m = max(logp.values())
        z = sum(math.exp(x - m) for x in logp.values())
        return {v: math.exp(x - m) / z for v, x in logp.items()}

    def posterior(self, releases: list[set]) -> dict:
        return self.posterior_from(self.loglik_sum(releases), len(releases))


def evaluate(attacker: Attacker, releases_per_person: list[list[set]], labels: list) -> dict:
    """Leakage of an attacker that sees all given releases of each person."""
    prior_v = max(attacker.prior.values())
    hits, pointwise, post_true = 0, [], []
    for rels, y in zip(releases_per_person, labels):
        post = attacker.posterior(rels)
        hits += max(post, key=post.get) == y
        p = post.get(y, 1e-12)
        post_true.append(p)
        pointwise.append(math.log2(max(p, 1e-12) / attacker.prior.get(y, 1e-12)))
    accuracy = hits / len(labels)
    # A rational adversary never does worse than guessing the most common value, so the
    # posterior Bayes vulnerability is at least the prior one.
    post_v = max(accuracy, prior_v)
    pointwise.sort()
    return {
        "prior_vulnerability": round(prior_v, 4),
        "attacker_accuracy": round(accuracy, 4),
        "posterior_vulnerability": round(post_v, 4),
        "multiplicative_leakage": round(post_v / prior_v, 4),
        "min_entropy_leakage_bits": round(math.log2(max(post_v, 1e-12) / prior_v), 4),
        "pointwise_bits_mean": round(mean(pointwise), 4),
        "pointwise_bits_p95": round(pointwise[int(0.95 * (len(pointwise) - 1))], 4),
        "posterior_true_mean": round(mean(post_true), 4),
        "attacker_temperature": t if math.isfinite(t := attacker.temperature(len(releases_per_person[0]))) else "inf",
    }
