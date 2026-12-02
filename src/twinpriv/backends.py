# SPDX-FileCopyrightText: 2026 Szigeti Mark Bence
# SPDX-License-Identifier: Apache-2.0
"""Model backends behind one boundary: ``complete(system, user, seed) -> str``.

* ``MockBackend``   – deterministic simulated twin; no network, no key. Used by the tests
                      and by the one-command reproduction.
* ``OllamaBackend`` – local open-weights model through an Ollama server (no paid license).
* ``OpenAIBackend`` – hosted model; optional, needs ``pip install twinpriv[openai]`` and a key.

Every backend sees ONLY the prompt the twin builds from policy-approved fields, so the
policy engine fully decides what the model can know.
"""

import hashlib
import json
import os
import random
import re
import threading
import time
import urllib.request

from .schema import FIELDS

PROFILE_START, PROFILE_END = "PROFILE START", "PROFILE END"
_BY_LABEL = {f.label: f.name for f in FIELDS.values() if f.label}


class Backend:
    name = "backend"
    recipient_class = "model"  # where data goes: "local-process", "local-model", "external-api"

    def complete(self, system: str, user: str, seed: int = 0) -> str:
        raise NotImplementedError

    def describe(self) -> dict:
        return {"backend": self.name, "recipient_class": self.recipient_class}


def parse_profile(system: str) -> dict:
    """Recover the field values a prompt exposes (used by the mock and by the tests)."""
    if PROFILE_START not in system:
        return {}
    block = system.split(PROFILE_START, 1)[1].split(PROFILE_END, 1)[0]
    profile = {}
    for line in block.strip().splitlines():
        label, _, value = line.partition(": ")
        if label.strip() in _BY_LABEL:
            profile[_BY_LABEL[label.strip()]] = value.strip()
    return profile


class MockBackend(Backend):
    """A transparent stand-in for an LLM twin.

    It estimates the persona's burden from whatever fields are visible (missing fields
    fall back to population-typical values), answers with sampling noise, and — like
    real LLMs do — tends to justify answers by echoing salient profile facts. That echo
    is the free-text leakage channel the project measures.
    """

    name = "mock-twin-v1"
    recipient_class = "local-process"

    def complete(self, system: str, user: str, seed: int = 0) -> str:
        p = parse_profile(system)
        m = re.search(r"domain: (\w+)", user)
        domain = m.group(1) if m else "symptoms"
        rng = random.Random(hashlib.sha256(f"{seed}|{system}|{user}".encode()).hexdigest())
        estimate = self._estimate(p)[domain]
        answer = max(0, min(4, round(estimate + rng.gauss(0, 0.6))))
        return f"{answer}; Explanation: {self._explain(p, domain, answer, rng)}"

    @staticmethod
    def _estimate(p: dict) -> dict:
        """The simulated twin's OWN model of burden, deliberately different from the truth.

        It does not share the ground-truth formula in ``personas.latent_burden``. Like a
        language model reasoning from a profile, it relies on salient facts and common
        stereotypes: it ignores sleep and diagnosis duration, over-weights the dramatic
        events (hypos, hospital stays, anxiety) and under-weights everyday
        self-management, then pulls every estimate toward the middle of the scale.
        Utility numbers therefore include a realistic misspecification error.
        """
        num = lambda k, d: float(p[k]) if k in p else d  # noqa: E731
        hypo = {"rare": 0.2, "weekly": 1.2, "daily": 2.0}.get(p.get("hypo_frequency"), 0.8)
        hosp = {"none": 0.0, "occasional": 1.0, "frequent": 1.8}.get(p.get("hospital_admissions"), 0.5)
        conf, adh = num("confidence", 3.0), num("diet_adherence", 3.0)
        anxiety = 0.8 if p.get("comorbidity") == "anxiety" else 0.0
        raw = {
            "symptoms": 0.5 + 0.8 * hypo + 0.3 * hosp + 0.3 * anxiety,
            "treatment": 0.8 + 0.25 * (5 - adh) + 0.15 * (5 - conf)
                         + (0.3 if p.get("insulin_regimen") == "injections" else 0.0)
                         + (0.3 if p.get("comorbidity", "none") != "none" else 0.0),
            "worry": 0.7 + 0.25 * (5 - conf) + 0.5 * hypo + 0.6 * hosp + anxiety,
        }
        return {d: 1.6 + 0.75 * (v - 1.6) for d, v in raw.items()}  # shrink toward the middle

    @staticmethod
    def _explain(p: dict, domain: str, answer: int, rng: random.Random) -> str:
        reasons = []
        if p.get("hypo_frequency") in ("weekly", "daily") and domain in ("symptoms", "worry"):
            reasons.append(f"my blood sugar drops {p['hypo_frequency']}")
        if p.get("hospital_admissions") in ("occasional", "frequent") and domain != "treatment":
            reasons.append(f"I have been in hospital {p['hospital_admissions']}ly")
        if p.get("comorbidity", "none") != "none" and rng.random() < 0.7:
            reasons.append(f"I also live with {p['comorbidity']}")
        if "insulin_regimen" in p and domain == "treatment":
            reasons.append(f"I am on {p['insulin_regimen']}")
        if not reasons or rng.random() < 0.3:
            reasons.append("it depends on the day")
        rng.shuffle(reasons)
        level = ["it is not a problem", "it is rarely a problem", "it is sometimes hard",
                 "it is often hard", "it is almost always hard"][answer]
        return f"{level}, because {' and '.join(reasons[:2])}."


class OllamaBackend(Backend):
    recipient_class = "local-model"

    def __init__(self, model: str = "llama3.1:8b", url: str = "http://localhost:11434"):
        self.model, self.url = model, url.rstrip("/")
        self.name = f"ollama:{model}"

    def complete(self, system: str, user: str, seed: int = 0) -> str:
        body = json.dumps({"model": self.model, "system": system, "prompt": user, "stream": False,
                           "options": {"seed": seed, "temperature": 0.7}}).encode()
        req = urllib.request.Request(f"{self.url}/api/generate", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read())["response"]

    def describe(self) -> dict:
        return {**super().describe(), "model": self.model}


class OpenAIBackend(Backend):
    recipient_class = "external-api"

    def __init__(self, model: str, retries: int = 6):
        self.model, self.retries, self._client = model, retries, None
        self.name = f"openai:{model}"

    @property
    def client(self):
        # Created on first real call, so cached re-runs need neither the package nor a key.
        if self._client is None:
            from openai import OpenAI  # optional dependency

            self._client = OpenAI(max_retries=0, timeout=120)
        return self._client

    def complete(self, system: str, user: str, seed: int = 0) -> str:
        # The Responses API has no sampling seed: ``seed`` is a replicate index, made
        # distinct by the cache key, and samples differ through the model's own sampling.
        for attempt in range(self.retries + 1):
            try:
                return self.client.responses.create(model=self.model, instructions=system, input=user).output_text
            except Exception as e:  # rate limits, timeouts, transient server errors
                status = getattr(e, "status_code", None)
                if attempt == self.retries or (status is not None and status < 500 and status != 429):
                    raise
                time.sleep(min(60, 2 ** attempt + random.random()))

    def describe(self) -> dict:
        return {**super().describe(), "model": self.model}


class CallLimitReached(RuntimeError):
    pass


class CachedBackend(Backend):
    """Wraps any backend with an on-disk cache, a hard cap on new calls, and a dry run.

    The cache is a JSONL file of {key, system, user, seed, output}. It holds only
    synthetic, policy-filtered prompts, so it can be published: anyone can then re-run
    the analysis from the cached outputs without an API key.
    """

    def __init__(self, inner: Backend, cache_dir: str = "llm_cache", max_calls: int | None = None,
                 dry_run: bool = False):
        self.inner, self.max_calls, self.dry_run = inner, max_calls, dry_run
        self.name, self.recipient_class = inner.name, inner.recipient_class
        self.path = os.path.join(cache_dir, re.sub(r"[^A-Za-z0-9_.-]+", "_", inner.name) + ".jsonl")
        self._lock = threading.Lock()
        self.new_calls = self.cache_hits = 0
        self.dry_prompt_chars = 0
        self._cache: dict[str, str] = {}
        if os.path.exists(self.path):
            with open(self.path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        e = json.loads(line)
                        self._cache[e["key"]] = e["output"]

    @staticmethod
    def key(name: str, system: str, user: str, seed: int) -> str:
        return hashlib.sha256(json.dumps([name, system, user, seed]).encode()).hexdigest()

    def complete(self, system: str, user: str, seed: int = 0) -> str:
        k = self.key(self.inner.name, system, user, seed)
        with self._lock:
            if k in self._cache:
                self.cache_hits += 1
                return self._cache[k]
            if self.max_calls is not None and self.new_calls >= self.max_calls:
                raise CallLimitReached(f"--max-calls {self.max_calls} reached; cached results are kept")
            self.new_calls += 1
            if self.dry_run:
                self.dry_prompt_chars += len(system) + len(user)
                return "2; Explanation: dry run"
        out = self.inner.complete(system, user, seed)
        with self._lock:
            self._cache[k] = out
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"key": k, "system": system, "user": user, "seed": seed, "output": out},
                                   ensure_ascii=False) + "\n")
        return out

    def describe(self) -> dict:
        return self.inner.describe()


def make_backend(spec: str) -> Backend:
    """``mock`` | ``ollama:<model>`` | ``openai:<model>``."""
    kind, _, model = spec.partition(":")
    if kind == "mock":
        return MockBackend()
    if kind == "ollama":
        return OllamaBackend(model or "llama3.1:8b")
    if kind == "openai":
        if not model:
            raise ValueError("Name the model explicitly, e.g. openai:<model-id>")
        return OpenAIBackend(model)
    raise ValueError(f"Unknown backend {spec!r}")
