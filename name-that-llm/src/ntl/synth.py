"""Synthetic stand-in for the competition data, in exactly the same file layout.

The real files need a Kaggle login, so this generator exists to exercise the whole pipeline
end to end. Each of the taxonomy's models gets a style profile (dash and quote habits, sentence
rhythm, hedging, favourite synonyms, openers). Profiles are drawn hierarchically: a provider
sets the base style and its models differ from it only slightly, so providers are easy to tell
apart and siblings are hard -- the same shape as the real problem. Topic words depend on the
prompt only, never on the model.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from ntl.taxonomy import Taxonomy

DOMAINS = {
    "philosophy": "mind self knowledge truth freedom duty meaning language doubt virtue reason identity belief justice time".split(),
    "physics": "field particle energy wave entropy symmetry mass photon orbit vacuum momentum spin charge horizon lattice".split(),
    "mathematics": "proof set function limit prime group graph matrix series axiom integer manifold theorem vector sequence".split(),
    "biology": "cell gene protein enzyme membrane neuron species genome tissue receptor organism mutation habitat embryo virus".split(),
    "computing": "compiler kernel cache thread packet pointer scheduler index protocol buffer queue hash parser socket register".split(),
    "prose": "harbor lantern orchard winter letter kitchen river station window garden piano staircase suitcase meadow attic".split(),
}
VERBS = "shapes limits reveals carries resists mirrors defines binds follows changes holds divides returns measures absorbs".split()
ADJ_SETS = [
    ["crucial", "key", "essential", "vital", "central"],
    ["subtle", "quiet", "slight", "delicate", "faint"],
    ["simple", "plain", "basic", "bare", "modest"],
    ["strange", "odd", "curious", "peculiar", "unusual"],
    ["deep", "profound", "fundamental", "underlying", "basic"],
    ["clear", "obvious", "evident", "plain", "apparent"],
]
NOUN_SETS = [
    ["idea", "notion", "concept", "thought", "picture"],
    ["problem", "question", "puzzle", "difficulty", "issue"],
    ["way", "manner", "fashion", "mode", "sense"],
    ["part", "piece", "portion", "share", "fragment"],
]
HEDGES = ["perhaps", "arguably", "in a sense", "it seems", "roughly speaking", "one might say"]
BOOSTERS = ["clearly", "indeed", "precisely", "in fact", "certainly", "fundamentally"]
CONNECTIVES = ["However", "Moreover", "Yet", "Still", "Instead", "Thus", "In other words", "Consider this", "And so", "But"]
OPENERS = [
    "The {a} {n} of {t} is {adj}.",
    "Consider the {t}.",
    "At first glance, the {t} looks {adj}.",
    "There is a {adj} {n} at the heart of the {t}.",
    "What makes the {t} {adj}?",
    "Imagine a {t} with no {t2}.",
    "Every {t} begins with a {t2}.",
    "It is tempting to treat the {t} as {adj}.",
]
CLOSERS = [
    "That is the whole {n}.",
    "The rest follows from the {t}.",
    "In the end, the {t} {v} the {t2}.",
    "And that is why the {t} is {adj}.",
    "Nothing about the {t} is {adj} after that.",
    "So the {n} remains {adj}.",
]

# style knobs: (name, kind). `p` knobs are probabilities, `d<k>` knobs are categorical over k options.
KNOBS = [
    ("em_dash", "p"), ("curly", "p"), ("semicolon", "p"), ("colon", "p"), ("paren", "p"),
    ("hedge", "p"), ("booster", "p"), ("connective", "p"), ("contraction", "p"), ("triad", "p"),
    ("question", "p"), ("long_sentence", "p"), ("spaced_dash", "p"), ("oxford", "p"),
    ("which_clause", "p"), ("double_adj", "p"),
]


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def make_profiles(tax: Taxonomy, seed: int, sibling_spread: float = 0.15) -> list[dict]:
    """One style profile per model. `sibling_spread` scales how far siblings sit from their provider."""
    rng = np.random.default_rng(seed)
    cats = {"conn": len(CONNECTIVES), "hedge_w": len(HEDGES), "boost_w": len(BOOSTERS),
            "opener": len(OPENERS), "closer": len(CLOSERS), "verb": len(VERBS)}
    cats.update({f"adj{i}": len(s) for i, s in enumerate(ADJ_SETS)})
    cats.update({f"noun{i}": len(s) for i, s in enumerate(NOUN_SETS)})

    base = []
    for _ in tax.providers:
        b = {name: rng.normal(-1.0, 1.3) for name, _ in KNOBS}
        b.update({name: rng.normal(0, 1.2, size=k) for name, k in cats.items()})
        base.append(b)

    profiles = []
    for m in range(tax.n_models):
        b = base[tax.leaf_provider[m]]
        prof = {name: float(_sigmoid(b[name] + rng.normal(0, sibling_spread * 1.3))) for name, _ in KNOBS}
        prof.update({name: _softmax(b[name] + rng.normal(0, sibling_spread * 1.2, size=k))
                     for name, k in cats.items()})
        profiles.append(prof)
    return profiles


def _pick(rng, options, probs=None):
    return options[int(rng.choice(len(options), p=probs))]


def write_passage(rng: np.random.Generator, prof: dict, terms: list[str], target_words: int) -> str:
    curly = rng.random() < prof["curly"]
    apos = "’" if curly else "'"
    dash = " — " if rng.random() < prof["spaced_dash"] else "—"

    def adj():
        i = int(rng.integers(len(ADJ_SETS)))
        return _pick(rng, ADJ_SETS[i], prof[f"adj{i}"])

    def noun():
        i = int(rng.integers(len(NOUN_SETS)))
        return _pick(rng, NOUN_SETS[i], prof[f"noun{i}"])

    def term():
        return _pick(rng, terms)

    def verb():
        return _pick(rng, VERBS, prof["verb"])

    def clause():
        a = f"{adj()} {adj()}" if rng.random() < prof["double_adj"] * 0.5 else adj()
        forms = [
            f"the {term()} {verb()} the {term()}",
            f"a {a} {term()} {verb()} its {noun()}",
            f"each {term()} {verb()} a {a} {noun()}",
            f"the {noun()} of the {term()} is {a}",
        ]
        if rng.random() < prof["contraction"]:
            forms.append(f"it isn{apos}t the {term()} that {verb()} the {term()}")
            forms.append(f"the {term()} doesn{apos}t stay {a}")
        else:
            forms.append(f"it is not the {term()} that {verb()} the {term()}")
            forms.append(f"the {term()} does not stay {a}")
        return _pick(rng, forms)

    def sentence():
        s = clause()
        if rng.random() < prof["long_sentence"]:
            joiner = _pick(rng, [", and ", ", but ", ", so "])
            s += joiner + clause()
        if rng.random() < prof["which_clause"] * 0.5:
            s += f", which {verb()} the {term()}"
        if rng.random() < prof["em_dash"]:
            s += f"{dash}{adj()}, even {adj()}{dash}" + f"and {clause()}" if rng.random() < 0.5 else f"{dash}{clause()}"
        if rng.random() < prof["semicolon"] * 0.6:
            s += "; " + clause()
        if rng.random() < prof["colon"] * 0.5:
            s += ": " + clause()
        if rng.random() < prof["paren"] * 0.5:
            s += f" ({_pick(rng, HEDGES, prof['hedge_w'])}, a {adj()} {noun()})"
        if rng.random() < prof["triad"] * 0.6:
            comma = "," if rng.random() < prof["oxford"] else ""
            s += f", through {term()}, {term()}{comma} and {term()}"
        if rng.random() < prof["hedge"] * 0.6:
            s = f"{_pick(rng, HEDGES, prof['hedge_w'])}, {s}"
        elif rng.random() < prof["booster"] * 0.6:
            s = f"{_pick(rng, BOOSTERS, prof['boost_w'])}, {s}"
        end = "."
        if rng.random() < prof["question"] * 0.3:
            s, end = f"why does {s}", "?"
        s = s[0].upper() + s[1:] + end
        if rng.random() < prof["connective"] * 0.7:
            c = _pick(rng, CONNECTIVES, prof["conn"])
            s = f"{c}, {s[0].lower()}{s[1:]}" if c not in ("But", "And so", "Yet") else f"{c} {s[0].lower()}{s[1:]}"
        return s

    fill = dict(t=term(), t2=term(), a=adj(), adj=adj(), n=noun(), v=verb())
    parts = [_pick(rng, OPENERS, prof["opener"]).format(**fill)]
    n_words = len(parts[0].split())
    while n_words < target_words - 8:
        nxt = sentence()
        parts.append(nxt)
        n_words += len(nxt.split())
    parts.append(_pick(rng, CLOSERS, prof["closer"]).format(**fill))
    text = " ".join(parts)
    if curly and rng.random() < 0.3:
        text = text.replace(" the whole ", " the “whole” ", 1)
    return text


def _make_prompt(rng: np.random.Generator, pid: str) -> tuple[str, list[str]]:
    domain = _pick(rng, list(DOMAINS))
    terms = list(rng.choice(DOMAINS[domain], size=6, replace=False))
    return pid, terms


def _uid(*parts) -> str:
    return hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:12]


def generate(out_dir: str | Path, tax: Taxonomy, n_prompts: int = 150, n_test: int = 600,
             n_pool_prompts: int = 0, seed: int = 0, sibling_spread: float = 0.15,
             pool_drift: float = 0.25) -> dict[str, Path]:
    """Write train.csv, test.csv, test_labels.csv, sample_submission.parquet and (optionally) pool.parquet."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    profiles = make_profiles(tax, seed, sibling_spread)

    def length():
        return int(rng.integers(40, 251))

    rows = []
    for p in range(n_prompts):
        pid, terms = _make_prompt(rng, _uid("train", seed, p))
        for m, model in enumerate(tax.models):
            rows.append(dict(id=_uid("tr", seed, p, m), prompt_id=pid,
                             text=write_passage(rng, profiles[m], terms, length()), model=model))
    train = pd.DataFrame(rows).iloc[:-1]  # the real train set is also one passage short
    train = train.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    # test: unseen prompts, 1-3 authors per prompt, unequal class mix
    mix = rng.dirichlet(np.full(tax.n_models, 4.0))
    rows, p = [], 0
    while len(rows) < n_test:
        _, terms = _make_prompt(rng, "")
        for m in rng.choice(tax.n_models, size=int(rng.integers(1, 4)), replace=False, p=mix):
            rows.append(dict(id=_uid("te", seed, p, m), text=write_passage(rng, profiles[m], terms, length()),
                             model=tax.models[m]))
        p += 1
    test = pd.DataFrame(rows[:n_test]).sample(frac=1.0, random_state=seed).reset_index(drop=True)

    paths = {"train": out / "train.csv", "test": out / "test.csv", "test_labels": out / "test_labels.csv",
             "sample_submission": out / "sample_submission.parquet"}
    train.to_csv(paths["train"], index=False)
    test[["id", "text"]].to_csv(paths["test"], index=False)
    test[["id", "model"]].to_csv(paths["test_labels"], index=False)
    pd.DataFrame({"id": test["id"], "model": tax.models[0]}).to_parquet(paths["sample_submission"], index=False)

    if n_pool_prompts:
        # an external pool: partial coverage per prompt, and generation settings that drift from the real ones
        drifted = make_profiles(tax, seed, sibling_spread)
        drift_rng = np.random.default_rng(seed + 1)
        for prof in drifted:
            for name, _ in KNOBS:
                logit = np.log(prof[name] / (1 - prof[name])) + drift_rng.normal(0, pool_drift)
                prof[name] = float(_sigmoid(logit))
        rows = []
        for p in range(n_pool_prompts):
            pid, terms = _make_prompt(rng, _uid("pool", seed, p))
            k = int(rng.integers(3, tax.n_models + 1))
            for m in rng.choice(tax.n_models, size=k, replace=False):
                rows.append(dict(prompt_id=pid, text=write_passage(rng, drifted[m], terms, length()),
                                 model=tax.models[m], source="synthetic_pool"))
        paths["pool"] = out / "pool.parquet"
        pd.DataFrame(rows).to_parquet(paths["pool"], index=False)
    return paths
