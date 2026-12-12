"""Command line entry point: `ntl <command> --config configs/<file>.yaml`.

    train    fit members with prompt-grouped CV; saves out-of-fold and test probabilities
    stack    per pathway: fit the fast and full ensembles and the System One -> LLM cascade
    predict  apply one pathway's saved models to a test file and write submission.parquet
    report   scores of everything trained so far, and the pathway comparison table
    run      train + stack + predict in one go
    synth    (optional) write a made-up dataset in the competition's file layout

A pathway is a named list of members (`pathways:` in the config). The two that matter are `fixed`
and `reader`: the same classical members plus the neural members built with a fixed head, or with
an option reader. `--pathway` restricts a command to one of them; members shared by several
pathways are trained once.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ntl import metrics
from ntl.config import Cfg, load_config
from ntl.ensemble import cascade as cascade_mod
from ntl.ensemble import stack as stack_mod
from ntl.ensemble.postprocess import balance
from ntl.pipeline import Run, load_member_outputs, predict_member, train_member
from ntl.taxonomy import Taxonomy


# ---- pathways ----------------------------------------------------------------
def pathways(run: Run) -> dict[str, list[str]]:
    """Pathway name -> its configured members. Without a `pathways:` section there is one, `all`."""
    configured = run.member_names()
    table = run.cfg.get("pathways") or {}
    if not table:
        return {"all": configured}
    return {name: [m for m in (members or []) if m in configured] for name, members in table.items()}


def _pathway_members(run: Run, pathway: str | None) -> list[str]:
    if pathway is None:
        return run.member_names()
    table = pathways(run)
    if pathway not in table:
        raise SystemExit(f"unknown pathway {pathway!r}; configured: {', '.join(table)}")
    return table[pathway]


def _trained(run: Run, names: list[str]) -> list[str]:
    """Members whose saved out-of-fold predictions line up with the current training set."""
    out = []
    for n in names:
        path = run.artifacts / "members" / n / "oof.npy"
        if not path.exists():
            continue
        if np.load(path, mmap_mode="r").shape[0] != len(run.train):
            print(f"  skipping {n}: its saved predictions cover a different training set; retrain it")
            continue
        out.append(n)
    return out


def _stack_dir(run: Run, pathway: str) -> Path:
    return run.artifacts / "stack" / pathway


# ---- synth -------------------------------------------------------------------
def cmd_synth(args) -> None:
    from ntl import synth

    tax = Taxonomy.from_yaml(args.taxonomy)
    paths = synth.generate(args.out, tax, n_prompts=args.prompts, n_test=args.test_rows,
                           n_pool_prompts=args.pool_prompts, seed=args.seed, sibling_spread=args.sibling_spread)
    for name, path in paths.items():
        print(f"{name:>18}: {path}")


# ---- train -------------------------------------------------------------------
def cmd_train(args, cfg: Cfg) -> None:
    run = Run(cfg)
    print(f"train: {len(run.train)} passages, {run.train['prompt_id'].nunique()} prompts, "
          f"{run.tax.n_models} models in {run.tax.n_providers} providers | pool: {len(run.pool)} passages | "
          f"test: {0 if run.test is None else len(run.test)}")
    names = _pathway_members(run, args.pathway)
    if args.members:
        names = [n for n in run.member_names(args.members.split(",")) if n in names]
    done = set(_trained(run, names)) if args.resume else set()
    for name in names:
        if name in done:
            print(f"== member {name}: already trained, skipped (--resume) ==")
            continue
        train_member(run, name)


# ---- stack -------------------------------------------------------------------
def _fit_tier(run: Run, out_dir: Path, label: str, names: list[str], outputs: dict) -> dict:
    scfg = run.cfg.get("stack", {}) or {}
    y, groups = run.train["y"].to_numpy(), run.train["prompt_id"].to_numpy()
    oofs = [outputs[n][0] for n in names]
    kinds = ["geo", "lr"] if scfg.get("kind", "auto") == "auto" else [scfg["kind"]]
    C, seed = float(scfg.get("C", 0.3)), run.seed + 1
    scored = {k: stack_mod.cross_fit(k, oofs, y, groups, int(run.cfg.cv.n_splits), seed, C) for k in kinds}
    kind = max(scored, key=lambda k: metrics.balanced_accuracy(y, scored[k].argmax(1)))
    combiner = stack_mod.make_combiner(kind, C).fit(oofs, y)
    stack_mod.save(out_dir / f"{label}.joblib", combiner, names, kind)
    oof = scored[kind]
    np.save(out_dir / f"{label}_oof.npy", oof)
    tests = [outputs[n][1] for n in names]
    if len(tests[0]):
        np.save(out_dir / f"{label}_test.npy", combiner.predict_proba(tests))
    rep = metrics.report(y, oof, run.tax, run.train["text"])
    print(metrics.format_report(f"{out_dir.name}:{label} ({kind}; {', '.join(names)})", rep))
    if kind == "geo" and len(names) > 1:
        print("    weights: " + "  ".join(f"{n}={w:.2f}" for n, w in zip(names, combiner.weights)))
    return {"members": names, "kind": kind, "oof": oof, "report": rep}


def _fit_pathway(run: Run, pathway: str, names: list[str], outputs: dict) -> dict:
    """Full ensemble, fast-tier ensemble and the cascade between them, for one pathway."""
    out_dir = _stack_dir(run, pathway)
    out_dir.mkdir(parents=True, exist_ok=True)
    y = run.train["y"].to_numpy()
    fast_names = [n for n in names if outputs[n][2]["tier"] == "fast"]
    slow_names = [n for n in names if outputs[n][2]["tier"] != "fast"]
    print(f"-- pathway {pathway} --")

    full = _fit_tier(run, out_dir, "full", names, outputs)
    result: dict = {"members": names,
                    "full": {"kind": full["kind"], "balanced_accuracy": full["report"]["balanced_accuracy"],
                             "nll": full["report"]["nll"], "ece": full["report"]["ece"]}}
    cascade_path = out_dir / "cascade.json"
    if not (fast_names and slow_names):
        cascade_path.unlink(missing_ok=True)  # a cascade from an earlier, larger member set no longer applies
        return result

    fast = _fit_tier(run, out_dir, "fast", fast_names, outputs)
    result["fast"] = {"kind": fast["kind"], "balanced_accuracy": fast["report"]["balanced_accuracy"]}
    ccfg = run.cfg.get("cascade", {}) or {}
    kind = ccfg.get("confidence", "max_prob")
    table = cascade_mod.curve(fast["oof"], full["oof"], y, kind, tax=run.tax, seed=run.seed)
    table.to_csv(out_dir / "cascade_curve.csv", index=False)
    pick = cascade_mod.choose_threshold(table, ccfg.get("max_escalation"), float(ccfg.get("tolerance", 0.003)))
    pick["confidence"] = kind
    cascade_path.write_text(json.dumps(pick, indent=2))
    result["cascade"] = pick
    print(f"[cascade] System One alone: {fast['report']['balanced_accuracy']:.4f} | "
          f"everything through the LLM: {full['report']['balanced_accuracy']:.4f}")
    print(f"[cascade] chosen: escalate when {kind} < {pick['threshold']:.3f} -> "
          f"{pick['escalated']:.0%} of passages reach the LLM, balanced_acc={pick['balanced_accuracy']:.4f}")
    print(f"[cascade] random escalation of the same share: {pick['balanced_accuracy_random']:.4f} "
          f"(gate gains {pick['gain_over_random']:+.4f} here, {pick['mean_gain_over_random']:+.4f} on average "
          f"over the curve)")
    shown = table.iloc[::5][["escalated", "balanced_accuracy", "balanced_accuracy_random"]]
    print("    escalated -> gated / random: "
          + "  ".join(f"{e:.0%}:{b:.3f}/{r:.3f}" for e, b, r in shown.to_numpy()))
    return result


def _member_rows(run: Run, names: list[str]) -> list[dict]:
    rows = []
    for n in names:
        meta = json.loads((run.artifacts / "members" / n / "meta.json").read_text())
        rep, two = meta["report"], meta["report"].get("two_step", {})
        head = meta.get("head") or "-"
        if meta.get("reader_mode"):
            head += f"/{meta['reader_mode']}"
        rows.append({"member": n, "head": head, "tier": meta["tier"],
                     "balanced_accuracy": rep["balanced_accuracy"], "provider_accuracy": rep["provider_accuracy"],
                     "nll": rep["nll"], "ece": rep["ece"],
                     "greedy_balanced_accuracy": two.get("greedy_balanced_accuracy"),
                     "exact_balanced_accuracy": two.get("exact_balanced_accuracy"),
                     "minutes": meta["seconds"] / 60})
    return rows


def _pathway_rows(summary: dict) -> list[dict]:
    rows = []
    for name, res in (summary.get("pathways") or {}).items():
        casc = res.get("cascade") or {}
        rows.append({"pathway": name, "members": len(res["members"]),
                     "fast": (res.get("fast") or {}).get("balanced_accuracy"),
                     "full": res["full"]["balanced_accuracy"], "full_nll": res["full"].get("nll"),
                     "cascade": casc.get("balanced_accuracy"), "escalated": casc.get("escalated"),
                     "gain_over_random": casc.get("gain_over_random")})
    return rows


def _fmt(value, spec: str, width: int) -> str:
    missing = value is None or (isinstance(value, float) and np.isnan(value))
    return ("-" if missing else format(value, spec)).rjust(width)


def print_comparison(run: Run, summary: dict) -> None:
    """Side by side: every trained member, then every stacked pathway."""
    members = _member_rows(run, _trained(run, run.member_names()))
    if members:
        print("\nmember            head            tier  bal_acc  prov_acc     nll     ece   greedy    exact  minutes")
        for r in members:
            print(f"{r['member']:<17} {r['head']:<15} {r['tier']:<5}"
                  f"{_fmt(r['balanced_accuracy'], '.4f', 8)} {_fmt(r['provider_accuracy'], '.4f', 9)}"
                  f"{_fmt(r['nll'], '.3f', 8)}{_fmt(r['ece'], '.3f', 8)}"
                  f"{_fmt(r['greedy_balanced_accuracy'], '.4f', 9)}{_fmt(r['exact_balanced_accuracy'], '.4f', 9)}"
                  f"{_fmt(r['minutes'], '.1f', 9)}")
    paths = _pathway_rows(summary)
    if paths:
        print("\npathway       members     fast     full  cascade  escalated  vs random")
        for r in paths:
            print(f"{r['pathway']:<13}{r['members']:>8}{_fmt(r['fast'], '.4f', 9)}{_fmt(r['full'], '.4f', 9)}"
                  f"{_fmt(r['cascade'], '.4f', 9)}{_fmt(r['escalated'], '.0%', 11)}"
                  f"{_fmt(r['gain_over_random'], '+.4f', 11)}")
        if summary.get("best_pathway"):
            print(f"best pathway by full-ensemble balanced accuracy: {summary['best_pathway']}")
    pd.DataFrame(members).to_csv(run.artifacts / "comparison_members.csv", index=False)
    pd.DataFrame(paths).to_csv(run.artifacts / "comparison_pathways.csv", index=False)


def cmd_stack(args, cfg: Cfg) -> None:
    run = Run(cfg)
    table = pathways(run)
    chosen = [args.pathway] if args.pathway else list(table)
    if args.pathway and args.pathway not in table:
        raise SystemExit(f"unknown pathway {args.pathway!r}; configured: {', '.join(table)}")
    trained = _trained(run, run.member_names())
    if not trained:
        raise SystemExit("no trained members found; run `ntl train` first")
    outputs = {n: load_member_outputs(run, n) for n in trained}
    for n in trained:
        print(metrics.format_report(n, outputs[n][2]["report"]))

    summary_path = run.artifacts / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    summary["members"] = {n: outputs[n][2]["report"]["balanced_accuracy"] for n in trained}
    summary.setdefault("pathways", {})
    for pathway in chosen:
        names = [n for n in table[pathway] if n in outputs]
        if not names:
            print(f"-- pathway {pathway}: none of its members are trained yet, skipped --")
            summary["pathways"].pop(pathway, None)
            continue
        summary["pathways"][pathway] = _fit_pathway(run, pathway, names, outputs)
    if summary["pathways"]:
        summary["best_pathway"] = max(summary["pathways"],
                                      key=lambda p: summary["pathways"][p]["full"]["balanced_accuracy"])
    summary_path.write_text(json.dumps(summary, indent=2))
    print_comparison(run, summary)


# ---- predict -------------------------------------------------------------------
def _pick_pathway(run: Run, requested: str | None) -> str:
    root = run.artifacts / "stack"
    available = sorted(p.name for p in root.glob("*") if (p / "full.joblib").exists()) if root.exists() else []
    if not available:
        raise SystemExit("no stacked pathway found; run `ntl stack` first")
    if requested:
        if requested not in available:
            raise SystemExit(f"pathway {requested!r} has not been stacked; available: {', '.join(available)}")
        return requested
    summary_path = run.artifacts / "summary.json"
    best = json.loads(summary_path.read_text()).get("best_pathway") if summary_path.exists() else None
    return best if best in available else available[0]


def cmd_predict(args, cfg: Cfg) -> None:
    # --test comes from the shell, so it is relative to the current directory (config paths are relative to the project)
    run = Run(cfg, need_train=False, test_path=str(Path(args.test).resolve()) if args.test else None)
    if run.test is None:
        raise SystemExit("no test file: pass --test or set paths.test")
    test = run.test
    pathway = _pick_pathway(run, args.pathway)
    stack_dir = _stack_dir(run, pathway)
    full = stack_mod.load(stack_dir / "full.joblib")
    cascade_path = stack_dir / "cascade.json"
    mode = args.mode
    if mode == "cascade" and not cascade_path.exists():
        print("no cascade was fitted for this pathway (needs both a fast and a slow member); using the full ensemble")
        mode = "full"
    print(f"pathway: {pathway} ({', '.join(full['members'])}) | mode: {mode}")

    cache: dict[str, np.ndarray] = {}

    def member_probs(name: str, rows: np.ndarray) -> np.ndarray:
        return predict_member(run, name, test.iloc[rows])

    all_rows = np.arange(len(test))
    escalated = None
    if mode == "full":
        probs = full["combiner"].predict_proba([member_probs(n, all_rows) for n in full["members"]])
    else:
        fast = stack_mod.load(stack_dir / "fast.joblib")
        pick = json.loads(cascade_path.read_text())
        threshold = args.threshold if args.threshold is not None else pick["threshold"]
        for n in fast["members"]:
            cache[n] = member_probs(n, all_rows)
        probs = fast["combiner"].predict_proba([cache[n] for n in fast["members"]])
        escalated = cascade_mod.confidence(probs, pick["confidence"], run.tax) < threshold
        rows = np.flatnonzero(escalated)
        print(f"cascade: {len(rows)}/{len(test)} passages escalated to the LLM tier")
        if len(rows):
            parts = [cache[n][rows] if n in cache else member_probs(n, rows) for n in full["members"]]
            probs[rows] = full["combiner"].predict_proba(parts)

    strength = float(cfg.get_path("postprocess.balance", 0.0) or 0.0)
    probs = balance(probs, strength)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    submission = pd.DataFrame({"id": test["id"], "model": run.tax.decode(probs.argmax(1))})
    submission.to_parquet(out, index=False)
    print(f"wrote {out} ({len(submission)} rows)")
    if args.decisions:
        cascade_mod.typed_decisions(probs, run.tax, test["id"], escalated).to_parquet(args.decisions, index=False)
        print(f"wrote {args.decisions} (two-step typed decisions with probabilities)")
    if args.labels:
        truth = pd.read_csv(args.labels).set_index("id").loc[test["id"], "model"]
        y = run.tax.encode(truth)
        print(metrics.format_report(f"test ({pathway}, {mode})", metrics.report(y, probs, run.tax, test["text"])))


# ---- report -------------------------------------------------------------------
def cmd_report(args, cfg: Cfg) -> None:
    run = Run(cfg)
    y = run.train["y"].to_numpy()
    for n in _trained(run, run.member_names()):
        print(metrics.format_report(n, load_member_outputs(run, n)[2]["report"]))
    root = run.artifacts / "stack"
    for stack_dir in sorted(root.glob("*")) if root.exists() else []:
        for label in ("fast", "full"):
            path = stack_dir / f"{label}_oof.npy"
            if not path.exists() or np.load(path, mmap_mode="r").shape[0] != len(y):
                continue
            probs = np.load(path)
            print(metrics.format_report(f"{stack_dir.name}:{label}",
                                        metrics.report(y, probs, run.tax, run.train["text"])))
            if args.confusion:
                out = stack_dir / f"confusion_{label}.csv"
                metrics.confusion(y, probs, run.tax).to_csv(out)
                print(f"    confusion matrix -> {out}")
    summary_path = run.artifacts / "summary.json"
    print_comparison(run, json.loads(summary_path.read_text()) if summary_path.exists() else {})


# ---- wiring -------------------------------------------------------------------
def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="ntl", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def with_config(p, pathway_help: str | None = None):
        p.add_argument("--config", required=True)
        p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                       help="override a config value, e.g. --set cv.n_splits=3")
        if pathway_help:
            p.add_argument("--pathway", help=pathway_help)
        return p

    def train_args(p):
        p.add_argument("--members", help="comma-separated subset of the configured members")
        p.add_argument("--resume", action="store_true", help="skip members that are already trained")
        return p

    def predict_args(p):
        p.add_argument("--test", help="test file (defaults to paths.test)")
        p.add_argument("--out", default="submission.parquet")
        p.add_argument("--mode", choices=["full", "cascade"], default="full")
        p.add_argument("--threshold", type=float, help="override the fitted cascade threshold")
        p.add_argument("--decisions", help="also write the typed two-step decisions to this parquet file")
        p.add_argument("--labels", help="csv with id,model to score the predictions against")
        return p

    p = sub.add_parser("synth", help="(optional) write a made-up dataset in the competition layout")
    p.add_argument("--out", required=True)
    p.add_argument("--taxonomy", default=str(Path(__file__).resolve().parents[2] / "configs" / "taxonomy.yaml"))
    p.add_argument("--prompts", type=int, default=150)
    p.add_argument("--test-rows", type=int, default=600)
    p.add_argument("--pool-prompts", type=int, default=0)
    p.add_argument("--sibling-spread", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=0)

    train_args(with_config(sub.add_parser("train", help="fit members with prompt-grouped CV"),
                           "train only this pathway's members"))
    with_config(sub.add_parser("stack", help="fit the ensembles and the cascade, per pathway"),
                "stack only this pathway (default: every pathway that has trained members)")
    predict_args(with_config(sub.add_parser("predict", help="write submission.parquet"),
                             "pathway to predict with (default: the best one found by `stack`)"))
    p = with_config(sub.add_parser("report", help="scores of everything trained, and the comparison table"))
    p.add_argument("--confusion", action="store_true")
    predict_args(train_args(with_config(sub.add_parser("run", help="train + stack + predict"),
                                        "restrict all three stages to this pathway")))

    args = parser.parse_args(argv)
    if args.command == "synth":
        return cmd_synth(args)
    cfg = load_config(args.config, args.set)
    if args.command == "train":
        cmd_train(args, cfg)
    elif args.command == "stack":
        cmd_stack(args, cfg)
    elif args.command == "predict":
        cmd_predict(args, cfg)
    elif args.command == "report":
        cmd_report(args, cfg)
    elif args.command == "run":
        cmd_train(args, cfg)
        cmd_stack(args, cfg)
        if args.test or cfg.paths.get("test"):
            cmd_predict(args, cfg)
        else:
            print("no test file configured (paths.test or --test); skipped predict")


if __name__ == "__main__":
    main()
