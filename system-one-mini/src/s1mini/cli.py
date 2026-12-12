"""Command line: `s1mini <command>`.

    train     fine-tune one head, calibrate it on held-out data, evaluate, save a run directory
    baseline  TF-IDF + logistic regression on the same split
    eval      score a saved run on a labelled file
    decide    typed two-step decisions for one state or a file of states
    compare   one table over several run directories
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def cmd_train(args) -> None:
    from s1mini.config import load_config
    from s1mini.train import run_training

    run_training(load_config(args.config, args.set))


def cmd_baseline(args) -> None:
    from s1mini.baseline import run_baseline
    from s1mini.config import load_config

    run_baseline(load_config(args.config, args.set))


def cmd_eval(args) -> None:
    import yaml

    from s1mini import calibrate
    from s1mini.data import load_examples
    from s1mini.decide import Temperatures
    from s1mini.runtime import load_run, read_logits
    from s1mini.train import format_metrics

    model, codec, schema, temps, cfg = load_run(args.run, args.device)
    columns = yaml.safe_load(args.columns) if args.columns else (cfg.get("data") or {}).get("columns")
    frame = load_examples(args.data, schema, columns)
    logits = read_logits(model, codec, codec.encode(frame["state"]), batch_size=args.batch_size)
    y = frame["y"].to_numpy()
    beam = args.beam or int((cfg.get("decide") or {}).get("beam", 3))
    metrics = {"head": cfg["model"].get("head", "reader"),
               "uncalibrated": calibrate.evaluate(logits, y, schema, Temperatures(), beam),
               "calibrated": calibrate.evaluate(logits, y, schema, temps, beam)}
    print(format_metrics(f"{Path(args.run).name} on {Path(args.data).name}", metrics))
    if args.out:
        Path(args.out).write_text(json.dumps(metrics, indent=2))


def cmd_decide(args) -> None:
    from s1mini.infer import SystemOne

    s1 = SystemOne.load(args.run, args.device)
    if args.state is not None:
        states = [args.state]
    elif args.file:
        states = [line.rstrip("\n") for line in Path(args.file).read_text().splitlines() if line.strip()]
    else:
        states = [line.rstrip("\n") for line in sys.stdin if line.strip()]
    for decision in s1.decide_batch(states, args.chain, args.beam, calibrated=not args.uncalibrated):
        out = decision.to_dict()
        if not args.full:  # keep the three most likely entries of each distribution
            for key in ("step1", "step2", "leaf"):
                top = sorted(out[key]["probs"].items(), key=lambda kv: -kv[1])[:3]
                out[key]["probs"] = {k: round(v, 4) for k, v in top}
        print(json.dumps(out))


def cmd_compare(args) -> None:
    rows = []
    for run in args.runs:
        path = Path(run) / "metrics.json"
        if not path.exists():
            print(f"skipping {run}: no metrics.json")
            continue
        m = json.loads(path.read_text())
        cal = m["calibrated"]
        head = m["head"] + (f"/{m['reader_mode']}" if m.get("reader_mode") and m["head"] == "reader" else "")
        rows.append((Path(run).name, head, cal["leaf"]["balanced_accuracy"], cal["step1"]["accuracy"],
                     cal["leaf"]["nll"], cal["leaf"]["ece"], cal["leaf"]["aurc"],
                     cal["chains"]["greedy"]["balanced_accuracy"], cal["chains"]["exact"]["balanced_accuracy"],
                     (m.get("cost") or {}).get("sequences_per_state_exact"), m.get("order_flip_rate")))
    if not rows:
        raise SystemExit("no runs with metrics found")
    width = max(len(r[0]) for r in rows) + 2

    def cell(value, spec: str, w: int) -> str:
        missing = value is None or (isinstance(value, float) and np.isnan(value))
        return ("-" if missing else format(value, spec)).rjust(w)

    print(f"{'run':<{width}}{'head':<17}{'bal_acc':>8}{'step1':>8}{'nll':>8}{'ece':>8}{'aurc':>8}"
          f"{'greedy':>8}{'exact':>8}{'passes':>8}{'flips':>8}")
    for name, head, bal, s1, nll, ece, aurc, greedy, exact, passes, flips in sorted(rows, key=lambda r: -r[2]):
        print(f"{name:<{width}}{head:<17}{cell(bal, '.4f', 8)}{cell(s1, '.4f', 8)}{cell(nll, '.3f', 8)}"
              f"{cell(ece, '.3f', 8)}{cell(aurc, '.3f', 8)}{cell(greedy, '.4f', 8)}{cell(exact, '.4f', 8)}"
              f"{cell(passes, '.0f', 8)}{cell(flips, '.1%', 8)}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="s1mini", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    for name, fn, text in (("train", cmd_train, "fine-tune, calibrate, evaluate, save"),
                           ("baseline", cmd_baseline, "TF-IDF + logistic regression on the same split")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--config", required=True)
        p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                       help="override a config value, e.g. --set model.head=fixed")
        p.set_defaults(fn=fn)

    p = sub.add_parser("eval", help="score a saved run on a labelled file")
    p.add_argument("--run", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--columns", help="YAML mapping, e.g. '{state: text, step2: model}' (default: the run's own)")
    p.add_argument("--beam", type=int)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device")
    p.add_argument("--out", help="write the metrics to this JSON file")
    p.set_defaults(fn=cmd_eval)

    p = sub.add_parser("decide", help="typed two-step decisions, one JSON object per state")
    p.add_argument("--run", required=True)
    p.add_argument("--state", help="one state given directly")
    p.add_argument("--file", help="a text file with one state per line (default: standard input)")
    p.add_argument("--chain", choices=["exact", "greedy", "beam"])
    p.add_argument("--beam", type=int)
    p.add_argument("--uncalibrated", action="store_true", help="skip the fitted temperatures")
    p.add_argument("--full", action="store_true", help="print whole distributions instead of the top three")
    p.add_argument("--device")
    p.set_defaults(fn=cmd_decide)

    p = sub.add_parser("compare", help="one table over several run directories")
    p.add_argument("runs", nargs="+")
    p.set_defaults(fn=cmd_compare)

    args = parser.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
