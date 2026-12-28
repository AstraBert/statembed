#!/usr/bin/env python3
"""Language-agnostic benchmark runner for statembed implementations.

Runs every implementation as a subprocess with the same contract (see README.md),
interleaving them round by round, and measures wall time and peak RSS from the
outside. Each implementation is checked against a reference: token ids must match
exactly (when both dump them) and embeddings must agree within a tolerance. An
implementation that fails the check scores 0.
"""
import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
import tomllib
from array import array
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "bench-runs"


def build(name, spec):
    if spec.get("build"):
        print(f"[build] {name}: {spec['build']}", file=sys.stderr)
        subprocess.run(spec["build"], shell=True, cwd=HERE, check=True, stdout=sys.stderr)


def run_once(spec, args, out_emb=None, out_ids=None):
    cmd = [*spec["cmd"], "--model", args.model, "--corpus", args.corpus, "--batch", str(args.batch),
           "--normalize", "1" if args.normalize else "0", "--iters", str(args.iters), "--warmup", str(args.warmup)]
    if out_emb:
        cmd += ["--out-emb", out_emb]
    if out_ids:
        cmd += ["--out-ids", out_ids]
    p = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.PIPE, stderr=sys.stderr)
    out = p.stdout.read()
    _, status, ru = os.wait4(p.pid, 0)
    p.returncode = os.waitstatus_to_exitcode(status)
    if p.returncode != 0:
        raise RuntimeError(f"{cmd[0]} exited with {p.returncode}")
    res = json.loads(out.decode().strip().splitlines()[-1])
    res["rss_mb"] = ru.ru_maxrss / 1024  # Linux reports KiB
    return res


def read_f32(path):
    a = array("f")
    with open(path, "rb") as f:
        a.frombytes(f.read())
    return a


def check(ref, got, dim, tol):
    """Returns (ok, message) comparing two dumps of the same corpus."""
    msgs, ok = [], True
    if ref.get("ids") and got.get("ids"):
        r, g = ref["ids"].read_text().split("\n"), got["ids"].read_text().split("\n")
        if len(r) != len(g):
            ok = False
            msgs.append(f"ids: {len(g)} lines, expected {len(r)}")
        else:
            bad = [i for i, (x, y) in enumerate(zip(r, g)) if x != y]
            if bad:
                ok = False
                i = bad[0]
                msgs.append(f"ids differ in {len(bad)} texts; first at text {i}\n      want {r[i][:100]}\n      got  {g[i][:100]}")
    if ref.get("emb") and got.get("emb"):
        a, b = read_f32(ref["emb"]), read_f32(got["emb"])
        if len(a) != len(b):
            return False, f"emb: {len(b)} floats, expected {len(a)}"
        max_abs = max((abs(x - y) for x, y in zip(a, b)), default=0.0)
        min_cos = 1.0
        for s in range(0, len(a), dim):
            u, v = a[s:s + dim], b[s:s + dim]
            nu, nv = math.sqrt(sum(x * x for x in u)), math.sqrt(sum(x * x for x in v))
            if nu and nv:
                min_cos = min(min_cos, sum(x * y for x, y in zip(u, v)) / (nu * nv))
            elif nu != nv:
                min_cos = -1.0
        msgs.append(f"emb: max|diff|={max_abs:.2e} min cos={min_cos:.7f}")
        if max_abs > tol or math.isnan(max_abs):
            ok = False
    return ok, "; ".join(msgs) or "no dumps to compare"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--impl", action="append", help="implementation name from impls.toml (repeatable; default: all)")
    ap.add_argument("--reference", default="rust-hf")
    ap.add_argument("--model", default=str(HERE.parent / "crates/statembed/testfiles"))
    ap.add_argument("--corpus", default=str(HERE / "corpus/mixed.txt"))
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--normalize", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--rounds", type=int, default=5, help="interleaved subprocess runs per implementation")
    ap.add_argument("--iters", type=int, default=5, help="timed passes over the corpus per run")
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--tol", type=float, default=1e-5, help="max abs embedding difference")
    ap.add_argument("--no-build", action="store_true")
    ap.add_argument("--save", metavar="TAG", help="write results to bench-runs/TAG.json")
    ap.add_argument("--compare", metavar="TAG", help="compare scores with bench-runs/TAG.json")
    ap.add_argument("--score", action="store_true", help="print only the score of the first --impl (0 if incorrect)")
    args = ap.parse_args()

    impls = tomllib.loads((HERE / "impls.toml").read_text())["impls"]
    names = args.impl or list(impls)
    if args.reference not in names and not args.score:
        names.insert(0, args.reference)
    if not args.no_build:
        for n in names:
            build(n, impls[n])

    tmp = Path(tempfile.mkdtemp(prefix="statembed-bench-"))
    texts = Path(args.corpus).read_bytes().count(b"\n")
    runs = {n: [] for n in names}
    dumps = {}
    # Dump outputs from a separate untimed run so that timed runs do no extra work.
    for n in names:
        d = {"emb": tmp / f"{n}.emb", "ids": tmp / f"{n}.ids"}
        r = run_once(impls[n], argparse.Namespace(**{**vars(args), "iters": 1, "warmup": 0}), str(d["emb"]), str(d["ids"]))
        dumps[n] = {k: v for k, v in d.items() if v.exists()}
        dim = r.get("dim", 0)
    for rnd in range(args.rounds):
        for n in names:
            runs[n].append(run_once(impls[n], args))
            print(f"  round {rnd + 1}/{args.rounds} {n}", file=sys.stderr, end="\r")
    print(" " * 60, file=sys.stderr, end="\r")

    ref = dumps.get(args.reference)
    results = {}
    for n in names:
        rs = runs[n]
        total = [it["total_s"] for r in rs for it in r["iters"]]
        tok = [it["tokenize_s"] for r in rs for it in r["iters"] if "tokenize_s" in it]
        ok, msg = (True, "reference") if n == args.reference or not ref else check(ref, dumps[n], dim, args.tol)
        t = statistics.median(total)
        results[n] = {
            "correct": ok, "check": msg, "texts": texts,
            "load_s": statistics.median(r["load_s"] for r in rs),
            "total_s": t, "texts_per_s": texts / t, "score": texts / t if ok else 0.0,
            "tokenize_texts_per_s": texts / statistics.median(tok) if tok else None,
            "rss_mb": statistics.median(r["rss_mb"] for r in rs),
            "spread": (max(total) - min(total)) / t,
        }

    if args.score:
        print(f"{results[names[0]]['score']:.1f}")
        return 0 if results[names[0]]["correct"] else 1

    base = json.loads((RUNS / f"{args.compare}.json").read_text())["results"] if args.compare else {}
    print(f"\n{texts} texts, batch {args.batch}, normalize={args.normalize}, {args.rounds} rounds x {args.iters} iters (medians)\n")
    print(f"{'impl':<14}{'texts/s':>10}{'tokenize/s':>12}{'load ms':>9}{'rss MB':>8}{'spread':>8}  {'vs ' + args.compare if base else '':<10} check")
    for n, r in results.items():
        tk = f"{r['tokenize_texts_per_s']:.0f}" if r["tokenize_texts_per_s"] else "-"
        delta = ""
        if n in base and base[n]["score"] > 0 and r["score"] > 0:
            delta = f"{r['score'] / base[n]['score']:.3f}x"
        print(f"{n:<14}{r['texts_per_s']:>10.0f}{tk:>12}{r['load_s'] * 1e3:>9.1f}{r['rss_mb']:>8.0f}{r['spread']:>7.0%}   {delta:<10} "
              f"{'OK' if r['correct'] else 'FAIL'}: {r['check']}")
    if args.save:
        RUNS.mkdir(exist_ok=True)
        (RUNS / f"{args.save}.json").write_text(json.dumps({"args": vars(args), "results": results}, indent=2))
        print(f"\nsaved bench-runs/{args.save}.json")
    return 0 if all(r["correct"] for r in results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
