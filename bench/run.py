#!/usr/bin/env -S uv run --script
#
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
from array import array
from dataclasses import dataclass
from pathlib import Path
from typing import NotRequired, TypedDict

import tomllib

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "bench-runs"


@dataclass(frozen=True)
class Impl:
    cmd: list[str]
    build: str | None = None


class Iteration(TypedDict):
    total_s: float
    tokenize_s: NotRequired[float]


class Run(TypedDict):
    load_s: float
    dim: int
    iters: list[Iteration]
    rss_mb: float


class Result(TypedDict):
    correct: bool
    check: str
    texts: int
    load_s: float
    total_s: float
    texts_per_s: float
    score: float
    tokenize_texts_per_s: float | None
    rss_mb: float
    p50_ms: float
    p95_ms: float
    p99_ms: float


@dataclass(frozen=True)
class Dumps:
    emb: Path | None
    ids: Path | None


def load_impls() -> dict[str, Impl]:
    spec = tomllib.loads((HERE / "impls.toml").read_text())
    return {name: Impl(**entry) for name, entry in spec["impls"].items()}


def build(name: str, impl: Impl) -> None:
    if impl.build:
        print(f"[build] {name}: {impl.build}", file=sys.stderr)
        subprocess.run(impl.build, shell=True, cwd=HERE, check=True, stdout=sys.stderr)


def command(impl: Impl, args: argparse.Namespace, iters: int, warmup: int) -> list[str]:
    return [
        *impl.cmd,
        "--model",
        args.model,
        "--corpus",
        args.corpus,
        "--batch",
        str(args.batch),
        "--normalize",
        "1" if args.normalize else "0",
        "--iters",
        str(iters),
        "--warmup",
        str(warmup),
    ]


def run_once(cmd: list[str]) -> Run:
    process = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.PIPE, stderr=sys.stderr)
    assert process.stdout is not None
    out = process.stdout.read()
    _, status, usage = os.wait4(process.pid, 0)
    process.returncode = os.waitstatus_to_exitcode(status)
    if process.returncode != 0:
        raise RuntimeError(f"{cmd[0]} exited with {process.returncode}")
    result: Run = json.loads(out.decode().strip().splitlines()[-1])
    if sys.platform == "linux":
        result["rss_mb"] = usage.ru_maxrss / 1024  # Linux reports KiB
    elif sys.platform == "darwin":
        result["rss_mb"] = usage.ru_maxrss / (1024 * 1024)  # Mac reports B
    else:
        raise RuntimeError(f"Platform {sys.platform} not supported")
    return result


def dump(impl: Impl, args: argparse.Namespace, stem: Path) -> tuple[Dumps, int]:
    """Run once without timing and save the output."""
    emb, ids = stem.with_suffix(".emb"), stem.with_suffix(".ids")
    result = run_once([*command(impl, args, 1, 0), "--out-emb", str(emb), "--out-ids", str(ids)])
    return Dumps(emb if emb.exists() else None, ids if ids.exists() else None), result.get("dim", 0)


def read_f32(path: Path) -> array[float]:
    values = array("f")
    values.frombytes(path.read_bytes())
    return values


def check_ids(want: Path, got: Path) -> tuple[bool, str | None]:
    r, g = want.read_text().split("\n"), got.read_text().split("\n")
    if len(r) != len(g):
        return False, f"ids: {len(g)} lines, expected {len(r)}"
    bad = [i for i, (x, y) in enumerate(zip(r, g)) if x != y]
    if not bad:
        return True, None
    i = bad[0]
    return False, f"ids differ in {len(bad)} texts; first at text {i}\n      want {r[i][:100]}\n      got  {g[i][:100]}"


def cosine(u: array[float], v: array[float]) -> float:
    nu, nv = math.sqrt(sum(x * x for x in u)), math.sqrt(sum(x * x for x in v))
    if nu and nv:
        return sum(x * y for x, y in zip(u, v)) / (nu * nv)
    return 1.0 if nu == nv else -1.0


def check(want: Dumps, got: Dumps, dim: int, tol: float) -> tuple[bool, str]:
    """Compare two dumps of the same corpus."""
    messages: list[str] = []
    ok = True
    if want.ids and got.ids:
        ok, message = check_ids(want.ids, got.ids)
        if message:
            messages.append(message)
    if want.emb and got.emb:
        a, b = read_f32(want.emb), read_f32(got.emb)
        if len(a) != len(b):
            return False, f"emb: {len(b)} floats, expected {len(a)}"
        max_abs = max((abs(x - y) for x, y in zip(a, b)), default=0.0)
        min_cos = min((cosine(a[s : s + dim], b[s : s + dim]) for s in range(0, len(a), dim)), default=1.0)
        messages.append(f"emb: max|diff|={max_abs:.2e} min cos={min_cos:.7f}")
        ok = ok and max_abs <= tol
    return ok, "; ".join(messages) or "no dumps to compare"


def percentiles(seconds: list[float]) -> tuple[float, float, float]:
    """Return p50, p95 and p99 in milliseconds."""
    if len(seconds) == 1:
        seconds = seconds * 2
    cuts = statistics.quantiles(seconds, n=100, method="inclusive")
    return cuts[49] * 1e3, cuts[94] * 1e3, cuts[98] * 1e3


def summarize(runs: list[Run], texts: int, correct: bool, message: str) -> Result:
    total = [it["total_s"] for r in runs for it in r["iters"]]
    tokenize = [it["tokenize_s"] for r in runs for it in r["iters"] if "tokenize_s" in it]
    median = statistics.median(total)
    p50, p95, p99 = percentiles(total)
    return Result(
        correct=correct,
        check=message,
        texts=texts,
        load_s=statistics.median(r["load_s"] for r in runs),
        total_s=median,
        texts_per_s=texts / median,
        score=texts / median if correct else 0.0,
        tokenize_texts_per_s=texts / statistics.median(tokenize) if tokenize else None,
        rss_mb=statistics.median(r["rss_mb"] for r in runs),
        p50_ms=p50,
        p95_ms=p95,
        p99_ms=p99,
    )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Compare statembed implementations. See README.md.")
    ap.add_argument("--impl", action="append", help="implementation name from impls.toml (repeatable; default: all)")
    ap.add_argument("--reference", default="rust-hf")
    ap.add_argument("--model", default=str(HERE.parent / "crates/statembed/testfiles"))
    ap.add_argument("--corpus", default=str(HERE / "corpus/mixed.txt"))
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--normalize", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--rounds", type=int, default=1000, help="interleaved subprocess runs per implementation")
    ap.add_argument("--iters", type=int, default=5, help="timed passes over the corpus per run")
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--tol", type=float, default=1e-5, help="max abs embedding difference")
    ap.add_argument("--no-build", action="store_true")
    ap.add_argument("--save", metavar="TAG", help="write results to bench-runs/TAG.json")
    ap.add_argument("--compare", metavar="TAG", help="compare scores with bench-runs/TAG.json")
    ap.add_argument("--score", action="store_true", help="print only the score of the first --impl (0 if incorrect)")
    args = ap.parse_args()
    # The implementations run inside `bench/`, so make the paths absolute.
    args.model, args.corpus = str(Path(args.model).resolve()), str(Path(args.corpus).resolve())
    return args


def report(results: dict[str, Result], base: dict[str, Result], args: argparse.Namespace, texts: int) -> None:
    print(
        f"\n{texts} texts, batch {args.batch}, normalize={args.normalize}, {args.rounds} rounds x {args.iters} iters (medians)\n"
    )
    print(
        f"{'impl':<14}{'texts/s':>10}{'tokenize/s':>12}{'load ms':>9}{'rss MB':>8}{'p50 ms':>9}{'p95 ms':>9}{'p99 ms':>9}  {'vs ' + args.compare if base else '':<10} check"
    )
    for name, r in results.items():
        tokenize = f"{r['tokenize_texts_per_s']:.0f}" if r["tokenize_texts_per_s"] else "-"
        delta = ""
        if name in base and base[name]["score"] > 0 and r["score"] > 0:
            delta = f"{r['score'] / base[name]['score']:.3f}x"
        print(
            f"{name:<14}{r['texts_per_s']:>10.0f}{tokenize:>12}{r['load_s'] * 1e3:>9.1f}{r['rss_mb']:>8.0f}{r['p50_ms']:>9.1f}{r['p95_ms']:>9.1f}{r['p99_ms']:>9.1f}   {delta:<10} "
            f"{'OK' if r['correct'] else 'FAIL'}: {r['check']}"
        )


def main() -> int:
    args = parse_args()
    impls = load_impls()
    names: list[str] = args.impl or list(impls)
    if args.reference not in names and not args.score:
        names.insert(0, args.reference)
    if not args.no_build:
        for name in names:
            build(name, impls[name])

    tmp = Path(tempfile.mkdtemp(prefix="statembed-bench-"))
    texts = Path(args.corpus).read_bytes().count(b"\n")
    dumps: dict[str, Dumps] = {}
    dim = 0
    # A separate run saves the output, so that timed runs do no extra work.
    for name in names:
        dumps[name], dim = dump(impls[name], args, tmp / name)
    runs: dict[str, list[Run]] = {name: [] for name in names}
    for round_ in range(args.rounds):
        for name in names:
            runs[name].append(run_once(command(impls[name], args, args.iters, args.warmup)))
            print(f"  round {round_ + 1}/{args.rounds} {name}", file=sys.stderr, end="\r")
    print(" " * 60, file=sys.stderr, end="\r")

    reference = dumps.get(args.reference)
    results: dict[str, Result] = {}
    for name in names:
        ok, message = True, "reference"
        if name != args.reference and reference:
            ok, message = check(reference, dumps[name], dim, args.tol)
        results[name] = summarize(runs[name], texts, ok, message)

    if args.score:
        print(f"{results[names[0]]['score']:.1f}")
        return 0 if results[names[0]]["correct"] else 1

    base = json.loads((RUNS / f"{args.compare}.json").read_text())["results"] if args.compare else {}
    report(results, base, args, texts)
    if args.save:
        RUNS.mkdir(exist_ok=True)
        (RUNS / f"{args.save}.json").write_text(json.dumps({"args": vars(args), "results": results}, indent=2))
        print(f"\nsaved bench-runs/{args.save}.json")
    return 0 if all(r["correct"] for r in results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
