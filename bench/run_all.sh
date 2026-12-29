#!/usr/bin/env bash
# Run every model on every corpus. Extra arguments go to run.py, for example: --rounds 5
set -euo pipefail

bench="$(cd "$(dirname "$0")" && pwd)"
testfiles="$bench/../crates/statembed/testfiles"
out="$bench/../bench-runs/all.txt"

for dataset in fiqa scidocs trec-covid; do
    [[ -f "$bench/corpus/$dataset.txt" ]] || "$bench/make_beir_corpus.py"
done

mkdir -p "$(dirname "$out")"
: > "$out"

build=""
failed=0
for model in "$testfiles" "$testfiles"/init_benches/*; do
    [[ -f "$model/model.safetensors" ]] || continue
    for corpus in mixed fiqa scidocs trec-covid; do
        for batch in 16 1500; do
            echo -e "\n## $(basename "$model"), $corpus, batch $batch" | tee -a "$out"
            "$bench/run.py" --model "$model" --corpus "$bench/corpus/$corpus.txt" \
                --batch "$batch" --rounds 100 $build "$@" | tee -a "$out" || failed=1
            build="--no-build"
        done
    done
done

echo -e "\nsaved $out"
exit "$failed"
