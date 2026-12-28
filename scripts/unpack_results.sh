#!/bin/sh
# Decompress the large per-mission result files (kept gzip-compressed in the
# repository to stay below GitHub's file-size limit).
set -e
cd "$(dirname "$0")/.."
gunzip -kf results/*.jsonl.gz results_r2/*.jsonl.gz
# gosc_ext reads these three from results_r2/ as well
for f in noise overhead shared; do cp "results/$f.jsonl" "results_r2/$f.jsonl"; done
echo "results unpacked"
