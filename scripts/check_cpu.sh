#!/usr/bin/env bash
# Print the CPU, stop when AVX-512 is missing (speed and bit-identical numerics assume it), and export the
# physical core count (not SMT vCPUs) as the worker count.
set -euo pipefail
lscpu | grep -E 'Model name|Socket|Core\(s\)|Thread\(s\)|^CPU\(s\)' || true
[ "$(uname -m)" = "x86_64" ] || { echo "::error::not x86-64"; exit 1; }
physical=$(lscpu -p=Core,Socket | grep -v '^#' | sort -u | wc -l)
model=$(lscpu | sed -n 's/^Model name:[[:space:]]*//p' | head -1)
if grep -qw avx512f /proc/cpuinfo; then avx512=yes; else avx512=no; fi
echo "workers=$physical" >> "$GITHUB_OUTPUT"
echo "CPU: $model / physical cores $physical / AVX-512 $avx512" | tee -a "$GITHUB_STEP_SUMMARY"
if [ "${REQUIRE_AVX512:-true}" = "true" ] && [ "$avx512" != "yes" ]; then
  echo "::error::This runner ($model) has no AVX-512. Nothing was played. Re-run this job to get another machine."
  exit 1
fi
