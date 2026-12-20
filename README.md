# miai-eval-actions (draft)

Runs the Miai 4-player duplicate-deal evaluation (AI vs AI only) as shard jobs on GitHub-hosted runners and merges
the results. This repository holds only the workflow and two small scripts. The private harness, the Viewer build
and the model weights are fetched on the runner and kept in this repository's Actions cache; they are never
uploaded as artifacts. The harness has no network code: no online play, no live assistance.

Everything in this public repository's logs and artifacts can be read by anyone:
CPU model, the config, result files (`games.jsonl` final scores and per-hand stats, `manifest.json`, `summary.json`).

## One-time setup (by the owner)

1. Fine-grained personal access token: GitHub → Settings → Developer settings → Personal access tokens →
   Fine-grained tokens → Generate. Repository access: *Only select repositories* → `miai-eval-harness`.
   Permissions: *Contents: Read-only* (nothing else). Short expiry (e.g. 30 days).
2. This repository → Settings → Secrets and variables → Actions → New repository secret: `HARNESS_TOKEN`.

## Run

Actions → miai-eval → Run workflow. Defaults: config `configs/baseline_H_botC_vs_std_botC.toml` (unchanged),
seed units 200 onward (after the local run's 0–199), 20 shards × 75 seed units = 3,000 hanchan.

- `prepare`: CPU check, build/restore, weight SHA-256, 56 fast tests, same-model control (pt diff exactly 0).
- `shard` ×N: plays its seed-unit range with `--workers` = physical cores, verifies, uploads `shard-NNN`.
  A runner without AVX-512 stops at once without playing; re-run failed jobs to get another machine.
  A shard stopped by `--max-minutes` uploads what it has; re-running it resumes from there.
- `merge`: verifies every shard, `summarize --primary miai_C` over all shards, uploads `merged`,
  writes the table to the run summary.

Pinned: Viewer daf1e06, Mikiri 05481ce (v2612), harness fb143f0, numpy 2.5.5, riichienv 0.4.12, safetensors 0.8.0.

The runner's build of `libmikiri_c.so` can differ in bytes from the local run's (4901ea17…). All shards use one
cached build, so they merge without warnings; merging with the local run prints the harness's engine warning.
