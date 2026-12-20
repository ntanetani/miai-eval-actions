"""Markdown report for the job summary: coverage, speed, and the numbers the evaluation brief asks for."""
import json
import sys
from pathlib import Path

summary = json.load(open(sys.argv[1], encoding="utf-8"))
shards = Path(sys.argv[2])
expected_units = int(sys.argv[3])

wall = hanchan = 0
cpus = set()
for manifest in shards.glob("shard-*/manifest.json"):
    m = json.loads(manifest.read_text(encoding="utf-8"))
    cpus.add(f"{m['environment']['cpu_model']} ({m['environment']['gemm_isa']})")
for inv in shards.glob("shard-*/invocations.jsonl"):
    for line in inv.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("event") == "end":
            wall = max(wall, row.get("elapsed_s") or 0)

complete = summary["complete_seed_units"]
print(f"## Miai eval: {complete}/{expected_units} seed units complete ({summary['games_in_complete_units']} hanchan)")
if complete != expected_units:
    print(f"**Incomplete:** {expected_units - complete} seed units missing. Re-run the failed shard jobs.")
print(f"\nengines: {summary['run']['engine_sha256s']}  \nCPUs: {sorted(cpus)}\n")
print("| profile | mean diff | 95% CI | p | SD(Δu) | dup. variance ratio |")
print("|---|---|---|---|---|---|")
for name, e in summary["profiles"].items():
    d = e["pt_diff"]
    ci = d.get("ci95") or [None, None]
    fmt = lambda v: "-" if v is None else f"{v:+.3f}"
    print(f"| {name} | {fmt(d.get('mean'))} | [{fmt(ci[0])}, {fmt(ci[1])}] | {d.get('p_value', d.get('p'))} | "
          f"{d.get('sd')} | {e.get('duplicate_variance_ratio')} |")
print("\n```\n" + json.dumps({k: summary[k] for k in ("places", "rates") if k in summary}, ensure_ascii=False, indent=1)
      + "\n```")
