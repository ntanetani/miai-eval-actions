"""Fail unless every scoring profile's mean pt difference is exactly 0 (same-model control)."""
import json
import sys

summary = json.load(open(sys.argv[1], encoding="utf-8"))
bad = {name: entry["pt_diff"]["mean"] for name, entry in summary["profiles"].items() if entry["pt_diff"]["mean"] != 0}
print("pt diff per profile:", {name: entry["pt_diff"]["mean"] for name, entry in summary["profiles"].items()})
if bad or summary["complete_seed_units"] < 1:
    sys.exit(f"same-model control is not exactly 0: {bad}")
