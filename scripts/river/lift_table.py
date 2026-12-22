"""Lift table: for every ordered same-suit discard pair (i cut before j) and every tile t of that suit,
how often t is a winning tile of the riichi, against the baseline of all riichi where t is not in the
declarer's own river. Suits are pooled (m/p/s). Also written for honor-tile riichi only.

Usage: python3 -I lift_table.py riichi.jsonl out.csv
Pairs are also split by what lies between the two cuts ("evidence", same rule as reads.py):
連続切り / 下位牌の手出しあり / 下位牌のツモ切りのみ / それ以外のみ / 内側がツモ切り (second tile tsumogiri),
plus 全部 (all). A lower-value tile = an honor or a 1/9.
Columns: subset, evidence, first, second, tile, n, wins, rate, ci_lo, ci_hi, base_n, base_rate, lift, lift_lo, lift_hi
(lift CI = Wilson CI of the rate divided by the baseline rate; the baseline is large enough to ignore its error)
"""
import csv, json, math, sys
from collections import defaultdict

HONORS = set("ESWNPFC")

def norm(p):
    return p[:2] if p.endswith("r") else p

def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)

def low_value(entry):
    t = norm(entry["pai"])
    return t in HONORS or t[0] in "19"

def evidence(entries, ia, ib):
    if entries[ib]["tsumogiri"]:
        return "内側がツモ切り"
    between = entries[ia + 1:ib]
    if not between:
        return "連続切り"
    lows = [e for e in between if low_value(e)]
    if any(not e["tsumogiri"] for e in lows):
        return "下位牌の手出しあり"
    if lows:
        return "下位牌のツモ切りのみ"
    return "それ以外のみ"

def main(src, dst):
    cell = defaultdict(lambda: [0, 0])  # (subset, i, j, t) -> [wins, n]
    base = defaultdict(lambda: [0, 0])  # (subset, t)
    for line in open(src):
        if not line.strip():
            continue
        r = json.loads(line)
        river = [norm(x["pai"]) for x in r["river"]]
        waits = set(r["waits"])
        subsets = ["全リーチ"] + (["字牌切りリーチ"] if norm(r["riichi_tile"]) in HONORS else [])
        for s in "mps":
            first = {}
            for pos, t in enumerate(river):
                if t[1:] == s and t not in first:
                    first[t] = pos
            nums = {int(t[0]): p for t, p in first.items()}
            pairs = [(i, j, evidence(r["river"], nums[i], nums[j]))
                     for i in nums for j in nums if i != j and nums[i] < nums[j]]
            for t in range(1, 10):
                name = f"{t}{s}"
                if name in first:
                    continue
                hit = name in waits
                for sub in subsets:
                    b = base[(sub, t)]; b[0] += hit; b[1] += 1
                    for i, j, ev in pairs:
                        for e in ("全部", ev):
                            c = cell[(sub, e, i, j, t)]; c[0] += hit; c[1] += 1
    with open(dst, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["subset", "evidence", "first", "second", "tile", "n", "wins", "rate", "ci_lo", "ci_hi",
                    "base_n", "base_rate", "lift", "lift_lo", "lift_hi"])
        for (sub, ev, i, j, t), (k, n) in sorted(cell.items()):
            bk, bn = base[(sub, t)]
            br = bk / bn if bn else float("nan")
            p, lo, hi = wilson(k, n)
            lift = p / br if br else float("nan")
            w.writerow([sub, ev, i, j, t, n, k, f"{p:.4f}", f"{lo:.4f}", f"{hi:.4f}", bn, f"{br:.4f}",
                        f"{lift:.3f}", f"{lo / br:.3f}" if br else "", f"{hi / br:.3f}" if br else ""])

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
