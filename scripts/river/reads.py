"""Test human river-reading heuristics on riichi records from extract_riichi.py.

A heuristic is an "observation" function: for one riichi record it yields zero or more observations
(dicts with a group label and an outcome bool). analyze() then reports the outcome rate per group with
Wilson 95% CIs, and the rate ratio of each group against a reference group with a game-cluster bootstrap CI.
Add a new read by writing another observation function and registering it in READS.

Usage: python3 -I reads.py riichi.jsonl [read-name]
"""
import json, math, random, sys
from collections import defaultdict

HONORS = set("ESWNPFC")

def norm(p):
    return p[:2] if p.endswith("r") else p

def pre_river(r):
    """The declarer's own discards before the declaration tile, as normalized tile names in order."""
    return [norm(x["pai"]) for x in r["river"]]

def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h

# ---- read 1: gap cut (1→3, 2→4, and mirrors 9→7, 8→6) -> the suji wait beyond it (47, 58, 36, 25) is rare ----
# Logic (Nozomi): 35 -> cut 3 -> draw 6 -> 56 gives a 47 wait, but a player holding 135 would cut an honor,
# not the 1. So "1 cut, later 3 cut" (with an honor still held when the 1 went) argues against 47.
def _gap_patterns():
    """Every ordered gap cut a -> a±2 with the wait it is said to deny: (a±2, a±4) -> cut a±2 -> draw a±5
    -> ryanmen (a±4, a±5) waiting a±3 / a±6. When a±6 is off the board the shape is a penchan on a±3."""
    out = []
    for a in range(1, 10):
        for d in (2, -2):
            b = a + d
            if not 1 <= b <= 9:
                continue
            step = 1 if d > 0 else -1
            if not 1 <= a + 5 * step <= 9:
                continue  # the drawn tile would be off the board: no such shape
            waits = [w for w in (a + 3 * step, a + 6 * step) if 1 <= w <= 9]
            out.append((a, b, tuple(waits), f"{a}→{b}→{''.join(map(str, sorted(waits)))}"))
    return tuple(out)

GAP_PATTERNS = _gap_patterns()

def gap_cut(r):
    river = pre_river(r)
    honor_riichi = norm(r["riichi_tile"]) in HONORS
    waits = set(r["waits"])
    for s in "mps":
        for lo, hi, ws, orient in GAP_PATTERNS:
            a, b = f"{lo}{s}", f"{hi}{s}"
            wt = [f"{w}{s}" for w in ws]
            if any(t in river for t in wt):
                continue  # a wait tile is already in the own river (furiten): leave these out
            ia = river.index(a) if a in river else None
            ib = river.index(b) if b in river else None
            if ia is not None and ib is not None and ia < ib:
                pattern = "外→内切り" if ib - ia > 1 else "外→内連続切り"
            elif ia is not None and ib is not None:
                pattern = "内→外切り"
            elif ib is not None:
                pattern = "内のみ"
            elif ia is not None:
                pattern = "外のみ"
            else:
                pattern = "どちらもなし"
            # the user's logic: when the outer tile was cut the player still held an honor
            # (an honor is cut later, the riichi tile included)
            later = river[ia + 1:] + [norm(r["riichi_tile"])] if ia is not None else []
            honor_after = any(t in HONORS for t in later)
            yield {"orient": orient, "honor": honor_riichi, "pattern": pattern, "honor_after_outer": honor_after,
                   "outcome": all(t in waits for t in wt)}

def _is_gap(o):
    return o["pattern"] in ("外→内切り", "外→内連続切り")

def group_gap(o):
    head = "字牌切りリーチ" if o["honor"] else "数牌切りリーチ"
    p = "外→内切りあり" if _is_gap(o) else o["pattern"]
    return f"{head}/{p}"

def _gap_extra():
    extra = {
        "字牌切りリーチ/外→内（間に他の牌）": lambda o: o["honor"] and o["pattern"] == "外→内切り",
        "字牌切りリーチ/外→内（連続）": lambda o: o["honor"] and o["pattern"] == "外→内連続切り",
        "全リーチ/外→内切りあり": _is_gap,
        "全リーチ/外→内＋外の後に字牌切り": lambda o: _is_gap(o) and o["honor_after_outer"],
        "全リーチ/外→内＋外の後に字牌なし": lambda o: _is_gap(o) and not o["honor_after_outer"],
        "全リーチ/どちらもなし": lambda o: o["pattern"] == "どちらもなし",
        "全リーチ（待ち牌が河にない）": lambda o: True,
    }
    for *_, orient in GAP_PATTERNS:
        extra[f"[{orient}] 字牌切りリーチ/外→内切りあり"] = lambda o, k=orient: o["orient"] == k and o["honor"] and _is_gap(o)
        extra[f"[{orient}] 字牌切りリーチ/どちらもなし"] = lambda o, k=orient: o["orient"] == k and o["honor"] and o["pattern"] == "どちらもなし"
        extra[f"[{orient}] 全リーチ/外→内＋外の後に字牌切り"] = lambda o, k=orient: o["orient"] == k and _is_gap(o) and o["honor_after_outer"]
        extra[f"[{orient}] 全リーチ/どちらもなし"] = lambda o, k=orient: o["orient"] == k and o["pattern"] == "どちらもなし"
    return extra

READS = {
    "gap_cut": {
        "observe": gap_cut, "group": group_gap,
        "outcome": "予想される待ち（例 1→3なら4と7）がすべて当たり牌",
        "reference": "字牌切りリーチ/どちらもなし",
        "extra_groups": _gap_extra(),
    },
}

def analyze(records, name, boot=2000, seed=1):
    spec = READS[name]
    obs = []
    for r in records:
        for o in spec["observe"](r):
            o["game"] = r["game"]
            o["side"] = r.get("side")
            obs.append(o)
    groups = defaultdict(list)
    for o in obs:
        groups[spec["group"](o)].append(o)
    for label, pred in spec.get("extra_groups", {}).items():
        groups[label] = [o for o in obs if pred(o)]
    ref = spec["reference"]
    games = sorted({o["game"] for o in obs})
    rng = random.Random(seed)
    by_game = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for label, items in groups.items():
        for o in items:
            cell = by_game[o["game"]][label]
            cell[0] += o["outcome"]; cell[1] += 1
    def rate(sample, label):
        k = n = 0
        for g in sample:
            c = by_game[g].get(label)
            if c:
                k += c[0]; n += c[1]
        return k / n if n else float("nan")
    boots = [[rng.choice(games) for _ in games] for _ in range(boot)]
    rows = []
    for label in sorted(groups, key=lambda l: (l != ref, l)):
        items = groups[label]
        k = sum(o["outcome"] for o in items); n = len(items)
        p, lo, hi = wilson(k, n)
        ratio = lo_r = hi_r = None
        if label != ref and n and groups[ref]:
            ref_p = sum(o["outcome"] for o in groups[ref]) / len(groups[ref])
            ratio = p / ref_p if ref_p else None
            rs = sorted(rate(b, label) / rate(b, ref) for b in boots
                        if rate(b, ref) > 0 and not math.isnan(rate(b, label)))
            if rs:
                lo_r, hi_r = rs[int(0.025 * len(rs))], rs[int(0.975 * len(rs)) - 1]
        rows.append({"group": label, "n": n, "k": k, "rate": p, "ci": [lo, hi],
                     "ratio_vs_ref": ratio, "ratio_ci": [lo_r, hi_r]})
    return {"read": name, "outcome": spec["outcome"], "reference": ref, "observations": len(obs),
            "riichi": len(records), "games": len(games), "rows": rows}

def show(result):
    print(f"{result['read']}: 結果={result['outcome']}  リーチ{result['riichi']}件 / 観測{result['observations']}件 / {result['games']}半荘")
    for r in result["rows"]:
        ci = f"[{r['ci'][0]*100:5.1f}–{r['ci'][1]*100:5.1f}]" if r["n"] else ""
        ratio = ""
        if r["ratio_vs_ref"] is not None and r["ratio_ci"][0] is not None:
            ratio = f"  比 {r['ratio_vs_ref']:.2f} [{r['ratio_ci'][0]:.2f}–{r['ratio_ci'][1]:.2f}]"
        print(f"  {r['group']:<34} n={r['n']:>6} {r['rate']*100 if r['n'] else float('nan'):5.1f}% {ci}{ratio}")

def gap_report(records, boot=2000, seed=1):
    """Per gap-cut pattern: rate under the condition vs its own reference, and a pooled observed/expected ratio
    (expected = each observation's own pattern's reference rate). CIs: Wilson for rates, game-cluster
    bootstrap for ratios. Two conditions:
      A: honor-tile riichi with the outer→inner cut   vs  honor-tile riichi with neither tile cut
      B: any riichi with the outer→inner cut and an honor cut after the outer tile  vs  any riichi, neither cut"""
    obs = []
    for r in records:
        for o in gap_cut(r):
            o["game"] = r["game"]
            obs.append(o)
    conds = {
        "A": (lambda o: o["honor"] and _is_gap(o), lambda o: o["honor"] and o["pattern"] == "どちらもなし"),
        "B": (lambda o: _is_gap(o) and o["honor_after_outer"], lambda o: o["pattern"] == "どちらもなし"),
    }
    games = sorted({o["game"] for o in obs})
    gi = {g: i for i, g in enumerate(games)}
    rng = random.Random(seed)
    samples = [[rng.randrange(len(games)) for _ in games] for _ in range(boot)]
    out = {}
    for name, (cond, ref) in conds.items():
        # per-game tallies: per pattern [cond_k, cond_n, ref_k, ref_n]
        tally = defaultdict(lambda: defaultdict(lambda: [0, 0, 0, 0]))
        for o in obs:
            t = tally[gi[o["game"]]][o["orient"]]
            if cond(o):
                t[0] += o["outcome"]; t[1] += 1
            if ref(o):
                t[2] += o["outcome"]; t[3] += 1
        def stats(sample):
            agg = defaultdict(lambda: [0, 0, 0, 0])
            for g in sample:
                for k, v in tally[g].items():
                    a = agg[k]
                    for i in range(4):
                        a[i] += v[i]
            per = {}
            O = E = 0.0
            for k, (ck, cn, rk, rn) in agg.items():
                rr = rk / rn if rn else float("nan")
                per[k] = (ck / cn if cn else float("nan")) / rr if rn and rk else float("nan")
                if cn and rn:
                    O += ck; E += cn * rr
            return per, (O / E if E else float("nan"))
        full = defaultdict(lambda: [0, 0, 0, 0])
        for g in range(len(games)):
            for k, v in tally[g].items():
                for i in range(4):
                    full[k][i] += v[i]
        per_full, pooled = stats(range(len(games)))
        boots = [stats(s) for s in samples]
        def ci(vals):
            vals = sorted(v for v in vals if not math.isnan(v))
            if len(vals) < boot * 0.5:
                return (None, None)
            return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]
        rows = []
        for *_, orient in GAP_PATTERNS:
            ck, cn, rk, rn = full[orient]
            rows.append({"pattern": orient, "n": cn, "k": ck, "rate": wilson(ck, cn), "ref_n": rn, "ref_k": rk,
                         "ref_rate": wilson(rk, rn), "ratio": per_full.get(orient, float("nan")),
                         "ratio_ci": ci([b[0].get(orient, float("nan")) for b in boots])})
        n_all = sum(full[k][1] for k in full); k_all = sum(full[k][0] for k in full)
        E = sum(full[k][1] * (full[k][2] / full[k][3]) for k in full if full[k][3])
        out[name] = {"rows": rows, "pooled": {"n": n_all, "observed": k_all, "expected": E, "oe": pooled,
                                               "ci": ci([b[1] for b in boots])}}
    return {"riichi": len(records), "games": len(games), "conditions": out}


def show_gap_report(rep):
    names = {"A": "A: 字牌切りリーチ＋外→内の間隔切り（基準: 字牌切りリーチでどちらも切っていない）",
             "B": "B: 外→内の間隔切り＋外の後に字牌を切った（基準: どちらも切っていない全リーチ）"}
    print(f"リーチ{rep['riichi']}件 / {rep['games']}半荘")
    for key, c in rep["conditions"].items():
        print(names[key])
        for r in c["rows"]:
            lo, hi = r["ratio_ci"]
            ci = f"[{lo:.2f}–{hi:.2f}]" if lo is not None else "[—]"
            print(f"  {r['pattern']:<9} 条件 {r['k']:>4}/{r['n']:<5} {r['rate'][0]*100 if r['n'] else float('nan'):5.1f}%"
                  f"  基準 {r['ref_k']:>4}/{r['ref_n']:<6} {r['ref_rate'][0]*100 if r['ref_n'] else float('nan'):5.1f}%"
                  f"  比 {r['ratio']:.2f} {ci}")
        p = c["pooled"]
        lo, hi = p["ci"]
        ci = f"[{lo:.2f}–{hi:.2f}]" if lo is not None else "[—]"
        print(f"  合算: 実際 {p['observed']} / 期待 {p['expected']:.1f}（n={p['n']}）  比 {p['oe']:.2f} {ci}")


if __name__ == "__main__":
    records = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
    names = sys.argv[2:] or ["gap_report"]
    for name in names:
        if name == "gap_report":
            show_gap_report(gap_report(records))
        else:
            show(analyze(records, name))
