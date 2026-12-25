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

def _low_value(entry):
    """Is a discard a tile normally cut before an isolated 3-7 (or 2/8)? Returns 'dead_honor' (honor with
    2+ other copies already visible), 'honor', 'terminal' (1/9), or None."""
    t = norm(entry["pai"])
    if t in HONORS:
        return "dead_honor" if entry.get("seen", 0) >= 2 else "honor"
    if t[0] in "19":
        return "terminal"
    return None

# ---- "single ryanmen" check (Nozomi, 2026-12-25) ----
# The predicted wait counts only when the declarer's hand holds the predicted two-tile shape on its own: for
# 1→3→47 that is one 5 and one 6 of the suit, with no 4 and no 7 of that suit in the hand (so the 56 is not part of a
# bigger connected block such as 45566 or 334556), and the rest of the hand complete (melds + a pair).
_SUIT_BASE = {"m": 0, "p": 9, "s": 18}

def _counts(hand):
    c = [0] * 34
    for t in hand:
        n = norm(t)
        c[TILE_INDEX[n]] += 1
    return c

TILE_INDEX = {f"{n}{s}": _SUIT_BASE[s] + n - 1 for s in "mps" for n in range(1, 10)}
TILE_INDEX.update({h: 27 + i for i, h in enumerate("ESWNPFC")})

def _mentsu(c, i, need):
    while i < 34 and c[i] == 0:
        i += 1
    if i == 34:
        return need == 0
    if need == 0:
        return False
    if c[i] >= 3:
        c[i] -= 3
        ok = _mentsu(c, i, need - 1)
        c[i] += 3
        if ok:
            return True
    if i < 27 and i % 9 <= 6 and c[i + 1] and c[i + 2]:
        c[i] -= 1; c[i + 1] -= 1; c[i + 2] -= 1
        ok = _mentsu(c, i, need - 1)
        c[i] += 1; c[i + 1] += 1; c[i + 2] += 1
        if ok:
            return True
    return False

def _melds_and_pair(c):
    n = sum(c)
    if n % 3 != 2:
        return False
    for p in range(34):
        if c[p] >= 2:
            c[p] -= 2
            ok = _mentsu(c, 0, (n - 2) // 3)
            c[p] += 2
            if ok:
                return True
    return False

def single_shape(counts, suit, taatsu):
    """Is the two-tile shape `taatsu` (ranks) held alone in this suit, with the rest of the hand complete?"""
    base = _SUIT_BASE[suit]
    lo, hi = min(taatsu), max(taatsu)
    if counts[base + lo - 1] != 1 or counts[base + hi - 1] != 1:
        return False
    if lo > 1 and counts[base + lo - 2]:
        return False
    if hi < 9 and counts[base + hi]:
        return False
    c = list(counts)
    c[base + lo - 1] -= 1; c[base + hi - 1] -= 1
    return _melds_and_pair(c)

def _taatsu(lo, hi):
    step = 1 if hi > lo else -1
    return (lo + 4 * step, lo + 5 * step)

EVIDENCE = ("連続切り", "下位牌の手出しあり", "下位牌のツモ切りのみ", "それ以外のみ", "内側がツモ切り")

def gap_cut(r):
    counts = _counts(r["hand"])
    entries = r["river"]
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
            evidence = dead = None
            if ia is not None and ib is not None and ia < ib:
                pattern = "外→内切り"
                between = entries[ia + 1:ib]
                lows = [(e, _low_value(e)) for e in between if _low_value(e)]
                if entries[ib]["tsumogiri"]:
                    evidence = "内側がツモ切り"
                elif not between:
                    evidence = "連続切り"
                elif any(not e["tsumogiri"] for e, _ in lows):
                    evidence = "下位牌の手出しあり"
                elif lows:
                    evidence = "下位牌のツモ切りのみ"
                else:
                    evidence = "それ以外のみ"
                dead = any(kind == "dead_honor" for _, kind in lows) and not entries[ib]["tsumogiri"]
            elif ia is not None and ib is not None:
                pattern = "内→外切り"
            elif ib is not None:
                pattern = "内のみ"
            elif ia is not None:
                pattern = "外のみ"
            else:
                pattern = "どちらもなし"
            inner_tedashi = ib is not None and not entries[ib]["tsumogiri"]
            predicted = all(t in waits for t in wt)
            single = single_shape(counts, s, _taatsu(lo, hi))
            yield {"orient": orient, "honor": honor_riichi, "pattern": pattern, "evidence": evidence,
                   "inner_tedashi": inner_tedashi, "single": single, "composite": predicted and not single,
                   "dead_honor_between": bool(dead), "outcome": all(t in waits for t in wt)}

def _is_gap(o):
    return o["evidence"] in ("下位牌の手出しあり", "下位牌のツモ切りのみ")

def group_gap(o):
    head = "字牌切りリーチ" if o["honor"] else "数牌切りリーチ"
    p = f"外→内/{o['evidence']}" if o["pattern"] == "外→内切り" else o["pattern"]
    return f"{head}/{p}"

def _gap_extra():
    extra = {f"全リーチ/外→内/{ev}": (lambda o, ev=ev: o["evidence"] == ev) for ev in EVIDENCE}
    extra["全リーチ/外→内/間に2枚見え字牌"] = lambda o: o["dead_honor_between"]
    extra["全リーチ/どちらもなし"] = lambda o: o["pattern"] == "どちらもなし"
    extra["全リーチ（待ち牌が河にない）"] = lambda o: True
    return extra

READS = {
    "gap_cut": {
        "observe": gap_cut, "group": group_gap,
        "outcome": "予想される待ち（例 1→3なら4と7）がすべて当たり牌",
        "reference": "全リーチ/どちらもなし",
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

def gap_report(records, boot=2000, seed=1, mode="waits"):
    """Per gap-cut pattern: rate under the condition vs its own reference, and a pooled observed/expected ratio
    (expected = each observation's own pattern's reference rate). CIs: Wilson for rates, game-cluster
    bootstrap for ratios. Two conditions:
      A: honor-tile riichi with the outer→inner cut   vs  honor-tile riichi with neither tile cut
      B: any riichi with the outer→inner cut and an honor cut after the outer tile  vs  any riichi, neither cut"""
    obs = []
    for r in records:
        for o in gap_cut(r):
            o["game"] = r["game"]
            if mode == "single":  # count only a single shape; composite shapes stay in the denominator
                o["outcome"] = o["single"]
            elif mode == "single_drop":  # drop riichi whose predicted wait comes from a composite shape
                if o["composite"]:
                    continue
                o["outcome"] = o["single"]
            obs.append(o)
    none = lambda o: o["pattern"] == "どちらもなし"
    conds = {f"全リーチ/{ev}": (lambda o, ev=ev: o["evidence"] == ev, none) for ev in EVIDENCE}
    conds["全リーチ/間に2枚見え字牌（内側手出し）"] = (lambda o: o["dead_honor_between"], none)
    conds["全リーチ/本物の間隔切り（下位牌が挟まる・内側手出し）"] = (_is_gap, none)
    conds["字牌切りリーチ/本物の間隔切り"] = (lambda o: o["honor"] and _is_gap(o),
                                             lambda o: o["honor"] and o["pattern"] == "どちらもなし")
    # The comparison a reader actually makes: the inner tile is in the river either way (cut from the hand);
    # does seeing the outer tile cut first, with a real gap, change the odds of the wait beyond it?
    inner_only = lambda o: o["pattern"] == "内のみ" and o["inner_tedashi"]
    conds["内側だけ切った基準/本物の間隔切り"] = (_is_gap, inner_only)
    conds["内側だけ切った基準/連続切り"] = (lambda o: o["evidence"] == "連続切り", inner_only)
    conds["内側だけ切った基準/内→外切り（内側手出し）"] = (lambda o: o["pattern"] == "内→外切り" and o["inner_tedashi"], inner_only)
    conds["内側だけ切った基準/字牌切りリーチの本物の間隔切り"] = (
        lambda o: o["honor"] and _is_gap(o), lambda o: o["honor"] and inner_only(o))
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


def show_gap_report(rep, per_pattern=("全リーチ/本物の間隔切り（下位牌が挟まる・内側手出し）",
                                     "内側だけ切った基準/本物の間隔切り", "内側だけ切った基準/連続切り")):
    print(f"リーチ{rep['riichi']}件 / {rep['games']}半荘。基準 = 同じ色でその2牌をどちらも切っていないリーチ"
          "（「内側だけ切った基準」= 内側の牌だけを手出しで切り、外側は切っていないリーチ）")
    print("合算（実際の数 / 基準の率から期待される数）")
    for key, c in rep["conditions"].items():
        p = c["pooled"]
        lo, hi = p["ci"]
        ci = f"[{lo:.2f}–{hi:.2f}]" if lo is not None else "[—]"
        print(f"  {key:<40} 実際 {p['observed']:>4} / 期待 {p['expected']:7.1f}（n={p['n']:>5}）  比 {p['oe']:.2f} {ci}")
    for key in per_pattern:
        print(f"パターン別: {key}")
        for r in rep["conditions"][key]["rows"]:
            lo, hi = r["ratio_ci"]
            ci = f"[{lo:.2f}–{hi:.2f}]" if lo is not None else "[—]"
            print(f"  {r['pattern']:<9} 条件 {r['k']:>4}/{r['n']:<5} {r['rate'][0]*100 if r['n'] else float('nan'):5.1f}%"
                  f"  基準 {r['ref_k']:>4}/{r['ref_n']:<6} {r['ref_rate'][0]*100 if r['ref_n'] else float('nan'):5.1f}%"
                  f"  比 {r['ratio']:.2f} {ci}")


def shape_counts(records):
    """How many predicted waits come from a single shape vs a composite shape, per pattern."""
    tot = defaultdict(lambda: [0, 0, 0])
    for r in records:
        for o in gap_cut(r):
            t = tot[o["orient"]]
            t[0] += 1
            t[1] += o["single"]
            t[2] += o["composite"]
    print("パターン別の待ちの形（観測数 / 単独形 / 複合形）")
    for *_, orient in GAP_PATTERNS:
        n, sg, cp = tot[orient]
        print(f"  {orient:<9} {n:>7} / 単独 {sg:>5} / 複合 {cp:>5}（予想待ちのうち複合 {cp / (sg + cp) * 100 if sg + cp else 0:.0f}%）")
    n = sum(v[0] for v in tot.values()); sg = sum(v[1] for v in tot.values()); cp = sum(v[2] for v in tot.values())
    print(f"  合計      {n:>7} / 単独 {sg:>5} / 複合 {cp:>5}（予想待ちのうち複合 {cp / (sg + cp) * 100:.0f}%）")


if __name__ == "__main__":
    records = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
    names = sys.argv[2:] or ["gap_report"]
    for name in names:
        if name == "gap_report":
            show_gap_report(gap_report(records))
        elif name in ("single", "single_drop"):
            print({"single": "単独形だけ数える（複合形は母数に残す）", "single_drop": "単独形だけ数える（複合形の立直は母数から外す）"}[name])
            show_gap_report(gap_report(records, mode=name))
        elif name == "shape_counts":
            shape_counts(records)
        else:
            show(analyze(records, name))
