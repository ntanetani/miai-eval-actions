"""Extract one record per riichi declaration from miai-eval full logs (save_logs = "all").

Each record: who declared, when, the declarer's own river before the declaration (order, tsumogiri flag,
whether the tile was called away), the declaration tile, the concealed hand and its waits right after the
declaration discard (computed from the hand, so un-won riichi are included), and how the hand ended.

Usage: python3 -I extract_riichi.py RUN_DIR [RUN_DIR ...] > riichi.jsonl
RUN_DIR holds games.jsonl and logs/*.jsonl.gz.
"""
import gzip, json, sys
from pathlib import Path

TILES = [f"{n}{s}" for s in "mps" for n in range(1, 10)] + ["E", "S", "W", "N", "P", "F", "C"]
IDX = {t: i for i, t in enumerate(TILES)}

def tid(name):
    return IDX[name[:2] if name.endswith("r") else name]

def _mentsu(c, i, need):
    # can counts c (34) be split into `need` mentsu? (no pair)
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

def complete(c, melds):
    n = sum(c)
    need = (n - 2) // 3
    if need + melds != 4 or n != 3 * need + 2:
        return False
    for p in range(34):
        if c[p] >= 2:
            c[p] -= 2
            ok = _mentsu(c, 0, need)
            c[p] += 2
            if ok:
                return True
    if melds == 0 and n == 14:
        if sum(1 for x in c if x == 2) == 7:
            return True
        yao = [0, 8, 9, 17, 18, 26] + list(range(27, 34))
        if all(c[y] >= 1 for y in yao) and sum(c[y] for y in yao) == 14:
            return True
    return False

def waits(counts, melds):
    out = []
    for t in range(34):
        if counts[t] >= 4:
            continue
        counts[t] += 1
        if complete(counts, melds):
            out.append(TILES[t])
        counts[t] -= 1
    return out

def load_sides(run_dir):
    sides = {}
    games = Path(run_dir) / "games.jsonl"
    if games.exists():
        for line in games.read_text().splitlines():
            if line.strip():
                g = json.loads(line)
                sides[g["key"].replace(":", "_")] = g["sides"]
    return sides

def process_game(path, sides):
    key = path.name.replace(".jsonl.gz", "")
    side_of = sides.get(key)
    events = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                events.extend(json.loads(line))
    hand = None
    for e in events:
        t = e["type"]
        if t == "start_kyoku":
            hand = {
                "info": {k: e[k] for k in ("bakaze", "kyoku", "honba", "oya")},
                "dora": [e["dora_marker"]],
                "tehai": [[tid(x) for x in th] for th in e["tehais"]],
                "melds": [0] * 4, "open": [False] * 4,
                "river": [[] for _ in range(4)],
                "reach_pending": [False] * 4, "records": [], "last_discard": None,
                "discards_total": 0,
                "seen": [0] * 34,  # copies publicly visible: rivers, meld tiles, dora indicators
            }
            hand["seen"][tid(e["dora_marker"])] += 1
        elif hand is None:
            continue
        elif t == "tsumo":
            hand["tehai"][e["actor"]].append(tid(e["pai"]))
        elif t == "dahai":
            a = e["actor"]
            hand["tehai"][a].remove(tid(e["pai"]))
            hand["discards_total"] += 1
            entry = {"pai": e["pai"], "tsumogiri": bool(e.get("tsumogiri")), "called": False,
                     "seen": hand["seen"][tid(e["pai"])],  # other copies visible before this discard
                     "after_riichi": any(r["actor"] == a for r in hand["records"])}
            hand["river"][a].append(entry)
            hand["seen"][tid(e["pai"])] += 1
            hand["last_discard"] = (a, len(hand["river"][a]) - 1)
            if hand["reach_pending"][a]:
                hand["reach_pending"][a] = False
                c = [0] * 34
                for x in hand["tehai"][a]:
                    c[x] += 1
                prior = hand["river"][a][:-1]
                rec = {
                    "game": key, "seat": a, "side": side_of[a] if side_of else None, **hand["info"],
                    "dora_markers": list(hand["dora"]),
                    "junme": len(hand["river"][a]),  # own discards including the declaration tile
                    "river": [dict(r) for r in prior],
                    "riichi_tile": e["pai"], "riichi_tsumogiri": bool(e.get("tsumogiri")),
                    "ankans": hand["melds"][a],
                    "hand": sorted(TILES[x] for x in hand["tehai"][a]),
                    "waits": waits(c, hand["melds"][a]),
                    "other_rivers": {str(s): [r["pai"] for r in hand["river"][s]] for s in range(4) if s != a},
                    "other_riichi": [r["seat"] for r in hand["records"]],
                    "result": None,
                }
                hand["records"].append(rec)
                rec["actor"] = a
        elif t in ("chi", "pon", "daiminkan"):
            a = e["actor"]
            for x in e["consumed"]:
                hand["tehai"][a].remove(tid(x))
                hand["seen"][tid(x)] += 1
            hand["melds"][a] += 1
            hand["open"][a] = True
            if hand["last_discard"]:
                s, i = hand["last_discard"]
                hand["river"][s][i]["called"] = True
        elif t == "ankan":
            a = e["actor"]
            for x in e["consumed"]:
                hand["tehai"][a].remove(tid(x))
                hand["seen"][tid(x)] += 1
            hand["melds"][a] += 1
        elif t == "kakan":
            hand["tehai"][e["actor"]].remove(tid(e["pai"]))
            hand["seen"][tid(e["pai"])] += 1
        elif t == "dora":
            hand["dora"].append(e["dora_marker"])
            hand["seen"][tid(e["dora_marker"])] += 1
        elif t == "reach":
            hand["reach_pending"][e["actor"]] = True
        elif t == "hora":
            for rec in hand["records"]:
                if rec["actor"] == e["actor"]:
                    rec["result"] = {"win": True, "tsumo": e["actor"] == e["target"], "pai": e["pai"],
                                     "target": e["target"]}
                elif rec["result"] is None and e["target"] == rec["actor"] and e["actor"] != e["target"]:
                    rec["result"] = {"win": False, "deal_in": True}
        elif t == "ryukyoku":
            for rec in hand["records"]:
                if rec["result"] is None:
                    rec["result"] = {"win": False, "draw": e.get("reason")}
        elif t == "end_kyoku":
            for rec in hand["records"]:
                rec.pop("actor", None)
                if rec["result"] is None:
                    rec["result"] = {"win": False, "other": True}
                yield rec
            hand = None

def main():
    n = 0
    for run_dir in sys.argv[1:]:
        sides = load_sides(run_dir)
        for path in sorted((Path(run_dir) / "logs").glob("*.jsonl.gz")):
            for rec in process_game(path, sides):
                sys.stdout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n += 1
    print(f"{n} riichi records", file=sys.stderr)

if __name__ == "__main__":
    main()
