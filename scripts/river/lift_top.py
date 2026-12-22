"""List the strongest effects in lift.csv: rows whose lift CI excludes 1, with at least MIN_N observations.
Usage: python3 -I lift_top.py [top|order] lift.csv [subset] [evidence] [min_n]"""
import csv, sys

def main(path, subset="全リーチ", evidence="全部", min_n=300):
    rows = [r for r in csv.DictReader(open(path, encoding="utf-8"))
            if r["subset"] == subset and r["evidence"] == evidence and int(r["n"]) >= min_n
            and r["lift_lo"] and (float(r["lift_lo"]) > 1 or float(r["lift_hi"]) < 1)]
    rows.sort(key=lambda r: float(r["lift"]))
    for r in rows:
        print(f"{r['first']}→{r['second']} 当たり{r['tile']}: {float(r['rate'])*100:5.1f}% (n={r['n']}) "
              f"基準 {float(r['base_rate'])*100:5.1f}%  倍率 {float(r['lift']):.2f} [{float(r['lift_lo']):.2f}–{float(r['lift_hi']):.2f}]")



def order_effects(path, subset="全リーチ", evidence="全部", min_n=300):
    """Same pair cut in opposite orders: rate(i→j) / rate(j→i) for each tile, which isolates what the ORDER says
    (the tiles visible in the river are the same). Wald CI on the log risk ratio; rows whose CI excludes 1."""
    import math
    rows = {(r["first"], r["second"], r["tile"]): r for r in csv.DictReader(open(path, encoding="utf-8"))
            if r["subset"] == subset and r["evidence"] == evidence}
    out = []
    for (i, j, t), r in rows.items():
        q = rows.get((j, i, t))
        if not q:
            continue
        k1, n1, k2, n2 = int(r["wins"]), int(r["n"]), int(q["wins"]), int(q["n"])
        if min(n1, n2) < min_n or k1 == 0 or k2 == 0:
            continue
        rr = (k1 / n1) / (k2 / n2)
        se = math.sqrt(1 / k1 - 1 / n1 + 1 / k2 - 1 / n2)
        lo, hi = rr * math.exp(-1.96 * se), rr * math.exp(1.96 * se)
        if lo > 1:
            out.append((rr, f"{i}→{j} と {j}→{i} 当たり{t}: {k1/n1*100:5.1f}% (n={n1}) 対 {k2/n2*100:5.1f}% (n={n2})  "
                            f"比 {rr:.2f} [{lo:.2f}–{hi:.2f}]"))
    for _, line in sorted(out, reverse=True):
        print(line)


if __name__ == "__main__":
    a = sys.argv[1:]
    mode = a.pop(0) if a and a[0] in ("top", "order") else "top"
    fn = main if mode == "top" else order_effects
    fn(a[0], *(a[1:3]), *([int(a[3])] if len(a) > 3 else []))
