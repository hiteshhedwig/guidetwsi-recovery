"""Paired summaries. Export all settings, including unsuccessful ones."""
from statistics import mean, median
from measurements import area, read, save, overlap, score, error, choose, ratio

PRIMARY = "gated"
SECONDARY = "checked_small320"
FOCUS = ("base", "low10", "low05", "small320", SECONDARY, "gray", "mirror", PRIMARY)


def edge_rows(group, rows, arm):
    extra = [r for r in rows if r["kind"]=="frame" and not area(r, "base") and area(r, arm)]
    for name, keep in (("all", lambda y: True), ("interior", lambda y: y<358),
                       ("bottom", lambda y: y>=358)):
        subset = [r for r in extra if keep(int(r["gt_edge"]))]
        delta = [int(r[arm+"_edge"])-int(r["gt_edge"]) for r in subset]
        ae = [abs(x) for x in delta]
        yield dict(sample=group, arm=arm, reference=name, n=len(delta),
                   good=sum(overlap(r,arm)>=.5 for r in subset),
                   within10=sum(x<=10 for x in ae),
                   good_and_within10=sum(overlap(r,arm)>=.5 and error(r,arm)<=10 for r in subset),
                   mean_abs=mean(ae) if ae else None, median_abs=median(ae) if ae else None,
                   max_abs=max(ae, default=None),
                   too_low_by_over20=sum(x>20 for x in delta),
                   too_high_by_over20=sum(x< -20 for x in delta))


def external(name, arm, rows):
    categories = ["all"]+sorted(set(r["category"] for r in rows))
    for category in categories:
        sub = [r for r in rows if category=="all" or r["category"]==category]
        yield dict(source=name, surface=category, arm=arm, n=len(sub),
                   flags=sum(area(r,arm)>0 for r in sub),
                   additional=sum(not area(r,"base") and area(r,arm)>0 for r in sub),
                   gate=sum(float(r["texture"])>=.12 for r in sub))


def analysis(splits, others=None):
    pooling = sorted(sum(splits.values(),[]),key=lambda r:int(r["frame"]))
    arms = [n[:-5] for n in pooling[0] if n.endswith("_area") and n!="gt_area"]
    groups = dict(splits, pooled=pooling)
    rows = [score(data, name, arm) for name, data in groups.items() for arm in arms]
    cmp = groups["comparison"]
    ids = sorted(set(int(t["block"]) for t in cmp))
    blocks, minus, misses, edge = [], [], [], []
    for k in ids:
        part = [t for t in cmp if int(t["block"])==k]
        rest = [t for t in cmp if int(t["block"])!=k]
        for arm in FOCUS:
            blocks.append(score(part, k, arm))
            minus.append(score(rest, k, arm))
    for arm in FOCUS:
        for name in ("comparison", "pooled"):
            edge.extend(edge_rows(name, groups[name], arm))
    for r in cmp:
        if r["kind"]!="frame" or area(r,"base"):
            continue
        d = dict(frame=r["frame"], block=r["block"], gt_edge=r["gt_edge"], texture=r["texture"])
        for arm in FOCUS[1:]:
            d[arm+"_iou"] = overlap(r,arm)
            d[arm+"_delta_y"] = int(r[arm+"_edge"])-int(r["gt_edge"]) if area(r,arm) else None
        misses.append(d)
    result = dict(summary=rows, blocks=blocks, omit_block=minus, edges=edge, misses=misses)
    if others:
        result["external"] = [row for name, data in others.items() for arm in arms
                              for row in external(name, arm, data)]
    return result


def print_summary(rows):
    print("sample       arm                n    fgIoU  gain  empty  added useful  bad  edge>20  extra / crops")
    for r in rows:
        if r["sample"] in ("comparison", "pooled") and r["arm"] in FOCUS:
            print(f"{r['sample']:12} {r['arm']:18} {r['n']:4} {r['iou']*100:6.2f} "
                  f"{r['gain_pp']:5.2f} {r['empty']:5} {r['added']:6} {r['useful']:6} "
                  f"{r['below_10']:5} {r['added_edge_over20']:7} {r['crop_added']:6} / {r['crops']}")


def full():
    splits = {k:read(k) for k in ("dev","validation","comparison","gap")}
    assert choose(splits["validation"])[0]==PRIMARY
    return analysis(splits,{k:read(k) for k in ("pavements","roads")})


if __name__=="__main__":
    outputs = full()
    for k, rows in outputs.items():
        save(k,rows)
    print_summary(outputs["summary"])
