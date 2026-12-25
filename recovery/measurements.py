"""Metrics computed entirely from exported integer counts, with no ML dependencies."""
import csv
from statistics import mean, median
from split import HERE, OUT


def read(name):
    with (OUT / (name + ".csv")).open(newline="") as fp:
        return list(csv.DictReader(fp))


def save(name, rows):
    rows = list(rows)
    with (OUT / (name + ".csv")).open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def area(r, arm):
    return int(r[arm+"_area"])


def overlap(r, arm):
    hit = int(r[arm+"_intersection"])
    return hit / (int(r["gt_area"]) + area(r, arm) - hit)


def error(r, arm):
    assert area(r, arm) and int(r["gt_edge"]) >= 0
    return abs(int(r[arm+"_edge"]) - int(r["gt_edge"]))


def ratio(x, y):
    return x/y if y else None


def score(rows, tag, arm):
    frames = [r for r in rows if r["kind"] == "frame"]
    missed = [r for r in frames if not area(r, "base")]
    accepted = [r for r in missed if area(r, arm)]
    good = [r for r in accepted if overlap(r, arm) >= 0.5]
    errors = [error(r, arm) for r in accepted]
    crops = [r for r in rows if r["kind"] == "crop"]
    clear = [r for r in crops if not area(r, "base")]
    return dict(
        sample=tag, arm=arm, n=len(frames),
        iou=mean(overlap(r, arm) for r in frames),
        gain_pp=100*mean(overlap(r, arm)-overlap(r, "base") for r in frames),
        recall=mean(int(r[arm+"_intersection"])/int(r["gt_area"]) for r in frames),
        original_empty=len(missed), empty=sum(not area(r, arm) for r in frames),
        added=len(accepted), useful=len(good), recovered_fraction=ratio(len(good),len(missed)),
        below_10=sum(overlap(r, arm)<0.1 for r in accepted),
        useful_edge10=sum(error(r, arm)<=10 for r in good),
        added_edge_mae=mean(errors) if errors else None,
        added_edge_median=median(errors) if errors else None,
        added_edge_over20=sum(e>20 for e in errors),
        total_good=sum(overlap(r, arm)>=0.5 for r in frames),
        crops=len(crops), original_clear=len(clear),
        crop_fired=sum(bool(area(r, arm)) for r in crops),
        crop_added=sum(bool(area(r, arm)) for r in clear),
        frame_gate=sum(float(r["texture"])>=.12 for r in missed),
        crop_gate=sum(float(r["texture"])>=.12 for r in clear),
    )


def choose(rows):
    a, b = [score(rows, "validation", k) for k in ("gated", "gated10")]
    enough = a["original_empty"] > 0 and (b["useful"]-a["useful"])*10 >= a["original_empty"]
    no_extra = all(b[k] <= a[k] for k in ("crop_added", "below_10", "added_edge_over20"))
    return ("gated10" if enough and no_extra else "gated"), [a,b]


if __name__ == "__main__":
    arm, stats = choose(read("validation"))
    print(*stats, sep="\n")
    print("Selected", arm)
