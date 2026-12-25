"""Rebuild the README comparison from the archived offline viewer and counts."""
import base64
import csv
import hashlib
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
FRAME = 860


def runs(values):
    mask = np.zeros(360 * 640, bool)
    for start, end in zip(values[::2], values[1::2]):
        mask[start:end] = True
    return mask.reshape(360, 640)


def main():
    html = (ROOT / "GuideTWSI_explorer.html").read_text()
    data = json.loads(html.split('id="records">', 1)[1].split("</script>", 1)[0])
    item = next(r for r in data if r["kind"] == "frame" and r["id"] == FRAME)
    with (OUT / "comparison.csv").open() as fp:
        row = next(r for r in csv.DictReader(fp)
                   if r["kind"] == "frame" and int(r["frame"]) == FRAME)
    photo = plt.imread(io.BytesIO(base64.b64decode(item["src"].split(",")[1])), format="jpg")
    truth = runs(item["truth"])
    empty = np.zeros_like(truth)
    pred = runs(item["candidate"])
    assert item["passGate"] and int(row["base_area"]) == 0
    assert hashlib.sha256(np.packbits(empty).tobytes()).hexdigest() == row["base_digest"]
    assert int(pred.sum()) == int(row["checked_small320_area"])
    assert int((truth & pred).sum()) == int(row["checked_small320_intersection"])
    assert int(truth.sum()) == int(row["gt_area"])
    edge = np.where(truth, np.arange(360)[:, None], -1).max(axis=0)
    assert (edge >= 0).sum() > 600
    error = abs(int(np.where(pred)[0].max()) - int(edge.max()))
    assert error == 2

    navy, gray, teal = "#112F40", "#47606B", "#006961"
    palette = ListedColormap([navy, "#17B59C"])
    fig = plt.figure(figsize=(12, 3.14), dpi=160)
    for i, title in enumerate(("Robot camera", "Original prediction", "Half-size retry")):
        x = 0.005 + i * .335
        ax = fig.add_axes((x, .165, .32, .688))
        if i == 0:
            ax.imshow(photo, interpolation="nearest")
        else:
            ax.imshow(empty if i == 1 else pred, cmap=palette, vmin=0, vmax=1,
                      interpolation="nearest")
            ax.plot(np.ma.masked_less(edge, 0), lw=1.7, color="#ffffff", ls=(0, (4, 3)))
        ax.set_axis_off()
        fig.text(x, .906, title, fontsize=15, color=teal if i == 2 else navy, weight="bold")
        caption = ("Raised bumps on a warning tile", "No paving detected",
                   f"Lowest point off by {error} pixels")[i]
        fig.text(x, .048, caption, color=gray, fontsize=12.7)
    fig.savefig(OUT / "before-after.png", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
