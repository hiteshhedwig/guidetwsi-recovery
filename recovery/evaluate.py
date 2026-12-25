"""Paired offline evaluation. Run from this directory. See SELECTION.md."""
import argparse
import csv
from functools import lru_cache
import hashlib
import json
import os
import platform
import time

import cv2
import numpy as np

from common import (H, W, CACHE, HERE, OUT, WEIGHTS, MODEL_SHA, control, background,
                    digest, frames, image_path, label_path, last, load_model, pair)
from pavements import records, get, ROADS_REV, REV as PAVE_REV
from retry import baseline, detect, proposal, repetition, GATE

SETS = ("dev", "validation", "comparison", "gap", "pavements", "roads")
ARMS = ["base", "low10", "low05", "top10", "checked_top10"]
for suffix in ("", "10"):
    for method in ("small320", "small416", "small512", "gray", "mirror"):
        ARMS += [method + suffix, ("gated" if method == "mirror" else "checked_" + method) + suffix]


def mask_id(mask):
    return hashlib.sha256(np.packbits(mask).tobytes()).hexdigest()


def compare(net, im, device):
    """Reads only the camera image. Share common computations across arms."""
    first = baseline(net, im, device)
    outputs = dict.fromkeys(ARMS, first)
    if first.any():
        return outputs, -1.0
    score = repetition(im)
    ok = score >= GATE
    for conf, name in ((0.10, "low10"), (0.05, "low05")):
        masks, p = detect(net, im, device, conf)
        outputs[name] = np.any(masks, axis=0)
        if name == "low10":
            valid = np.flatnonzero(np.any(masks, axis=(1, 2)))
            if len(valid):
                outputs["top10"] = masks[valid[np.argmax(p[valid])]]
                if ok:
                    outputs["checked_top10"] = outputs["top10"]
    for conf, suffix in ((0.25, ""), (0.10, "10")):
        for size in (320, 416, 512):
            m, _ = proposal(net, im, device, conf, border=0, size=size)
            key = "small" + str(size) + suffix
            outputs[key] = m
            if ok:
                outputs["checked_" + key] = m
        for reflect in (False, True):
            m, _ = proposal(net, im, device, conf, reflect=reflect)
            outputs[("mirror" if reflect else "gray") + suffix] = m
            if ok:
                outputs[("gated" if reflect else "checked_gray") + suffix] = m
    return outputs, score


def centered(im):
    h, w = im.shape[:2]
    tw, th = min(w, round(h * W / H)), min(h, round(w * H / W))
    x, y = (w - tw) // 2, (h - th) // 2
    return cv2.resize(im[y:y+th, x:x+tw], (W, H), interpolation=cv2.INTER_LINEAR)


def samples(role):
    if role in ("pavements", "roads"):
        rows = records(HERE / (role + ".csv"))
        for r in rows:
            im = cv2.imread(str(get(r)))
            yield int(r["idx"]), 0, role, r["category"], -1, -1, centered(im), None
        return
    for i, block in frames(role):
        im, gt = pair(i)
        yield i, block, "frame", "", -1, -1, im, gt
        rect = background(gt)
        if rect:
            x, y, w, h = rect
            assert not gt[max(0,y-12):y+h+12, max(0,x-12):x+w+12].any()
            yield i, block, "crop", "", x, y, control(im, rect), None


def attributes(m, gt):
    return (int(m.sum()), int(np.count_nonzero(m & gt)) if gt is not None else 0,
            last(m), mask_id(m))


def measure(role, i, b, kind, label, x, y, im, gt, outputs, score):
    data = dict(split=role, frame=i, block=b, kind=kind, category=label, left=x, top=y,
                gt_area=int(gt.sum()) if gt is not None else 0,
                gt_edge=last(gt) if gt is not None else -1, texture=score,
                rgb_digest=hashlib.sha256(im.tobytes()).hexdigest())
    if gt is not None:
        assert gt.any()
        data["label_digest"] = mask_id(gt)
    else:
        data["label_digest"] = ""
    unique = {}
    base = outputs["base"]
    for k in ARMS:
        m = outputs[k]
        assert m.shape == (H, W) and m.dtype == bool
        if id(m) not in unique:
            unique[id(m)] = attributes(m, gt)
        area, inter, edge, code = unique[id(m)]
        data.update({k+"_area": area, k+"_intersection": inter, k+"_edge": edge})
        if k in ("base", "gated", "gated10"):
            data[k+"_digest"] = code
    if data["base_area"]:
        assert all(np.array_equal(base, m) for m in outputs.values())
    return data


def run(role, net, device, old):
    start = time.perf_counter()
    path = OUT / (role + ".csv")
    partial = path.with_suffix(".tmp")
    with partial.open("w", newline="") as fp:
        for n, item in enumerate(samples(role), 1):
            i, _, kind, _, _, _, im, gt = item
            outputs, score = compare(net, im, device)
            if kind == "frame" and old is not None:
                np.testing.assert_array_equal(np.packbits(outputs["base"], axis=1), old[i-1,1])
            data = measure(role, *item, outputs, score)
            if n == 1:
                writer = csv.DictWriter(fp, fieldnames=list(data), lineterminator="\n")
                writer.writeheader()
            writer.writerow(data)
            if n % 200 == 0:
                print(role, n, round(time.perf_counter()-start, 1), "s", flush=True)
    partial.replace(path)
    print(role, n, "finished", round(time.perf_counter()-start, 1), "s", flush=True)


def main():
    import torch
    import ultralytics
    args = argparse.ArgumentParser()
    args.add_argument("sets", choices=SETS, nargs="+")
    args.add_argument("--cpu", action="store_true")
    opts = args.parse_args()
    device = "cuda:0" if torch.cuda.is_available() and not opts.cpu else "cpu"
    for line in (HERE / "selection.sha256").read_text().splitlines():
        checksum, filename = line.split()
        assert digest(HERE / filename) == checksum
    net = load_model(device)
    old_path = HERE.parent / "cache" / "predicted.npy"
    old = np.load(old_path, mmap_mode="r") if old_path.exists() else None
    info = dict(python=platform.python_version(), torch=str(torch.__version__),
                ultralytics=ultralytics.__version__, numpy=np.__version__,
                opencv=cv2.__version__, weights=MODEL_SHA,
                gpu=torch.cuda.get_device_name(0) if device != "cpu" else None,
                external=[PAVE_REV, ROADS_REV], pilot_mask_check=old is not None)
    (OUT / "environment.json").write_text(json.dumps(info, indent=2) + "\n")
    im = cv2.imread(str(image_path(frames("dev")[0][0])))
    with torch.inference_mode():
        for _ in range(5):
            baseline(net, im, device)
            proposal(net, im, device, 0.25)
        for role in opts.sets:
            if role in ("comparison", "gap", "pavements", "roads"):
                for line in (HERE / "lock.sha256").read_text().splitlines():
                    checksum, filename = line.split()
                    assert digest(HERE / filename) == checksum
            run(role, net, device, old)


if __name__ == "__main__":
    main()
