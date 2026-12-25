"""Time and verify the standalone half-size method, batch one. No file I/O timed."""
import argparse
import time
import numpy as np

from common import cv2, load_model, pair, last, OUT
from evaluate import mask_id, samples
import half
from measurements import read, save
from report import SECONDARY
from retry import baseline, GATE


def stats(rows):
    out = []
    for kind in ("frame", "crop"):
        items = [r for r in rows if r["kind"]==kind]
        for role in ("all", "retry", "skip", "original"):
            part = [r for r in items if r["path"]==role or role=="all"]
            if not part:
                continue
            for arm in ("base", "half", "difference"):
                ts = np.array([float(r["half_ms"])-float(r["base_ms"]) if arm=="difference"
                               else float(r[arm+"_ms"]) for r in part])
                out.append(dict(kind=kind, path=role, arm=arm, n=len(part),
                                mean_ms=ts.mean(), median_ms=np.median(ts),
                                p95_ms=np.percentile(ts,95)))
    return out


def main():
    import torch
    p = argparse.ArgumentParser()
    p.add_argument("--cpu",action="store_true")
    p.add_argument("--rounds",type=int,default=3)
    args = p.parse_args()
    use_gpu = torch.cuda.is_available() and not args.cpu
    device = "cuda:0" if use_gpu else "cpu"
    net = load_model(device)

    def sync():
        if use_gpu:
            torch.cuda.synchronize()

    refs = read("comparison")
    results = []
    with torch.inference_mode():
        for k in range(12):
            im, _ = pair(78)
            baseline(net, im, device)
            half.segment(net, im, device)
        for rnd in range(args.rounds):
            for j, item in enumerate(samples("comparison")):
                i, _, kind, _, _, _, im, gt = item
                r = refs[j]
                assert int(r["frame"])==i and r["kind"]==kind
                order = [("base",baseline),("half",half.segment)]
                if (j+rnd)%2:
                    order.reverse()
                path = ("original" if int(r["base_area"]) else
                        ("retry" if float(r["texture"])>=GATE else "skip"))
                entry = dict(repeat=rnd+1, frame=i, kind=kind, path=path,
                             first=order[0][0], base_ms=0., half_ms=0.)
                masks = {}
                for key, fn in order:
                    sync()
                    t = time.perf_counter_ns()
                    m = fn(net, im, device)
                    sync()
                    entry[key+"_ms"] = (time.perf_counter_ns()-t)*1e-6
                    masks[key] = m
                assert mask_id(masks["base"])==r["base_digest"]
                if path!="retry":
                    np.testing.assert_array_equal(masks["base"],masks["half"])
                m = masks["half"]
                assert int(m.sum())==int(r[SECONDARY+"_area"])
                assert last(m)==int(r[SECONDARY+"_edge"])
                if gt is not None:
                    assert int((m & gt).sum())==int(r[SECONDARY+"_intersection"])
                entry["digest"] = mask_id(m)
                if rnd:
                    assert entry["digest"]==results[j]["digest"]
                results.append(entry)
            assert j+1==len(refs)
            print("Round",rnd+1,"verified",len(refs),"paired outputs",flush=True)
    save("latency_frames",results)
    aggr = stats(results)
    save("latency",aggr)
    for r in aggr:
        if r["path"]=="all":
            print(r)


if __name__=="__main__":
    main()
