"""Build local evidence for all empty positive frames and six crop diagnostics."""
import base64
import json
import numpy as np
from common import (pair, background, control, image_path, load_model, cv2, CACHE,
                    HERE, last, H, W)
from evaluate import mask_id
from measurements import area, read, overlap
from report import SECONDARY
from retry import proposal, GATE, baseline, repetition


def encode(mask):
    # Half-open runs of true pixels, C order.
    changes = np.flatnonzero(np.diff(np.r_[False, mask.ravel(), False]))
    assert len(changes)%2==0
    assert int((changes[1::2]-changes[::2]).sum())==int(mask.sum())
    return changes.tolist()


def image_uri(data, mime="jpeg"):
    return f"data:image/{mime};base64," + base64.b64encode(data).decode("ascii")


def get_examples():
    import torch
    gpu = "cuda:0" if torch.cuda.is_available() else "cpu"
    net = load_model()
    rows = read("comparison")
    out = []
    lookup = {(int(r["frame"]),r["kind"]):r["digest"] for r in read("latency_frames")}
    for r in rows:
        i, kind = int(r["frame"]), r["kind"]
        if area(r,"base") or (kind=="crop" and not area(r,"small320")):
            continue
        im, gt = pair(i)
        if kind=="crop":
            im = control(im,background(gt))
            gt = np.zeros((H,W), bool)
            src = image_uri(cv2.imencode(".png", im)[1].tobytes(), "png")
        else:
            src = image_uri(image_path(i).read_bytes())
        first = baseline(net, im, gpu)
        assert not first.any()
        score = repetition(im)
        assert abs(score-float(r["texture"])) < 1e-5
        # Run the 320 control even when the live texture check would skip it.
        raw, conf = proposal(net, im, gpu, .25, border=0, size=320)
        pred = raw if score>=GATE else first
        assert mask_id(pred)==lookup[i,kind]
        assert int(raw.sum())==area(r,"small320")
        assert int((raw & gt).sum())==int(r["small320_intersection"])
        assert last(raw)==int(r["small320_edge"])
        assert int((pred & gt).sum())==int(r[SECONDARY+"_intersection"])
        np.savez_compressed(CACHE/f"{kind}_{i}.npz", gt=gt, pred=pred, raw=raw)
        out.append(dict(id=i,kind=kind,block=int(r["block"]),texture=round(score,7),
                        passGate=bool(score>=GATE), conf=round(conf,5), truth=encode(gt),
                        candidate=encode(raw), y=last(gt), py=last(raw), src=src,
                        rawIoU=overlap(r,"small320") if kind=="frame" else None))
    return out


if __name__=="__main__":
    examples = get_examples()
    (CACHE/"examples.json").write_text(json.dumps(examples,separators=(",",":")))
    print(len(examples), "verified examples")
