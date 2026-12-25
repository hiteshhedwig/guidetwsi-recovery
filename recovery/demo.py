"""Inspect one RDome example with the public checkpoint on CPU or CUDA."""
import argparse
import json
from common import load_model, iou, pair, last
from inputs import CACHE as DATA, WEIGHTS, MODEL_SHA, retrieve, groups, unpack, N
from retry import baseline, repetition, GATE
from half import segment


def fetch(i):
    for sub in ("chunks","images","masks"):
        (DATA/sub).mkdir(exist_ok=True, parents=True)
    retrieve(WEIGHTS, 0, 5983780, MODEL_SHA, True)
    for folder, entries in groups():
        match = [e for e in entries if e.filename.endswith((f"_{i:04d}.jpg", f"_{i:04d}.png"))]
        if match:
            # Keep the same byte spans as the full downloader so their caches agree.
            unpack((folder,entries))


def main():
    import torch
    p = argparse.ArgumentParser()
    p.add_argument("--frame",type=int,default=860)
    p.add_argument("--fetch",action="store_true",help="Fetch weights and the two required dataset chunks")
    p.add_argument("--cpu",action="store_true")
    args = p.parse_args()
    if not 1<=args.frame<=N:
        p.error("frame must be between 1 and 2466")
    if args.fetch:
        fetch(args.frame)
    device = "cuda:0" if torch.cuda.is_available() and not args.cpu else "cpu"
    im, gt = pair(args.frame)
    net = load_model(device)
    with torch.inference_mode():
        first = baseline(net, im, device)
        final = segment(net, im, device)
    score = repetition(im) if not first.any() else None
    print(json.dumps(dict(frame=args.frame, device=device,
                          original_pixels=int(first.sum()), texture=score,
                          retried=bool(score is not None and score>=GATE),
                          output_pixels=int(final.sum()), reference_row=last(gt),
                          output_row=last(final), foreground_iou=iou(final,gt)),indent=2))


if __name__=="__main__":
    main()
