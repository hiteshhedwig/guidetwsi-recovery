"""Optional cross-device check of the two headline paths on the reserved data."""
import torch
from evaluate import samples, attributes
from common import load_model
from measurements import read, save, score
from report import SECONDARY
from retry import baseline
from half import segment


def run():
    net = load_model("cpu")
    ref = read("comparison")
    half_masks = {(x["kind"], int(x["frame"])):x["digest"] for x in read("latency_frames")}
    rows, compare = [], []
    with torch.inference_mode():
        for ix, item in enumerate(samples("comparison")):
            i, _, kind, _, _, _, im, gt = item
            r = ref[ix].copy()
            assert int(r["frame"])==i and r["kind"]==kind
            row = dict(frame=i,kind=kind)
            first = baseline(net,im,"cpu")
            final = segment(net,im,"cpu")
            if first.any():
                assert (first==final).all()
            for arm,m,key in (("base",first,r["base_digest"]),
                              (SECONDARY,final,half_masks[kind,i])):
                n,inter,y,h = attributes(m,gt)
                row[arm+"_match"] = int(h==key)
                row[arm+"_digest"] = h
                for suffix,val in (("_area",n),("_intersection",inter),("_edge",y)):
                    r[arm+suffix] = row[arm+suffix] = val
            rows.append(row)
            compare.append(r)
            if (ix+1)%300==0:
                print(ix+1,"processed",flush=True)
    save("cpu_check",rows)
    for arm in ("base", SECONDARY):
        print(arm, "same pixels",sum(r[arm+"_match"] for r in rows),"/",len(rows))
        s = score(compare,"comparison",arm)
        print({k:s[k] for k in ("iou","useful","empty","crop_fired","added_edge_over20")})


if __name__=="__main__":
    run()
