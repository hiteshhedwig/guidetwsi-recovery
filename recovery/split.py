"""Fixed frame-ID blocks for RDome-2K. Model scores/annotations play no role."""
import csv
import random
from pathlib import Path

HERE=Path(__file__).resolve().parent
CACHE=HERE/"cache"
OUT=HERE/"results"


def assign():
    rng=random.Random(2027)
    roles=[]
    for chunk in range(6):
        v=["dev"]*2+["validation"]+["comparison"]*3
        rng.shuffle(v)
        roles.extend(v)
    rows=[]
    for i,r in enumerate(roles):
        lo=2466*i//36+1
        hi=2466*(i+1)//36
        for f in range(lo,hi+1):
            skip=((i>0 and roles[i-1]!=r and f-lo<8) or (i<35 and roles[i+1]!=r and hi-f<8))
            rows.append(dict(frame=f,block=i+1,split="gap" if skip else r))
    return rows


def frames(split):
    return [(r["frame"],r["block"]) for r in assign() if r["split"]==split or split=="all"]


if __name__=="__main__":
    with (HERE/"split.csv").open("w",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=["frame","block","split"],lineterminator="\n")
        w.writeheader()
        w.writerows(assign())
    for tag in ("dev","validation","comparison","gap"):
        print(tag,len(frames(tag)),sorted({b for _,b in frames(tag)}))
