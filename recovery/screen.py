"""Development diagnostic for border handling. Only run on empty baselines."""
import csv
import numpy as np
from explore import view,inputs_dev
from common import *
from texture import signals,response


def screen(net,mode,items):
    rows=[]
    for i,b,im,gt,kind in items:
        x,s,back=view(im,mode)
        m,p=predict(net,x,.01,s)
        m=back(m)
        order=np.flatnonzero(m.any(axis=(1,2)))
        r=dict(frame=i,block=b,kind=kind,confidence=0.,iou=0.,one=0.,two=0.,area=0,mae=-1)
        if len(order):
            j=order[np.argmax(p[order])]
            pred=m[j]
            u,v=signals(response(im,pred))
            r.update(confidence=float(p[j]),iou=iou(pred,gt),one=u,two=v,
                     area=float(pred.mean()),mae=abs(last(pred)-last(gt)) if kind=="miss" else -1)
        rows.append(r)
    with (CACHE/("support_"+mode+".csv")).open("w",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    summary(rows,mode)


def summary(rows,mode):
    q=np.array([[r['confidence'],r['iou'],r['one'],r['two'],r['area'],r['mae']] for r in rows])
    pos=np.array([r['kind']=="miss" for r in rows])
    p,iou,a,b,area,edge=q.T
    print(mode,'good : bad : background',pos.sum(),(~pos).sum(),flush=True)
    for val in [.25,.10,.05,.01]:
        def s(k):
            return f"{(pos&k&(iou>=.5)).sum()}/{(pos&k&(iou<.1)).sum()}/{(~pos&k).sum()}"
        ok=p>=val
        print(val,'raw',s(ok),'paired',*(s(ok&(b>=t)) for t in [.10,.15,.20,.25,.30]),'single',*(s(ok&(a>=t)) for t in [.20,.25,.30]),flush=True)


if __name__=="__main__":
    net=load_model()
    dev=list(inputs_dev())
    with (CACHE/"dev_raw.csv").open() as f:
        triggered={int(r["frame"]) for r in csv.DictReader(f) if r["kind"]=="background" and
                   float(r["threshold"])==.25 and int(r["pixels"])>0}
    dev=[r for r in dev if r[-1]=="miss" or r[0] not in triggered]
    for mode in ("pad80","pad160","raw","size384","const80","pad40","pad120"):
        screen(net,mode,dev)
