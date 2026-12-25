"""Development-only probe of second-look transforms, kept separate from the final method."""
import csv,time
from common import *


def view(im,mode):
    size=640
    def back(a):
        return a
    x=im
    if mode.startswith("size"):
        size=int(mode[4:])
    elif mode.startswith("rot"):
        k=int(mode[3:])
        x=np.rot90(im,k)
        def back(a):
            return np.rot90(a,-k,(1,2))
    elif mode=="hflip":
        x=im[:,::-1]
        def back(a):
            return a[:,:,::-1]
    elif mode=="vflip":
        x=im[::-1]
        def back(a):
            return a[:,::-1,:]
    elif mode in ("gray","yellow","pink","red"):
        g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
        rgb={"gray":[1,1,1],"yellow":[.35,1,1.23],"red":[.67,.77,1.5],"pink":[.95,.82,1.28]}[mode]
        x=np.clip(g[...,None]*np.float32(rgb),0,255).astype(np.uint8)
    elif mode.startswith("pad"):
        m=int(mode[3:])
        x=cv2.copyMakeBorder(im,m,m,m,m,cv2.BORDER_REFLECT_101)
        def back(a):
            return a[:,m:-m,m:-m]
    elif mode.startswith("const"):
        m=int(mode[5:])
        x=cv2.copyMakeBorder(im,m,m,m,m,cv2.BORDER_CONSTANT,value=(114,114,114))
        def back(a):
            return a[:,m:-m,m:-m]
    elif mode=="stretch":
        x=cv2.resize(im,(640,640))
        def back(a):
            return np.stack([cv2.resize(b.astype(np.uint8),(W,H),interpolation=0).astype(bool) for b in a]) if len(a) else np.empty((0,H,W),bool)
    elif mode=="enhance":
        y=cv2.cvtColor(im,cv2.COLOR_BGR2YCrCb)
        y[:,:,0]=cv2.createCLAHE(clipLimit=3.,tileGridSize=(8,8)).apply(y[:,:,0])
        x=cv2.cvtColor(y,cv2.COLOR_YCrCb2BGR)
    elif mode=="tone":
        p,q=np.percentile(im[::4,::4],[2,98])
        x=cv2.convertScaleAbs(im.clip(p,q).astype(np.float32)-p,alpha=230/max(1,q-p),beta=0)
    elif mode!="raw":
        raise ValueError(mode)
    return np.ascontiguousarray(x),size,back


def inputs_dev():
    with (HERE.parent/"results"/"frames.csv").open() as f:
        d=list(csv.DictReader(f))
    for i,b in frames("dev"):
        x,gt=pair(i)
        if not int(d[i-1]["raw_area"]):
            yield i,b,x,gt,"miss"
        rect=background(gt)
        if rect:
            yield i,b,control(x,rect),np.zeros_like(gt),"background"


def probe(modes):
    net=load_model()
    data=list(inputs_dev())
    t=time.monotonic()
    for name in modes:
        rows=[]
        for i,b,im,gt,kind in data:
            x,s,back=view(im,name)
            masks,scores=predict(net,x,.01,s)
            masks=back(masks)
            for cutoff in (.01,.03,.05,.1,.15,.25,.35,.5):
                pred=union(masks[scores>=cutoff])
                n,k,e=summary(pred,gt)
                rows.append(dict(frame=i,block=b,kind=kind,method=name,threshold=cutoff,pixels=n,
                     inter=k,iou=k/max(1,n+gt.sum()-k),edge=e,gt_edge=last(gt),max_conf=max(scores,default=0)))
        with (CACHE/("dev_"+name+".csv")).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        for cutoff in (.25,.10):
            pos=[r["iou"] for r in rows if r["threshold"]==cutoff and r["kind"]=="miss"]
            neg=sum(r["pixels"]>0 for r in rows if r["threshold"]==cutoff and r["kind"]=="background")
            print(name,cutoff,"mean",round(np.mean(pos),3),"good",sum(v>=.5 for v in pos),"any",sum(v>0 for v in pos),"FP",neg,round(time.monotonic()-t,1),flush=True)


if __name__=="__main__":
    modes=("raw size384 size960 pad80 pad160 hflip vflip rot2 rot1 stretch tone enhance yellow red const80").split()
    probe(modes)

