"""Development-only exploration of an RGB check before the retry."""
import csv
import numpy as np
from explore import inputs_dev
from common import CACHE,cv2
from texture import fields,lags,PAD

def scores(im):
    t,_=fields(im,np.ones(im.shape[:2],np.uint8))
    r=lags(t,t)/max(1.,(t*t).sum())
    y,x=np.ogrid[-PAD:PAD+1,-PAD:PAD+1]
    r0= np.sqrt(x*x+y*y)
    blur=cv2.GaussianBlur(r,(0,0),3.)
    diff=r-blur
    flat=[]
    for a,b in ((8,27),(10,24),(12,22)):
        keep=(r0>=a)&(r0<=b)
        flat.extend([r[keep].max(),diff[keep].max()])
        for k in (3,5):
            contrasts=[r-(np.roll(r,i,(0,1))+np.roll(r,(-i[0],-i[1]),(0,1)))/2 for i in [(k,0),(0,k),(k-1,k-1),(k-1,1-k)]]
            z=np.min(np.stack(contrasts),axis=0)
            flat.append(np.minimum(r,z)[keep].max())
    return flat

if __name__=="__main__":
    with (CACHE/"support_pad160.csv").open() as fp:
        table={(int(r["frame"]),r["kind"]):r for r in csv.DictReader(fp)}
    xs=[]
    for i,b,im,gt,kind in inputs_dev():
        if (i,kind) not in table:continue
        r=table[i,kind]
        xs.append([i,int(kind=="miss"),float(r["confidence"]),float(r['iou']),float(r['one']),*scores(im)])
    np.savetxt(CACHE/"pre.csv",xs,delimiter=",",fmt="%.8g")
    i,p,c,u,v,*s=np.array(xs).T
    p=p>0
    for j,z in enumerate(s):
        print(j,"positives / background - useful / extra / weak using .10",flush=True)
        for t in [.05,.08,.1,.12,.15,.18,.20,.25]:
            e=z>=t
            a=e&(c>=.1)
            print(f"{t:.2f}: {sum(e&p)} {sum(e&~p)} - {sum(a&(u>=.5))} {sum(a&~p)} {sum(a&p&(u<.1))}",end=" | ")
        print("")
