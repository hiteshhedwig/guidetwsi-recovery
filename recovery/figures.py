"""Scientific figures for the recorded comparison. RGB files are read unchanged."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
from common import pair, control, background, OUT, CACHE
from measurements import read, area, overlap, error
from report import SECONDARY

navy, muted, teal, rust = "#132e3c", "#46616d", "#006f66", "#ad4b1f"
cmap = ListedColormap([(0.,0.,0.,0.),(.07,.83,.67,.46),
                       (1.,.48,.15,.85),(.65,.45,1.,.86)])
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"text.color":navy,
                     "axes.labelcolor":muted, "axes.edgecolor":"#cedcde",
                     "axes.spines.right":False, "axes.spines.top":False})


def panels():
    rows = read("comparison")
    # A clearly visible interior boundary, the worst row error, and a false trigger.
    cases = [(860,"frame"), (1206,"frame"), (2029,"crop")]
    fig = plt.figure(figsize=(12,3.14),dpi=175)
    for j,(i,kind) in enumerate(cases):
        r = next(a for a in rows if int(a["frame"])==i and a["kind"]==kind)
        assert not area(r,"base") and area(r,SECONDARY)
        im,gt = pair(i)
        if kind=="crop":
            im = control(im,background(gt))
        d = np.load(CACHE/f"{kind}_{i}.npz")
        p,y = d["pred"], d["gt"]
        layer = np.where(p,np.where(y,1,2),np.where(y,3,0))
        left = .005 + j*.335
        ax = fig.add_axes((left,.213,.32,.688))
        ax.imshow(im[:,:,::-1],interpolation="nearest")
        ax.imshow(layer, cmap=cmap, vmin=0, vmax=3,interpolation="nearest")
        ax.set_axis_off()
        title = ("Recovered mask", "Boundary overshoot", "Background trigger")[j]
        fig.text(left,.942,title,weight="bold",size=13,color=teal if not j else rust)
        fig.text(left+.32,.942,("Frame " if kind=="frame" else "Crop ")+f"{i:04d}",
                 ha="right",size=11,color=muted)
        s = (f"IoU {overlap(r,SECONDARY):.3f}   ·   Edge +{error(r,SECONDARY)} px"
             if kind=="frame" else "No labeled paving in this crop")
        fig.text(left,.134,s,size=12,weight="medium")
    fig.legend(handles=[Patch(color=cmap.colors[k]) for k in (1,2,3)],
               labels=["Overlap","Extra pixels","Missed pixels"],loc="lower center",
               ncol=3,bbox_to_anchor=(.50,-.029),frameon=False,handlelength=1.2,columnspacing=2.2,
               fontsize=11)
    fig.savefig(OUT/"examples.png",facecolor="white")
    plt.close(fig)


def tradeoffs():
    methods = [("At confidence 0.10","low10"),("At confidence 0.05","low05"),
               ("Reflection + check","gated"),("Half resolution","small320"),
               ("Half resolution + check",SECONDARY)]
    d = {a["arm"]:a for a in read("summary") if a["sample"]=="comparison"}
    fig,axes = plt.subplots(1,2,figsize=(12.6,3.87), dpi=155)
    fig.subplots_adjust(left=.218,right=.974,bottom=.16,top=.76,wspace=.20)
    for j, (k,title,desc,color) in enumerate([
            ("useful","Recovered frames","IoU ≥ 0.5 among 149 original misses",teal),
            ("crop_added","Extra background detections","Additional triggers on 312 crops",rust)]):
        ax = axes[j]
        ax.set_axisbelow(True)
        ax.grid(axis="x",color="#e4eae9",lw=.8)
        ax.set_xlim(0,70)
        ax.set_ylim(-.50,4.50)
        ax.set_xticks(range(0,71,10))
        ax.set_yticks([])
        ax.tick_params(axis="x",color="#c4d0d3",labelcolor=muted)
        ax.spines["left"].set_visible(False)
        ax.text(0,1.255,title,va="center",size=15,weight="bold",transform=ax.transAxes)
        ax.text(0,1.11,desc,va="center",size=11,color=muted,transform=ax.transAxes)
        for index,(label,method) in enumerate(methods):
            y=4-index
            v=int(d[method][k])
            col = color if method==SECONDARY else ("#89bbb6" if not j else "#dca282")
            ax.barh(y,v,height=.51,color=col)
            ax.text(v+1.5,y,str(v),weight="bold",va="center",ha="left",
                    color=color if method==SECONDARY else navy)
            if not j:
                ax.text(-1.7,y,label,weight="bold" if method==SECONDARY else "normal",va="center",
                        ha="right",color=color if method==SECONDARY else navy,fontsize=11.5)
    fig.savefig(OUT/"tradeoffs.png",facecolor="white")
    plt.close(fig)


def blocks():
    a = [r for r in read("blocks") if r["arm"]==SECONDARY]
    n = np.array([int(r["original_empty"]) for r in a])
    m = np.array([int(r["useful"]) for r in a])
    fig,ax=plt.subplots(figsize=(11.6,3.4),dpi=155)
    fig.subplots_adjust(left=.06,right=.985,bottom=.215,top=.805)
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#e1eaea")
    ax.set_xticks(np.arange(len(a)),[r["sample"] for r in a])
    ax.bar(np.arange(len(a)),n,color="#c4d8dc",width=.69,label="Original misses")
    ax.bar(np.arange(len(a)),m,color=teal,width=.69,label="Recovered at IoU ≥ 0.5")
    for ix,v in enumerate(m):
        if v:
            ax.text(ix,n[ix]+1.3,f"{v}/{n[ix]}",color=teal,weight="bold",size=10,ha="center")
    ax.set_xlabel("Reserved block by image ID")
    ax.set_ylabel("Frames")
    ax.set_ylim(0,52)
    ax.set_xlim(-.7,len(a)-.3)
    ax.legend(loc="upper left",bbox_to_anchor=(-.012,1.245),frameon=False,ncol=2)
    fig.savefig(OUT/"blocks.png",facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    panels()
    tradeoffs()
    blocks()
