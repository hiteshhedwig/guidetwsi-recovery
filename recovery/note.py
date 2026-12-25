"""One-page summary for the archived run. Requires ReportLab and Lato fonts."""
from pathlib import Path
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from measurements import read
from split import HERE, OUT

for key, name in (("L","Regular"),("B","Bold"),("H","Black")):
    pdfmetrics.registerFont(TTFont(key,"/usr/share/fonts/truetype/lato/Lato-"+name+".ttf"))
W, H = 595, 842
c = Canvas(str(HERE/"GuideTWSI_recovery.pdf"), pagesize=(W,H), invariant=1)
c.setTitle("GuideTWSI | Recovering missed tactile paving at half resolution")
c.setAuthor("Hitesh Kumar")
c.setSubject("Independent analysis of the public YOLO11n segmentation checkpoint on RDome-2K")
ink,teal,gray,pale,line,rust = "#132E3C","#006C62","#405C68","#E4F4F1","#D3DFE0","#A6431D"
L,R = 31,564


def label(x,y,s,size=10,font="L",color=ink,end=False,width=None):
    n=pdfmetrics.stringWidth(s,font,size)
    if width is not None:
        assert n<=width,(s,n,width)
    assert x-n>=0 if end else x+n<=W,(s,n,x)
    c.setFillColor(HexColor(color))
    c.setFont(font,size)
    (c.drawRightString if end else c.drawString)(x,H-y,s)


def rule(y):
    c.setStrokeColor(HexColor(line))
    c.setLineWidth(.65)
    c.line(L,H-y,R,H-y)


def box(x,y,w,h,col):
    c.setFillColor(HexColor(col))
    c.rect(x,H-y-h,w,h,stroke=0,fill=1)


def link(x,y,s,url):
    label(x,y,s,9.3,"B",teal)
    w=pdfmetrics.stringWidth(s,"B",9.3)
    c.linkURL(url,(x,H-y-2,x+w,H-y+10),relative=0,thickness=0)


scores={r["arm"]:r for r in read("summary") if r["sample"]=="comparison"}
assert (scores["checked_small320"]["useful"], scores["checked_small320"]["crop_added"])==("46","3")
box(0,0,W,5,teal)
label(L,29,"GUIDETWSI     /     ROBOT PERCEPTION                                           ",9,"H",teal)
label(R,29,"Hitesh Kumar    ·    Independent study",10,"B",gray,True)
label(L,62,"Recovering missed tactile paving at half resolution",22.7,"H",ink,width=R-L)
label(L,85,"Can a second look recover empty masks without making ordinary pavement look like a warning surface?",11,"B",ink,width=R-L)
label(L,104,"I kept every nonempty YOLO11n-seg prediction. For an empty frame, I checked the original RGB image for",10.5,width=R-L)
label(L,118,"repeating texture. If it passed, I ran the same weights once at 320 instead of 640 pixels, still at confidence 0.25.",10.5,width=R-L)
box(L,133,R-L,54,pale)
for x,note,val in [(43,"Mean foreground IoU","80.54% → 84.51%"),(246,"Empty frames recovered","46 of 149"),(423,"Background crops flagged","41 → 44 of 312")]:
    label(x,158,val,16.7,"H",teal)
    label(x,174,note,9,"B",gray)
label(L,211,"What changed on 1,059 reserved robot frames?",14,"H")
label(L,228,"All arms use the same inverse padding. A recovery needs foreground IoU ≥ 0.5. Only empty masks get a retry.",9.6,"L",gray,width=R-L)
cols=[L+6,288,379,472,557]
for j,name in enumerate(["Retry policy","Mean IoU","Recovered","New crop flags","Edge >20 px"]):
    label(cols[j],249,name,9,"H",gray,end=j>0)
rule(255)
rows=[("No retry","base"),("Lower confidence to 0.10","low10"),("Lower confidence to 0.05","low05"),
      ("Reflected border + texture check","gated"),("Half resolution alone","small320"),
      ("Half resolution + texture check","checked_small320")]
for ix,(name,key) in enumerate(rows):
    r=scores[key]
    y=269+ix*17
    if ix==5:
        box(L,y-12,R-L,17,pale)
    cells=[name,f"{float(r['iou'])*100:.2f}%",r["useful"],r["crop_added"],r["added_edge_over20"]]
    for j,t in enumerate(cells):
        label(cols[j],y,"–" if ix==0 and j>1 else t,9.8,"H" if ix==5 else "L",teal if ix==5 else ink,end=j>0)
rule(361)
label(L,374,"The last column counts new masks whose lowest row is off by more than 20 pixels. Crop flags are extra detections",9.3,"L",gray,width=R-L)
label(L,386,"on enlarged background regions outside annotations. The original model already flagged 41. All full frames contain paving.",9.3,"L",gray,width=R-L)
c.drawImage(str(OUT/"examples.png"),L-2,H-538,width=R-L+4,height=140.5,mask="auto")
rule(548)
label(L,570,"Why the lowest row still matters",14,"H")
label(L,588,"GuideTWSI uses the lowest predicted pixel as a stopping cue. Most recovered masks touch the image bottom.",10.3,width=R-L)
label(L,602,"Only 8 have a reference edge above the final two rows. Of these, 3 are within 10 pixels. Frame 1206 has good",10.3,width=R-L)
label(L,616,"overlap but overshoots by 42 pixels. I would test edge stability on continuous approaches before using these masks",10.3,width=R-L)
label(L,630,"for control. This offline result measures segmentation. It cannot establish better stopping or safety.",10.3,width=R-L)
label(L,655,"Cost and limits",13,"H")
for j,s in enumerate([
 "The retry ran on 125 frames. Mean latency rose from 7.96 to 8.89 ms on an RTX 3060 Laptop. Frames that",
 "needed a retry averaged 14.54 ms. This is batch-one PyTorch inference, with no Jetson or controller timing.",
 "I chose the half-size alternative after validation and fixed it before comparing 18 reserved ID blocks. An earlier",
 "pilot had scored the whole dataset. One block supplied 17 recoveries. Omitting any one block left a gain of",
 "2.69–4.24 points. The data do not establish generalization to new sites."
]):
    label(L,673+j*13+(5 if j>1 else 0),s,10.1,width=R-L)
rule(753)
label(L,770,"Method",9.4,"H",teal)
label(76,770,"Peak normalized autocorrelation ≥ 0.12 at offsets of 40–96 pixels on a bandpass-filtered image.",9.4,"L",gray,width=R-76)
label(L,786,"Source",9.4,"H",teal)
label(76,786,"Hwang et al., GuideTWSI, ICRA 2026. Images and masks from RDome-2K. Independent analysis.",9.4,"L",gray,width=R-76)
link(L,810,"Paper §VII","https://arxiv.org/pdf/2603.07060#page=7")
link(114,810,"Released checkpoint","https://github.com/DARoSLab/GuideTWSI/tree/953197f0bbd43a51e521dbbc5cf2923207f25888")
link(244,810,"Dataset","https://www.kaggle.com/datasets/guidedogrobot/guidetwsi")
label(R,810,"Hitesh Kumar    /    1 of 1",9,"B",gray,True)
c.showPage()
c.save()
