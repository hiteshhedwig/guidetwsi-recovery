"""Frame access and controls. Predictions use RGB alone."""
import sys
import os
import cv2
import numpy as np
from split import HERE,CACHE,OUT,frames
sys.path.insert(0,str(HERE.parent))
from inputs import WEIGHTS,MODEL_SHA,digest
from pilot import image_path,label_path,last

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
CACHE.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)
H,W=360,640


def load_model(device="cuda:0"):
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    assert digest(WEIGHTS)==MODEL_SHA
    y=YOLO(str(WEIGHTS))
    return y


def pair(i):
    x=cv2.imread(str(image_path(i)))
    gt=cv2.imread(str(label_path(i)),cv2.IMREAD_GRAYSCALE)>0
    assert x.shape==(H,W,3) and gt.shape==(H,W)
    return x,gt


def background(gt):
    """At most one 320 x 180 crop, with no annotated foreground nearby."""
    # A 12 px Chebyshev margin beyond each annotated pixel.
    danger=cv2.dilate(gt.astype(np.uint8),np.ones((25,25),np.uint8))
    prefix=cv2.integral(danger)
    w,h=W//2,H//2
    scores=prefix[h:,w:]-prefix[h:,:-w]-prefix[:-h,w:]+prefix[:-h,:-w]
    ys,xs=np.where(scores==0)
    if not len(xs):
        return None
    # Select the first valid crop in raster order. The rule is image-independent.
    x,y=int(xs[0]),int(ys[0])
    return x,y,w,h


def control(bgr,rect):
    x,y,w,h=rect
    return cv2.resize(bgr[y:y+h,x:x+w],(W,H),interpolation=cv2.INTER_LINEAR)


def union(x):
    return np.any(x,axis=0) if len(x) else np.zeros((H,W),bool)


def iou(m,gt):
    return np.count_nonzero(m & gt)/max(1,np.count_nonzero(m|gt))


def summary(mask,gt):
    return np.count_nonzero(mask),np.count_nonzero(mask & gt),last(mask)


def predict(net,im,conf=.25,size=640,device="cuda:0"):
    """Map Ultralytics output to original image space, using inverse padding."""
    from ultralytics.utils.ops import scale_masks
    im=np.ascontiguousarray(im)
    result=net.predict(im,device=device,imgsz=size,rect=True,retina_masks=False,conf=conf,
                       iou=.7,half=False,verbose=False)[0]
    if result.masks is None or len(result.masks.data)==0:
        return np.zeros((0,*im.shape[:2]),bool),np.empty(0,np.float32)
    m=scale_masks(result.masks.data.float().unsqueeze(0),im.shape[:2],padding=True)[0]
    return (m>.5).cpu().numpy(),result.boxes.conf.cpu().numpy()

