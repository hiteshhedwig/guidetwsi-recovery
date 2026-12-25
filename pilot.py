"""One frozen model, one preprocessing change, plus a mask-coordinate audit."""
import csv
import json
import os
import platform
import time
import numpy as np
from PIL import Image
from inputs import ROOT,CACHE,OUT,N,WEIGHTS,MODEL_SHA,REV,digest

os.environ.setdefault("YOLO_CONFIG_DIR",str(CACHE/"yolo"))
os.environ.setdefault("YOLO_AUTOINSTALL","False")
os.environ.setdefault("YOLO_OFFLINE","true")

def image_path(i):
    return CACHE/"images"/f"NAVABLE_testset_{i:04d}.jpg"


def label_path(i):
    return CACHE/"masks"/f"NAVABLE_testset_{i:04d}.png"


def decision(y):
    import cv2
    hist=cv2.calcHist([y],[0],None,[256],[0,256]).reshape(-1).astype(np.int64)
    dark=int(hist[:11].sum())
    bright=int(hist[245:].sum())
    cum=hist.cumsum()
    p10,p90=np.searchsorted(cum,[(y.size+9)//10,(9*y.size+9)//10])
    narrow=bool(p90-p10<=32)
    clipped=(dark+bright)*100>=y.size
    return dict(dark=dark,bright=bright,p10=int(p10),p90=int(p90),narrow=int(narrow),
                clipped=int(clipped),active=int(clipped or narrow))


def preprocess(bgr,clahe):
    import cv2
    color=cv2.cvtColor(bgr,cv2.COLOR_BGR2YCrCb)
    y=color[:,:,0].copy()
    info=decision(y)
    if not info["active"]:
        return bgr,info
    color[:,:,0]=clahe.apply(y)
    return cv2.cvtColor(color,cv2.COLOR_YCrCb2BGR),info


def crop(m):
    if m.shape!=(384,640):
        raise ValueError(f"Expected stride-padded masks, found {m.shape}")
    return m[12:-12].astype(bool)


def public_resize(m):
    # Equivalent to upstream evaluation/evaluate.py and metrics.py.
    img=Image.fromarray((m*255).astype(np.uint8))
    return np.asarray(img.resize((640,360))).astype(bool)


def predict(model,bgr,device,check=False):
    result=model.predict(bgr,device=device,imgsz=640,rect=True,retina_masks=False,
                         conf=.25,iou=.7,half=False,verbose=False)[0]
    assert tuple(result.orig_shape)==(360,640)
    clean=np.zeros((360,640),bool)
    released=clean.copy()
    if result.masks is not None:
        for m in result.masks.data.cpu().numpy():
            clean |= crop(m)
            if check:
                released |= public_resize(m)
    return clean,released


def last(mask):
    ids=np.flatnonzero(mask.any(axis=1))
    return int(ids[-1]) if len(ids) else -1


def stats(pred,gt):
    return dict(area=int(pred.sum()),intersection=int((pred & gt).sum()),edge=last(pred))


def summaryrow(i,gt,masks,info):
    r=dict(frame=i,gt_area=int(gt.sum()),gt_edge=last(gt),**info)
    for k,m in masks.items():
        r.update({k+"_"+s:v for s,v in stats(m,gt).items()})
    return r


def store_masks(masks):
    a=np.stack([masks[k] for k in ("released","raw","contrast")])
    return np.packbits(a,axis=2)


def main():
    import cv2,torch,ultralytics,PIL
    from ultralytics import YOLO
    assert digest(WEIGHTS)==MODEL_SHA
    assert digest(ROOT/"PLAN.md")==(ROOT/"PLAN.sha256").read_text().split()[0]
    assert all(image_path(i).exists() and label_path(i).exists() for i in range(1,N+1))
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    device="cuda:0" if torch.cuda.is_available() else "cpu"
    model=YOLO(str(WEIGHTS))
    assert model.task=="segment" and model.model.stride.max().item()==32
    clahe=cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,8))
    OUT.mkdir(exist_ok=True)
    tmp=CACHE/"predicted.npy"
    saved=np.lib.format.open_memmap(tmp,mode="w+",shape=(N,3,360,80),dtype=np.uint8)
    report=dict(source=REV,model=MODEL_SHA,plan=digest(ROOT/"PLAN.md"),
                system=platform.python_version(),torch=str(torch.__version__),ultralytics=ultralytics.__version__,
                numpy=np.__version__,opencv=cv2.__version__,pillow=PIL.__version__,
                gpu=torch.cuda.get_device_name(0) if device!="cpu" else None)
    with torch.inference_mode():
        im=cv2.imread(str(image_path(1)))
        for _ in range(6):
            predict(model,im,device)
            preprocess(im,clahe)
        padded=model.predictor.pre_transform([im])[0]
        np.testing.assert_array_equal(padded[12:-12],im)
        assert padded.shape==(384,640,3)
        begin=time.perf_counter()
        nactive=0
        with (OUT/"frames.csv").open("w",newline="") as fp:
            for i in range(1,N+1):
                p=image_path(i)
                im=cv2.imread(str(p))
                assert im.shape==(360,640,3)
                t0=time.perf_counter_ns()
                aug,info=preprocess(im,clahe)
                info["prep_us"]=(time.perf_counter_ns()-t0)/1000.
                raw,released=predict(model,im,device,True)
                contrast=raw
                if info["active"]:
                    contrast,_=predict(model,aug,device)
                    nactive+=1
                # Ground truth is opened only after both arms are determined.
                gt=np.asarray(Image.open(label_path(i)).convert("L"))>0
                assert gt.shape==raw.shape
                masks=dict(released=released,raw=raw,contrast=contrast)
                row=summaryrow(i,gt,masks,info)
                saved[i-1]=store_masks(masks)
                row.update(rgb_sha256=digest(p),mask_sha256=digest(label_path(i)))
                if i==1:
                    writer=csv.DictWriter(fp,fieldnames=list(row),lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                if i%250==0:
                    fp.flush()
                    print(i,"frames",nactive,"active",round(time.perf_counter()-begin,2),"s",flush=True)
    saved.flush()
    report.update(frames=N,active=nactive,elapsed_s=time.perf_counter()-begin)
    (OUT/"run.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)


if __name__=="__main__":
    main()
