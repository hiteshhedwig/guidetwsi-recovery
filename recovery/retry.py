"""One optional extra pass for a 640 x 360 GuideTWSI RGB image.

This file is independent of dataset access and evaluation. Pass an Ultralytics
YOLO instance and a uint8 BGR image to segment(). No labels or history needed.
"""
import cv2
import numpy as np

H, W = 360, 640
BORDER = 160
GATE = 0.12
BASE_CONF = 0.25
RADIUS = 24
_y, _x = np.ogrid[-RADIUS:RADIUS+1, -RADIUS:RADIUS+1]
ANNULUS = (_y**2 + _x**2 >= 10**2) & (_y**2 + _x**2 <= RADIUS**2)


def repetition(bgr):
    """Peak normalized linear autocorrelation over 40 to 96 original pixels."""
    small = cv2.resize(bgr, (160, 90), interpolation=cv2.INTER_AREA)
    y = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hp = cv2.GaussianBlur(y, (0, 0), 0.7) - cv2.GaussianBlur(y, (0, 0), 2.4)
    z = hp / np.sqrt(cv2.GaussianBlur(hp * hp, (0, 0), 4.0) + 4.0)
    # Zero outside the field of view. Repeated padding is never scored.
    canvas = cv2.copyMakeBorder(z, *([RADIUS] * 4), cv2.BORDER_CONSTANT)
    corr = cv2.matchTemplate(canvas, z, cv2.TM_CCORR)
    return float(corr[ANNULUS].max() / max(1.0, float((z * z).sum())))


def unpad(masks, image_shape):
    """Invert square-imgsz LetterBox with rect=True using its integer resize."""
    import torch.nn.functional as F
    h, w = image_shape
    mh, mw = masks.shape[-2:]
    gain = min(mh / h, mw / w)
    rh, rw = round(h * gain), round(w * gain)
    top, left = (mh - rh) // 2, (mw - rw) // 2
    central = masks[:, top:top+rh, left:left+rw]
    if (rh, rw) == (h, w):
        return central.bool()
    restored = F.interpolate(central[None].float(), (h, w), mode="bilinear",
                             align_corners=False)
    return restored[0] > 0.5


def detect(net, bgr, device, conf=BASE_CONF, size=640):
    r = net.predict(np.ascontiguousarray(bgr), device=device, imgsz=size,
                    rect=True, retina_masks=False, conf=conf, iou=0.7,
                    half=False, verbose=False)[0]
    if r.masks is None or len(r.masks.data) == 0:
        return np.empty((0, *bgr.shape[:2]), bool), np.empty(0, np.float32)
    masks = unpad(r.masks.data, bgr.shape[:2])
    return masks.cpu().numpy(), r.boxes.conf.cpu().numpy()


def baseline(net, bgr, device):
    if bgr.shape != (H, W, 3) or bgr.dtype != np.uint8:
        raise ValueError("Expected a uint8 BGR image of shape (360,640,3)")
    masks, _ = detect(net, bgr, device)
    return np.any(masks, axis=0)


def proposal(net, bgr, device, conf, border=BORDER, reflect=True, size=640):
    """Return the best nonempty central mask and its detector confidence."""
    im = bgr
    if border:
        kind = cv2.BORDER_REFLECT_101 if reflect else cv2.BORDER_CONSTANT
        im = cv2.copyMakeBorder(im, *([border] * 4), kind, value=(114, 114, 114))
    masks, scores = detect(net, im, device, conf, size)
    for k in np.argsort(-scores, kind="stable"):
        m = masks[k, border:border+H, border:border+W]
        if m.any():
            return m.copy(), float(scores[k])
    return np.zeros((H, W), bool), 0.0


def segment(net, bgr, device="cpu", retry_conf=BASE_CONF):
    """Drop-in foreground mask. Never replace an existing segmentation."""
    first = baseline(net, bgr, device)
    if first.any() or repetition(bgr) < GATE:
        return first
    return proposal(net, bgr, device, retry_conf)[0]

