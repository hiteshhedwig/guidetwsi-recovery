"""Estimate support for a repeating two-directional pattern on the original pixels."""
import numpy as np
import cv2

def _pairs():
    # 4-pixel grid. Allow a modest variation in scale and angle due to perspective.
    va=np.arange(0,180,5)
    theta=np.deg2rad(va)[:,None]
    radius=np.arange(8,29)[None,:]
    dx=(np.cos(theta)*radius).round().astype(int)
    dy=(np.sin(theta)*radius).round().astype(int)
    return dx,dy

DX,DY=_pairs()
PAD=28


def fields(im,mask):
    """Return high-pass luminance and mask on a 4x smaller grid."""
    small=cv2.resize(im,(160,90),interpolation=cv2.INTER_AREA)
    lum=cv2.cvtColor(small,cv2.COLOR_BGR2GRAY).astype(np.float32)
    fine=cv2.GaussianBlur(lum,(0,0),.7)
    hp=fine-cv2.GaussianBlur(lum,(0,0),2.4)
    local=cv2.GaussianBlur(hp*hp,(0,0),4.)
    t=hp/np.sqrt(local+4.)
    m=cv2.resize(mask.astype(np.uint8),(160,90),interpolation=cv2.INTER_AREA).astype(np.float32)
    return t*m,m


def lags(x,y):
    """Linear correlation at displacements ±PAD in either axis. No periodic wrapping."""
    return cv2.matchTemplate(cv2.copyMakeBorder(x,PAD,PAD,PAD,PAD,cv2.BORDER_CONSTANT),y,cv2.TM_CCORR)


def response(im,mask):
    t,m=fields(im,mask)
    numer=lags(t,t)
    ss=lags(t*t,m)
    denom=(ss+ss[::-1,::-1])*.5
    n=lags(m,m)
    r=np.divide(numer,denom,out=np.zeros_like(numer),
                where=(n>=max(120.,m.sum()*.25)) & (denom>1.))
    return np.maximum(r,0)


def signals(r):
    p=r[PAD+DY,PAD+DX]
    # Best repeated displacement and strongest evidence for a perpendicular pair.
    perp=np.roll(p,18,axis=0)
    joint=np.minimum(p,cv2.dilate(np.vstack((perp[-2:],perp,perp[:2])),np.ones((5,7),np.uint8))[2:-2])
    return float(p.max()),float(joint.max())


def periodicity(im,mask):
    return signals(response(im,mask))[1]
