"""Exercise the actual predictor shape and keep exact pixel coordinates."""
import numpy as np
from common import cv2, load_model, pair
from retry import baseline, unpad, repetition


def test():
    import torch
    net = load_model()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    data, _ = pair(78)
    assert abs(repetition(np.zeros_like(data))) < 1e-5
    stripes = np.zeros_like(data)
    stripes[:,::60,:] = 255
    assert repetition(stripes) > .6
    shapes = [(640, False), (320, False), (416, False), (512, False), (640, True)]
    for size, padded in shapes:
        im = data
        if padded:
            im = cv2.copyMakeBorder(data,160,160,160,160,cv2.BORDER_REFLECT_101)
        blank = np.zeros_like(im)
        net.predict(blank, imgsz=size, device=device, verbose=False, rect=True, conf=.25)
        out = net.predictor.pre_transform([blank])[0]
        center = out[:,:,0]==0
        ys, xs = np.where(center)
        y0, x0, y1, x1 = ys.min(), xs.min(), ys.max()+1, xs.max()+1
        if padded:
            assert (y0,y1,out.shape[0])==(13,466,480)
        if not padded and size==640:
            assert (y0,y1,out.shape[0])==(12,372,384)
        if size==320:
            assert (y0,y1,out.shape[0])==(6,186,192)
        # Integer padding from real preprocessing versus the unpad function.
        mock = torch.tensor(np.stack((center,~center)))
        got = unpad(mock, im.shape[:2]).numpy()
        assert got[0].all() and not got[1].any()
        assert got[0].shape==im.shape[:2]
        # A block wholly inside the unpadded region at known coordinates.
        probe = np.zeros_like(center)
        height, width = y1-y0, x1-x0
        block = np.zeros((height,width), np.float32)
        block[3:(height//2),width//3:width-1] = 1.
        probe[y0:y1,x0:x1] = block.astype(bool)
        restored = unpad(torch.tensor(probe[None]),im.shape[:2]).numpy()[0]
        reference = cv2.resize(block,im.shape[1::-1],interpolation=cv2.INTER_LINEAR)
        # Ignore exact ties across float interpolation libraries.
        strict = np.abs(reference-.5)>1e-4
        np.testing.assert_array_equal(restored[strict], reference[strict]>.5)
        print(size, im.shape[:2], out.shape[:2], "crop", (y0,y1,x0,x1), "OK")
    print("Repetition and padding tests passed.")


if __name__=="__main__":
    test()
