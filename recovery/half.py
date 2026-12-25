"""Secondary method specified after validation and before reserved evaluation."""
from retry import GATE, BASE_CONF, baseline, proposal, repetition


def segment(net, bgr, device="cpu"):
    """Keep every original detection. A textured empty frame gets one half-size try."""
    first = baseline(net, bgr, device)
    if first.any() or repetition(bgr) < GATE:
        return first
    return proposal(net, bgr, device, BASE_CONF, border=0, size=320)[0]
