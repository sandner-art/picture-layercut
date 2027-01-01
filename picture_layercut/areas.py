"""Areas marked by hand, as text: 'x0,y0,x1,y1' or corners 'x,y x,y x,y'."""

import cv2
import numpy as np


def polygon(shape, *texts):
    """1 inside the marked corners, 0 outside, with a smooth edge. Several areas become one."""
    mask = np.zeros(shape, np.uint8)
    for text in texts:
        corners = np.array([[float(v) for v in point.split(",")] for point in text.split()])
        if corners.ndim != 2 or corners.shape[0] < 3 or corners.shape[1] != 2:
            raise ValueError(f"an area needs at least three corners 'x,y x,y x,y', got {text!r}")
        cv2.fillPoly(mask, [corners.round().astype(np.int32)], 255)
    return cv2.GaussianBlur(mask.astype(np.float32) / 255, (0, 0), 0.8)


def rectangle(shape, text, feather=0.02):
    """1 inside the box, falling to 0 toward its sides. Sides that lie on the picture's border stay full."""
    values = text.split(",")
    if len(values) != 4:
        raise ValueError(f"a box needs four numbers 'x0,y0,x1,y1', got {text!r}")
    x0, y0, x1, y1 = (int(float(v)) for v in values)
    h, w = shape
    mask = np.zeros((h + 2, w + 2), np.uint8)
    mask[max(y0, 0) : y1 + 2, max(x0, 0) : x1 + 2] = 1
    if y0 <= 0:
        mask[0] = mask[1]
    far = cv2.distanceTransform(np.pad(mask, 200, mode="edge"), cv2.DIST_L2, 5)[201 : 201 + h, 201 : 201 + w]
    return np.clip(far / (feather * max(h, w)), 0, 1)


def area(shape, text, feather=0.012):
    """A marked area with a soft rim, from either form."""
    if " " not in text.strip():
        return rectangle(shape, text)
    pad = int(3 * feather * max(shape))
    mask = polygon(shape, text)
    if pad < 1:
        return mask
    mask = np.pad(mask, pad, mode="edge")  # a rim on the picture's own border stays full
    return cv2.GaussianBlur(mask, (0, 0), feather * max(shape))[pad:-pad, pad:-pad]
