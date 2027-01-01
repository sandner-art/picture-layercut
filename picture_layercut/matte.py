"""The cutout: how opaque the subject is at each pixel, and its own color there.

1. `predict` runs one model. 'find' finds the subject, 'hard' reads firm outlines, 'edge' reads hair and fur.
2. `fuse` joins the three opacities into one.
3. `colors` takes the old background out of edge pixels.
"""

import os
import sys

import cv2
import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

# name, fixed version, size in pixels. The version is fixed because loading these models runs the code stored beside the weights.
MODELS = {
    "find": ("ZhengPeng7/BiRefNet", "ee8863f3d5a45cee9a24359528309b5b8b8ced06", 1024),
    "hard": ("ZhengPeng7/BiRefNet_HR", "076862d288157a5a3bd2b3febeb47d0c76a042e9", 2048),
    "edge": ("ZhengPeng7/BiRefNet_HR-matting", "235c7cfcaf922db398d9ef61365f7709dea159f0", 2048),
}
_loaded = {}


def default_device():
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _has_fast_half():
    """Newer server processors run half precision several times faster; on others it is slower."""
    try:
        with open("/proc/cpuinfo") as f:
            return "amx_bf16" in f.read()
    except OSError:
        return False


def load_model(kind, device=None):
    device = device or default_device()
    if (kind, device) in _loaded:
        return _loaded[kind, device]
    import torch
    from transformers import AutoModelForImageSegmentation

    name, revision, _ = MODELS[kind]
    model = AutoModelForImageSegmentation.from_pretrained(name, revision=revision, trust_remote_code=True, dtype=torch.float32)

    # one operation of the model has no half precision on a processor, so it always runs in full
    code = sys.modules[type(model).__module__]
    deform = code.deform_conv2d
    if device == "cpu" and not getattr(deform, "full", False):

        def full(**inputs):
            with torch.autocast("cpu", enabled=False):
                return deform(**{k: v.float() if torch.is_tensor(v) else v for k, v in inputs.items()})

        full.full = True
        code.deform_conv2d = full

    model = model.float() if device == "cpu" else model.half()
    _loaded[kind, device] = model.to(device).eval()
    return _loaded[kind, device]


def predict(rgb, kind="edge", size=None, device=None):
    """Opacity 0..1 from one model, at the size of `rgb` (8-bit, height x width x 3)."""
    import torch

    model = load_model(kind, device)
    weights = next(model.parameters())
    size = size or MODELS[kind][2]
    h, w = rgb.shape[:2]
    small = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA if max(h, w) > size else cv2.INTER_LINEAR)
    small = (small.astype(np.float32) / 255 - (0.485, 0.456, 0.406)) / (0.229, 0.224, 0.225)
    batch = torch.from_numpy(small.transpose(2, 0, 1)[None].astype(np.float32)).to(weights.device, weights.dtype)
    half = weights.device.type == "cpu" and _has_fast_half()
    with torch.inference_mode(), torch.autocast("cpu", torch.bfloat16, enabled=half):
        out = model(batch)[-1].sigmoid()[0, 0].float().cpu().numpy()
    return np.clip(cv2.resize(out, (w, h), interpolation=cv2.INTER_AREA if size > max(h, w) else cv2.INTER_LINEAR), 0, 1)


def subject_box(alpha, margin=0.06, least=0.5):
    """x0, y0, x1, y1 around the subject with some room, or None if there is no subject."""
    ys, xs = np.where(alpha > least)
    if not len(xs):
        return None
    h, w = alpha.shape
    room = int(margin * max(xs.max() - xs.min(), ys.max() - ys.min())) + 8
    return max(xs.min() - room, 0), max(ys.min() - room, 0), min(xs.max() + room + 1, w), min(ys.max() + room + 1, h)


def fuse(find, hard, edge):
    """One opacity from three: hair from the matting model, firm outlines from it and the high-resolution model together."""
    n = max(edge.shape)
    r = int(0.035 * n) | 1
    c = int(0.04 * n) | 1

    # how hairy the edge is around here: the share of half-opaque pixels
    partial = ((edge > 0.06) & (edge < 0.94)).astype(np.float32)
    hairy = np.clip((cv2.blur(partial, (r, r)) - 0.2) / 0.25, 0, 1)
    hairy = cv2.blur(cv2.dilate(hairy, np.ones((r, r), np.uint8)), (r, r))
    alpha = hairy * edge + (1 - hairy) * (hard + edge) / 2

    # no see-through patches deep inside; a finder that picked up a second object is overruled by the other two
    core = ((find > 0.95) & (np.maximum(hard, edge) > 0.5)).astype(np.float32)
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * c + 1, 2 * c + 1))
    alpha = np.maximum(alpha, cv2.blur(cv2.erode(core, disk), (c, c)) * find)

    # solid where the finder and the firm-outline model agree
    alpha = np.maximum(alpha, np.clip((np.minimum(find, hard) - 0.5) / 0.35, 0, 1))

    # the models rarely reach a full 0 or 1; this clears the faint haze that leaves
    return np.clip((alpha - 0.03) / 0.94, 0, 1)


def opacity(rgb, fast=False, device=None, firm=False):
    """Opacity of the subject, 0..1.

    fast: smaller sizes and one model less.
    firm: leave out the hair model. For hard objects with smoke or a shadow beside them, which it would half include.
    """
    find = predict(rgb, "find", device=device)
    box = subject_box(find)
    if box is None:
        return find
    x0, y0, x1, y1 = box
    part = rgb[y0:y1, x0:x1]  # from here on, only the part that holds the subject
    if part.size < 0.25 * rgb.size:
        find_part = predict(part, "find", device=device)  # a small subject: look again, closer
    else:
        find_part = find[y0:y1, x0:x1]
    size = 1024 if fast else 1280 if max(part.shape) <= 1280 else 2048
    hard = find_part if fast and not firm else predict(part, "hard", size, device)
    edge = hard if firm else predict(part, "edge", size, device)
    out = np.zeros_like(find)
    out[y0:y1, x0:x1] = fuse(find_part, hard, edge)
    return out


def colors(rgb, alpha, rounds=(30, 10)):
    """The subject's own color in every pixel, without the background that is mixed into the edge.

    Solves picture = alpha * subject + (1 - alpha) * background with both layers smooth where alpha changes, from coarse
    to fine, after Germer et al., "Fast Multi-Level Foreground Estimation" (2020). The colors continue under the clear area.
    """
    picture = rgb.astype(np.float32) / 255
    alpha = alpha.astype(np.float32)
    height, width = alpha.shape
    levels = int(np.ceil(np.log2(max(height, width))))
    sides = ((0, 1), (2, 1), (1, 0), (1, 2))  # above, below, left, right in a picture padded by one
    front = back = None
    for level in range(levels, -1, -1):
        h, w = max(1, round(height / 2**level)), max(1, round(width / 2**level))
        image = cv2.resize(picture, (w, h), interpolation=cv2.INTER_AREA).reshape(h, w, 3)
        a = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_AREA).reshape(h, w)
        front = image.copy() if front is None else cv2.resize(front, (w, h), interpolation=cv2.INTER_NEAREST).reshape(h, w, 3)
        back = image.copy() if back is None else cv2.resize(back, (w, h), interpolation=cv2.INTER_NEAREST).reshape(h, w, 3)

        padded = np.pad(a, 1, mode="edge")
        pull = [5e-3 + 0.1 * np.abs(a - padded[y : y + h, x : x + w]) for y, x in sides]
        total = sum(pull)
        b = 1 - a
        a00, a11, a01 = a * a + total, b * b + total, a * b
        det = (a00 * a11 - a01 * a01)[..., None]
        for _ in range(rounds[0] if max(h, w) <= 64 else rounds[1]):
            f = np.pad(front, ((1, 1), (1, 1), (0, 0)), mode="edge")
            g = np.pad(back, ((1, 1), (1, 1), (0, 0)), mode="edge")
            r0 = a[..., None] * image + sum(k[..., None] * f[y : y + h, x : x + w] for k, (y, x) in zip(pull, sides))
            r1 = b[..., None] * image + sum(k[..., None] * g[y : y + h, x : x + w] for k, (y, x) in zip(pull, sides))
            front = np.clip((a11[..., None] * r0 - a01[..., None] * r1) / det, 0, 1)
            back = np.clip((a00[..., None] * r1 - a01[..., None] * r0) / det, 0, 1)
    solid = np.clip((alpha - 0.97) / 0.03, 0, 1)[..., None]  # solid pixels keep the picture's exact color
    return np.round((front * (1 - solid) + picture * solid) * 255).astype(np.uint8)


def cutout(rgb, fast=False, device=None):
    """The subject as an 8-bit RGBA picture at the size of `rgb`."""
    alpha = opacity(rgb, fast, device)
    return np.dstack([colors(rgb, alpha), np.round(alpha * 255).astype(np.uint8)])
