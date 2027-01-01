"""Separate layers for smoke and flame, sheer fabric and the ground shadow.

A layer is a pair: color 0..1 (height x width x 3) and opacity 0..1 (height x width).
Smoke, flame and fabric must be lighter than what is behind them.
"""

import cv2
import numpy as np

from .areas import polygon
from .matte import colors


def backdrop(image, keep, scale=8):
    """What is behind: the pixels in `keep`, continued smoothly into all others."""
    h, w = keep.shape
    size = (max(w // scale, 1), max(h // scale, 1))
    known = keep.astype(np.float32)
    values = cv2.resize(image * known[..., None], size, interpolation=cv2.INTER_AREA)
    known = cv2.resize(known, size, interpolation=cv2.INTER_AREA)
    out, got = np.zeros_like(values), np.zeros_like(known)
    for reach in (2, 4, 8, 16, 32, 64):  # the nearest known pixels first, farther ones only where there are none near
        weight = cv2.GaussianBlur(known, (0, 0), reach)
        mean = cv2.GaussianBlur(values, (0, 0), reach) / np.maximum(weight, 1e-6)[..., None]
        take = np.clip(weight / 0.25, 0, 1) * (1 - got)
        out += mean * take[..., None]
        got += take
    out = cv2.GaussianBlur(out / np.maximum(got, 1e-6)[..., None], (0, 0), 1.5)
    return cv2.resize(out, (w, h), interpolation=cv2.INTER_CUBIC).clip(0, 1)


def lift(image, behind, tone, noise=0.02):
    """The least opacity, and the color, of something no brighter than `tone` that turns `behind` into the picture.

    One picture cannot tell thin bright smoke from thick gray smoke. `tone` is that choice.
    """
    top = np.maximum(tone, behind + 0.1)
    more = image - behind
    alpha = np.clip(((more / (top - behind)).max(2) - noise) / (1 - noise), 0, 1)
    color = behind + more / np.maximum(alpha, 1e-3)[..., None]
    return np.clip(color, 0, 1).astype(np.float32), alpha.astype(np.float32)


def smoke_layer(image, solid, area, tone=0.55, reach=0.06):
    """Smoke and flame inside `area`. What is behind is read from the darker level around each pixel."""
    image = image.astype(np.float32)
    r = int(reach * max(solid.shape)) | 1
    calm = cv2.GaussianBlur(image, (0, 0), 1.2)
    subject = cv2.dilate((solid > 0.05).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    low = []
    for c in range(3):
        darkest = cv2.erode(np.where(subject, 1, calm[..., c]).astype(np.float32), np.ones((r, r), np.uint8))
        low.append(cv2.GaussianBlur(darkest, (0, 0), r / 2))
    clear = ~subject & ((calm - np.stack(low, 2)).max(2) < 0.05)
    behind = np.minimum(backdrop(image, clear), calm + 0.02)
    color, alpha = lift(image, behind, tone, 0.05)
    return color, alpha * area * (1 - solid)


def sheer_layer(image, solid, mask, found, tone=0.72):
    """Sheer fabric inside `mask`. found: the mask came from the automatic search and may reach past the solid part."""
    taken = (solid > 0.03) | ((mask > 0.03) & found)
    behind = backdrop(image, cv2.dilate(taken.astype(np.uint8), np.ones((15, 15), np.uint8)) == 0)
    color, alpha = lift(image, behind, tone, 0.03)
    near = 1.0 if found else np.clip(cv2.dilate(solid, np.ones((3, 3), np.uint8)) * 1.2, 0, 1)
    return color, alpha * near * mask


def _own_shadow(alpha, solid):
    """The dark patch that starts where the object stands, without loose dark spots on the ground around it."""
    n = max(alpha.shape)
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(0.03 * n) | 1,) * 2)
    count, label = cv2.connectedComponents(cv2.morphologyEx((alpha > 0.18).astype(np.uint8), cv2.MORPH_OPEN, disk))
    subject = solid > 0.5
    stands = cv2.dilate(subject.astype(np.uint8), np.ones((int(0.03 * n) | 1,) * 2, np.uint8)) > 0
    ys = np.where(subject)[0]
    stands[: int(ys.max() - 0.15 * (ys.max() - ys.min()))] = False
    own = np.isin(label, [i for i in range(1, count) if (stands & (label == i)).sum() > 0.02 * n])
    wide = cv2.dilate((own | subject).astype(np.float32), np.ones((int(0.02 * n) | 1,) * 2, np.uint8))
    return cv2.GaussianBlur(wide, (0, 0), 0.01 * n)


def shadow_layer(image, solid, ground, area=None, soft=0.008, least=0.12):
    """How much the ground is darkened, as black with an opacity.

    The unshaded ground is taken as a smooth surface fitted to the brighter parts of `ground`.
    area: where the shadow is. None: the dark patch that starts at the object.
    """
    h, w = solid.shape
    sigma = soft * max(h, w)
    subject = cv2.dilate((solid > 0.05).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    free = (ground > 0.5) & ~subject
    nothing = np.zeros((h, w), np.float32)
    if free.sum() < 400:
        return np.zeros_like(image), nothing

    light = np.where(free, np.log(image.astype(np.float32).mean(2) + 0.02), 0)
    weight = np.maximum(cv2.GaussianBlur(free.astype(np.float32), (0, 0), sigma), 1e-3)
    light = cv2.GaussianBlur(light, (0, 0), sigma) / weight

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    x, y = xx / w * 2 - 1, yy / h * 2 - 1
    terms = np.stack([x**i * y**j for i in range(4) for j in range(4 - i)], 2)
    some = np.zeros_like(free)
    some[::6, ::6] = True
    some &= free
    known, target = terms[some], light[some]
    trust = np.ones(len(target))
    for _ in range(25):  # darker pixels count less each time, so the surface settles on the unshaded ground
        fit = np.linalg.lstsq(known * trust[:, None], target * trust, rcond=None)[0]
        error = target - known @ fit
        trust = np.where(error > 0, 1.0, 0.25) * np.sqrt(1 / (1 + (error / 0.15) ** 2))

    alpha = np.clip(1 - np.exp(np.minimum(light - terms @ fit, 0)) - least, 0, 1) / (1 - least) * free
    if area is None:
        area = _own_shadow(alpha, solid)
    # carried on beneath the object, so that no light rim or hole is left
    under = backdrop(np.repeat(alpha[..., None], 3, 2), free, 4)[..., 0]
    spread = cv2.dilate(alpha, np.ones((int(2 * sigma) | 1,) * 2, np.uint8))
    under = np.maximum(under, cv2.GaussianBlur(spread, (0, 0), 1.5))
    return np.zeros_like(image), (np.where(free, alpha, under) * area * ground).astype(np.float32).clip(0, 1)


def split_layers(rgb, solid, smoke=None, sheer=None, ground=None, shadow=None, tone=0.55, sheer_tone=0.72):
    """Splits an 8-bit picture into a dict of layers, front to back: 'object', then 'effects' and 'shadow' if asked for.

    solid: the subject's opacity, from `opacity`.
    smoke: area that holds smoke or flame.
    sheer: where the fabric lies over the backdrop: a mask, or a list of marked corners. It stays part of 'object'.
    ground, shadow: the ground, and the area of the shadow on it (None: found by itself).
    """
    image = rgb.astype(np.float32) / 255
    solid = solid.astype(np.float32)
    body = solid.copy()
    fabric = None
    if sheer is not None and len(sheer):
        found = isinstance(sheer, np.ndarray)
        mask = sheer if found else polygon(solid.shape, *sheer)
        fabric = sheer_layer(image, body, mask, found, sheer_tone)
        body = body * (1 - mask)

    out = {}
    if smoke is not None:  # a half-included flame belongs to the smoke layer
        body = body * (1 - smoke) + np.clip((body - 0.4) / 0.35, 0, 1) * smoke
        out["effects"] = smoke_layer(image, body, smoke, tone)
    if ground is not None:
        out["shadow"] = shadow_layer(image, solid, ground, shadow)

    color = colors(rgb, body).astype(np.float32) / 255
    alpha = body
    if fabric is not None:  # the two never overlap, so their opacities add up
        both = np.maximum(body + fabric[1], 1e-4)[..., None]
        mixed = (color * body[..., None] + fabric[0] * fabric[1][..., None]) / both
        alpha = np.clip(body + fabric[1], 0, 1)
        color = np.where(alpha[..., None] > 1e-3, mixed, color)
    return {"object": (color, alpha), **out}


def join(layers):
    """Puts layers together into one, the first on top."""
    color, alpha = 0, 0
    for c, a in layers:
        a = a[..., None]
        color = color + (1 - alpha) * a * c
        alpha = alpha + (1 - alpha) * a
    return color / np.maximum(alpha, 1e-4), alpha[..., 0]


def to_rgba(layer):
    """A layer as an 8-bit RGBA picture."""
    color, alpha = layer
    return np.dstack([np.round(np.clip(color, 0, 1) * 255), np.round(np.clip(alpha, 0, 1) * 255)]).astype(np.uint8)
