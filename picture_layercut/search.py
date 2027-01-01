"""Finds smoke, flame, sheer fabric and the ground shadow without hand-drawn areas.

CLIPSeg looks for the named things, coarsely. SAM 2.1 separates fabric from body.
"""

import cv2
import numpy as np

CLIPSEG = ("CIDAS/clipseg-rd64-refined", "999e0328d9e10b484360c477313983f9afdd7050")
SAM = ("facebook/sam2.1-hiera-small", "ee5bba1d82bb8749febdf90f45e84b687142ba03")

NAMES = {"smoke": "smoke", "flame": "flame", "sheer": "transparent ribbon", "body": "a person", "shadow": "shadow on the ground"}
SURE = {"smoke": 0.5, "flame": 0.5, "sheer": 0.7, "shadow": 0.4}  # how sure the search must be before a layer is made
_loaded = {}


def _clipseg():
    if "clipseg" not in _loaded:
        from transformers import CLIPSegForImageSegmentation, CLIPSegProcessor

        name, rev = CLIPSEG
        _loaded["clipseg"] = (
            CLIPSegProcessor.from_pretrained(name, revision=rev),
            CLIPSegForImageSegmentation.from_pretrained(name, revision=rev).eval(),
        )
    return _loaded["clipseg"]


def _sam():
    if "sam" not in _loaded:
        from transformers import Sam2Model, Sam2Processor

        name, rev = SAM
        _loaded["sam"] = Sam2Processor.from_pretrained(name, revision=rev), Sam2Model.from_pretrained(name, revision=rev).eval()
    return _loaded["sam"]


def look(rgb):
    """How likely each named thing is at each pixel, 0..1."""
    import torch

    processor, model = _clipseg()
    h, w = rgb.shape[:2]
    inputs = processor(text=list(NAMES.values()), images=[rgb] * len(NAMES), padding=True, return_tensors="pt")
    with torch.inference_mode():
        heat = model(**inputs).logits.sigmoid().numpy()
    return {k: cv2.resize(x, (w, h), interpolation=cv2.INTER_CUBIC).clip(0, 1) for k, x in zip(NAMES, heat)}


def is_firm(heat):
    """A hard object with fire or smoke and no sheer fabric: the hair model is better left out."""
    return max(heat["smoke"].max(), heat["flame"].max()) > SURE["smoke"] and heat["sheer"].max() < SURE["sheer"]


def _grow(mask, px):
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(px) + 1,) * 2)
    return cv2.dilate(mask.astype(np.uint8), disk) > 0


def _soft(mask, px):
    return cv2.GaussianBlur(mask.astype(np.float32), (0, 0), px)


def _without_specks(mask, least):
    count, label, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    return np.isin(label, [i for i in range(1, count) if stats[i, 4] > least])


def _spots(heat, count, gap, least):
    """The strongest places, kept apart by `gap` pixels."""
    heat = heat.copy()
    out = []
    for _ in range(count):
        y, x = np.unravel_index(heat.argmax(), heat.shape)
        if heat[y, x] < least:
            break
        out.append([int(x), int(y)])
        cv2.circle(heat, (int(x), int(y)), gap, 0, -1)
    return out


def _fabric(rgb, solid, fabric, body):
    """True where the solid part of the picture is fabric rather than body."""
    h, w = solid.shape
    n = max(h, w)
    sure = solid > 0.9
    gap = int(0.07 * n)
    on_fabric = _spots(fabric * sure, 14, gap, 0.5)
    on_body = _spots((body - fabric).clip(0, 1) * sure, 10, gap, 0.4)
    if not on_fabric or not on_body:
        return sure & (fabric > body)
    import torch

    processor, model = _sam()

    def one(yes, no):
        labels = [[[1] * len(yes) + [0] * len(no)]]
        inputs = processor(images=rgb, input_points=[[yes + no]], input_labels=labels, return_tensors="pt")
        with torch.inference_mode():
            out = model(**inputs, multimask_output=False).pred_masks[0, 0, 0].numpy()
        return cv2.resize(out, (w, h), interpolation=cv2.INTER_CUBIC).clip(-8, 8)

    score = one(on_fabric, on_body) - one(on_body, on_fabric) + 6 * (fabric - np.minimum(body, 0.8))
    return cv2.GaussianBlur(score, (0, 0), 0.003 * n) > 0


def over_body(fabric, body, reach):
    """Fabric that lies over the body: on a straight line of at most `reach` through fabric alone, with body at both ends."""
    h, w = fabric.shape
    step = max(1, max(h, w) // 512)
    fabric, body = fabric[::step, ::step], body[::step, ::step]
    rows, cols = fabric.shape
    longest = int(reach / step)
    yy, xx = np.mgrid[0:rows, 0:cols]

    def distance(dx, dy):  # to the body in one direction, or very far if the fabric ends first
        far = np.full(fabric.shape, 1e6)
        going = fabric.copy()
        for s in range(1, longest + 1):
            y = np.clip(np.round(yy + dy * s).astype(int), 0, rows - 1)
            x = np.clip(np.round(xx + dx * s).astype(int), 0, cols - 1)
            far[going & body[y, x]] = s
            going &= fabric[y, x]
        return far

    hits = np.zeros(fabric.shape)
    for t in np.arange(12) * np.pi / 12:
        hits += distance(np.cos(t), np.sin(t)) + distance(-np.cos(t), -np.sin(t)) <= longest
    over = cv2.medianBlur((hits >= 2).astype(np.uint8), 9).astype(np.float32)
    return cv2.resize(over, (w, h), interpolation=cv2.INTER_LINEAR) > 0.5


def _find_smoke(heat, near, n):
    parts = []
    for name, least, reach in (("smoke", 0.2, 0.035), ("flame", 0.3, 0.015)):
        if heat[name].max() > SURE[name]:
            parts.append(_grow(heat[name] > least, reach * n))
    if not parts:
        return None
    _, label = cv2.connectedComponents(np.any(parts, 0).astype(np.uint8))
    touching = [i for i in np.unique(label[near]) if i]  # only what starts at the object, not steam elsewhere in the scene
    return _soft(np.isin(label, touching), 0.008 * n) if touching else None


def _find_sheer(rgb, solid, heat, near, n):
    if heat["sheer"].max() <= SURE["sheer"] or not near.any():
        return None
    some = solid > 0.03
    fabric = _fabric(rgb, solid, heat["sheer"], heat["body"]) & some
    body = _without_specks(near & ~fabric, 0.002 * near.sum())
    fabric = (near | some) & ~body & _grow(fabric, 0.01 * n)
    free = fabric & ~over_body(fabric, body, 0.17 * n)
    clear = _without_specks(free, 0.01 * near.sum())
    joined = fabric & ~clear
    # very faint fabric is missing from the solid part: take it from where the search sees fabric beside it
    faint = _grow(heat["sheer"] > 0.35 * heat["sheer"].max(), 0.015 * n) & ~_grow(body, 0.004 * n) & ~joined
    return np.maximum(_soft(_grow(clear, 1), 0.8), _soft(faint, 0.004 * n) * (1 - _soft(body | joined, 0.8)))


def ground_below(solid, start=None):
    """The ground: everything below the subject's lower part, or below row `start`."""
    h, w = solid.shape
    ys = np.where(solid > 0.5)[0]
    if start is None:
        start = int(ys.min() + 0.6 * (ys.max() - ys.min())) if len(ys) else 0
    ramp = np.clip((np.arange(h)[:, None] - start) / (0.03 * max(h, w)), 0, 1)
    return np.repeat(ramp, w, 1).astype(np.float32)


def _find_ground(solid, heat, near):
    if heat["shadow"].max() <= SURE["shadow"] or not near.any():
        return None
    ys = np.where(near)[0]
    low = ys.min() + 0.6 * (ys.max() - ys.min())
    rows = heat["shadow"].max(1)
    lit = np.where(rows[int(low) :] > 0.5 * rows[int(low) :].max())[0]
    return ground_below(solid, max(low, int(low) + lit[0] if len(lit) else low))


def search(rgb, solid, heat=None):
    """Arguments for `split_layers`: smoke, sheer and ground, each None where nothing was found."""
    heat = heat or look(rgb)
    near = solid > 0.5
    n = max(solid.shape)
    return {"smoke": _find_smoke(heat, near, n), "sheer": _find_sheer(rgb, solid, heat, near, n), "ground": _find_ground(solid, heat, near)}
