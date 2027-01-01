"""The `layercut` command."""

import argparse
import os
import sys

import numpy as np

from . import __version__
from .areas import area
from .layers import join, split_layers, to_rgba
from .matte import colors, opacity


def parser():
    p = argparse.ArgumentParser(
        prog="layercut",
        description="Cuts the subject out of a picture and saves smoke, flame and the ground shadow as layers of their own.",
        epilog="Areas are given in pixels, as a box 'x0,y0,x1,y1' or as corners 'x,y x,y x,y'. Marking any area turns the automatic search off.",
    )
    p.add_argument("pictures", nargs="+")
    p.add_argument("-o", "--out", default=".", help="folder for the results")
    p.add_argument("--plain", action="store_true", help="only the cutout, no layers")
    p.add_argument("--fast", action="store_true", help="with --plain: smaller sizes and one model less, softer edges")
    p.add_argument("--on", metavar="COLOR", help="with --plain: put the cutout on a color, such as '#ffffff'")
    p.add_argument("--smoke", metavar="AREA", help="where smoke or flame is")
    p.add_argument(
        "--sheer",
        metavar="CORNERS",
        action="append",
        default=[],
        help="corners of an area that holds only sheer fabric and backdrop; may be repeated",
    )
    p.add_argument("--shadow", metavar="AREA", nargs="?", const="", help="where the shadow is; without an area: found by itself")
    p.add_argument("--tone", type=float, default=0.55, help="brightness of thick smoke, 0 to 1 (default %(default)s)")
    p.add_argument("--sheer-tone", type=float, default=0.72, help="brightness of the fabric where it is thickest (default %(default)s)")
    p.add_argument("--device", help="cuda or cpu; chosen by itself when left out")
    p.add_argument("--version", action="version", version=__version__)
    return p


def read(path):
    from PIL import Image, ImageOps

    with Image.open(path) as im:
        return np.array(ImageOps.exif_transpose(im).convert("RGB"))


def plain(rgb, args):
    from PIL import Image

    alpha = opacity(rgb, args.fast, args.device)
    image = Image.fromarray(np.dstack([colors(rgb, alpha), np.round(alpha * 255).astype(np.uint8)]))
    if args.on:
        ground = Image.new("RGBA", image.size, args.on)
        ground.alpha_composite(image)
        image = ground.convert("RGB")
    return {"cutout": image}


def layered(rgb, args):
    from PIL import Image

    from .search import ground_below, is_firm, look, search

    if args.smoke or args.sheer or args.shadow is not None:
        solid = opacity(rgb, device=args.device, firm=not args.sheer)
        found = {
            "smoke": area(solid.shape, args.smoke) if args.smoke else None,
            "sheer": args.sheer,
            "ground": None if args.shadow is None else ground_below(solid),
            "shadow": area(solid.shape, args.shadow) if args.shadow else None,
        }
    else:
        heat = look(rgb)
        solid = opacity(rgb, device=args.device, firm=is_firm(heat))
        found = search(rgb, solid, heat)
        names = {"smoke": "smoke or flame", "sheer": "sheer fabric", "ground": "ground shadow"}
        print("found:", ", ".join(names[k] for k, v in found.items() if v is not None) or "no extra layers")
    parts = split_layers(rgb, solid, **found, tone=args.tone, sheer_tone=args.sheer_tone)
    parts["all"] = join(parts.values())
    return {k: Image.fromarray(to_rgba(v)) for k, v in parts.items()}


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    marked = args.smoke or args.sheer or args.shadow is not None
    if args.plain and marked:
        p.error("--plain makes no layers, so it cannot be combined with --smoke, --sheer or --shadow")
    if (args.fast or args.on) and not args.plain:
        p.error("--fast and --on work with --plain")
    if marked and len(args.pictures) > 1:
        p.error("marked areas belong to one picture, so give one picture at a time")
    try:  # before the models load
        for text in args.sheer:
            area((64, 64), text) if " " in text.strip() else p.error("--sheer needs corners 'x,y x,y x,y'")
        for text in (args.smoke, args.shadow):
            if text:
                area((64, 64), text)
    except ValueError as e:
        p.error(str(e))

    os.makedirs(args.out, exist_ok=True)
    failed = 0
    for path in args.pictures:
        try:
            rgb = read(path)
        except OSError as e:
            print(f"{path}: {e}", file=sys.stderr)
            failed += 1
            continue
        stem = os.path.splitext(os.path.basename(path))[0]
        for name, image in (plain if args.plain else layered)(rgb, args).items():
            out = os.path.join(args.out, f"{stem}-{name}.png")
            image.save(out)
            print(out)
    return sys.exit(1) if failed else None
