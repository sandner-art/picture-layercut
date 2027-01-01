# Picture Layercut

Removes the background of a picture, and keeps smoke, flame, sheer fabric and the ground shadow as see-through layers of their own.

![A dancer with a sheer ribbon, a painted oil lamp and a photographed one, each split into layers without any outlines drawn by hand](docs/examples.jpg)

*All layers above were found automatically. The thresholds were tuned on these three pictures, so they show the method at its best. See [Limits](#limits).*

## Install

Python 3.10 or newer.

    pip install git+https://github.com/sandner-art/picture-layercut

The first run downloads the models from Hugging Face: about 1.3 GB for the cutout and 0.8 GB more for the layers. After that, pictures are processed on your own computer. It uses an NVIDIA graphics card when PyTorch finds one, and the processor otherwise. On a 4-core processor, plan about 2 to 3 minutes for a picture of 1024 pixels.

## Use

    layercut picture.png -o out                          # the object and every layer that is found
    layercut picture.png -o out --plain                  # only the cutout
    layercut picture.png -o out --plain --on "#ffffff"   # the cutout on a color

You get transparent PNGs at the picture's full size:

| File | Holds |
| --- | --- |
| `picture-object.png` | the subject, with sheer fabric see-through |
| `picture-effects.png` | smoke and flame |
| `picture-shadow.png` | the ground shadow, as black with an opacity |
| `picture-all.png` | everything together |

Where the automatic choice is wrong, mark the area yourself by its corners, in pixels. Marking any area turns the search off:

    layercut lamp.png --smoke "195,548 190,300 400,170 400,0 820,0 700,270 285,548" --shadow "230,880 690,730 960,700 960,830 450,930"
    layercut dancer.png --sheer "604,372 715,80 940,80 940,600 604,600"

- Smoke and shadow areas can be rough. A `--sheer` area must hold only fabric and backdrop, and follow the body's edge where the fabric crosses it.
- `--tone` (smoke) and `--sheer-tone` (fabric) set how bright the material is where it is thickest. Lower makes it denser and darker on a light background.

From Python, with `rgb` as a height x width x 3 array of 8-bit values:

```python
from picture_layercut import cutout, opacity, split_layers
from picture_layercut.search import search

rgba = cutout(rgb)  # only the cutout

solid = opacity(rgb)  # or each step by itself
layers = split_layers(rgb, solid, **search(rgb, solid))
color, alpha = layers["object"]
```

## How it works

1. **Opacity.** BiRefNet finds the subject. Two more models read its edge, one for firm outlines and one for hair. They are joined by how hairy each stretch of the edge is.
2. **Color.** The old background is taken out of the edge pixels, so no dark or bright rim is left. The method follows Germer et al. (2020).
3. **Search.** CLIPSeg looks for smoke, flame, sheer fabric and shadow. SAM 2.1 separates fabric from body.
4. **Layers.** For smoke, flame and fabric, the backdrop is estimated and the least opacity that explains the picture is kept. The shadow is how much darker the ground is than a smooth surface fitted to its brighter parts.

## Limits

**Backgrounds.** Automatic layers are only dependable on dark backgrounds. We put a faint ribbon on three rendered figures, each over four backgrounds:

| Background | Ribbon found |
| --- | --- |
| Dark | 3 of 3 |
| Gray | 2 of 3 |
| Busy | 1 of 3 |
| Light | 0 of 3 |

When no ribbon is found, you get the plain cutout. Found does not mean perfect: on one figure, part of a gun became see-through too. Two of the three figures were also used to improve the method. Automatic smoke, flame and shadow were only tried on the pictures above.

**What one picture cannot tell:**

- Smoke, flame and fabric must be lighter than what is behind them.
- Thin bright smoke and thick gray smoke look the same, so `--tone` is a choice, not a measurement.
- Where sheer fabric crosses the body, the two stay joined.
- A dark subject on black has no visible edge there, and the finest dark hairs are lost.

**The cutout:**

- It decides by itself what the subject is. In our tests a held sword stayed and a figure's stone base did not.
- Glass comes out mostly solid.
- Subjects larger than 1280 pixels need a graphics card or more than 16 GB of memory.

## How well it cuts

Average error of the opacity near the edge, on 8 rendered pictures with a known answer that were not used to build it. Lower is better.

| Method | Edge error |
| --- | --- |
| Picture Layercut | 5.1 % |
| BiRefNet_HR-matting alone | 5.8 % |
| BiRefNet_HR alone | 5.8 % |
| BiRefNet alone | 8.4 % |
| GrabCut, given the subject's true box | 15.8 % |
| U²-Net alone | 17.7 % |

On 5 portrait photos, BiRefNet alone was slightly better (5.6 % against 6.0 %). It was trained on that set of photos. These are small tests.

## Models and their licenses

The models are not part of this repository. Each is downloaded at a fixed version. The three BiRefNet models come with their own program code, which runs on your computer when they load.

| Model | Used for | License |
| --- | --- | --- |
| [BiRefNet](https://huggingface.co/ZhengPeng7/BiRefNet) | finding the subject | MIT |
| [BiRefNet_HR](https://huggingface.co/ZhengPeng7/BiRefNet_HR) | firm outlines | MIT |
| [BiRefNet_HR-matting](https://huggingface.co/ZhengPeng7/BiRefNet_HR-matting) | hair | MIT |
| [CLIPSeg](https://huggingface.co/CIDAS/clipseg-rd64-refined) | finding smoke, flame, fabric and shadow | Apache 2.0 |
| [SAM 2.1, small](https://huggingface.co/facebook/sam2.1-hiera-small) | separating fabric from body | Apache 2.0 |

The BiRefNet authors state that commercial use is allowed. Some of the pictures they trained on were released for research only, and they explain in their README why they think that does not limit users of the weights. That is their view, not legal advice.

## Tests

    pip install pytest
    pytest

They need no models and take a few seconds.

## Author and license

Daniel Sandner ([sandner-art](https://github.com/sandner-art)), ORCID [0000-0002-1041-814X](https://orcid.org/0000-0002-1041-814X). To cite this tool, see [CITATION.cff](CITATION.cff).

Copyright 2027 Daniel Sandner. The code is under the [Apache License 2.0](LICENSE). If you pass it on, keep the [NOTICE](NOTICE) file with it. The example pictures in `docs/` are not covered by this license, and the models have [their own](#models-and-their-licenses).
