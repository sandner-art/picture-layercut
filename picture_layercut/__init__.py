"""Picture Layercut: cuts a picture's subject out and splits smoke, flame, sheer fabric and ground shadow into their own layers."""

from .layers import join, split_layers
from .matte import colors, cutout, opacity

__version__ = "0.1.0"
__author__ = "Daniel Sandner (sandner-art)"
__all__ = ["colors", "cutout", "join", "opacity", "split_layers"]
