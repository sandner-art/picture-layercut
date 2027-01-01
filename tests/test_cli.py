import numpy as np
import pytest
from PIL import Image

from picture_layercut import cli


@pytest.fixture
def picture(tmp_path, monkeypatch):
    rgb = np.full((80, 80, 3), 20, np.uint8)
    rgb[20:60, 20:60] = (200, 80, 40)
    path = tmp_path / "cube.png"
    Image.fromarray(rgb).save(path)
    solid = np.zeros((80, 80), np.float32)
    solid[20:60, 20:60] = 1
    monkeypatch.setattr(cli, "opacity", lambda *a, **k: solid)
    return path


def test_plain(picture, tmp_path):
    cli.main([str(picture), "-o", str(tmp_path / "out"), "--plain"])
    image = Image.open(tmp_path / "out" / "cube-cutout.png")
    assert image.mode == "RGBA" and image.getpixel((40, 40)) == (200, 80, 40, 255) and image.getpixel((2, 2))[3] == 0


def test_plain_on_a_color(picture, tmp_path):
    cli.main([str(picture), "-o", str(tmp_path), "--plain", "--on", "#ffffff"])
    assert Image.open(tmp_path / "cube-cutout.png").getpixel((2, 2)) == (255, 255, 255)


def test_marked_layers(picture, tmp_path):
    cli.main([str(picture), "-o", str(tmp_path), "--smoke", "20,0,60,20", "--shadow"])
    assert {p.name for p in tmp_path.glob("cube-*.png")} == {f"cube-{k}.png" for k in ("object", "effects", "shadow", "all")}


@pytest.mark.parametrize("wrong", [["--plain", "--shadow"], ["--fast"], ["--sheer", "1,2,3,4"], ["--smoke", "1,2"], ["other.png", "--shadow"]])
def test_wrong_use_is_explained(picture, wrong):
    with pytest.raises(SystemExit) as stop:
        cli.main([str(picture), *wrong])
    assert stop.value.code == 2


def test_missing_picture(tmp_path):
    with pytest.raises(SystemExit) as stop:
        cli.main([str(tmp_path / "none.png"), "-o", str(tmp_path)])
    assert stop.value.code == 1
