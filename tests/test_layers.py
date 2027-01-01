import numpy as np
import pytest

from picture_layercut.areas import area, polygon
from picture_layercut.layers import join, lift, shadow_layer, split_layers
from picture_layercut.search import ground_below, over_body, search


def scene(n=200):
    """A solid block on a dark backdrop."""
    picture = np.full((n, n, 3), 0.08, np.float32)
    solid = np.zeros((n, n), np.float32)
    solid[60:140, 20:80] = 1
    picture[solid > 0] = (0.6, 0.2, 0.1)
    return picture, solid


def to8(image):
    return np.uint8(np.round(np.clip(image, 0, 1) * 255))


def test_lift_gives_the_picture_back_on_its_old_backdrop():
    rng = np.random.default_rng(1)
    behind = rng.uniform(0, 0.2, (40, 40, 3)).astype(np.float32)
    picture = behind + rng.uniform(0.1, 0.5, (40, 40, 3)).astype(np.float32)
    color, alpha = lift(picture, behind, 0.9, noise=0)
    assert np.abs(color * alpha[..., None] + behind * (1 - alpha[..., None]) - picture).max() < 1e-4


def test_marked_sheer_fabric_gets_its_opacity():
    picture, solid = scene()
    picture[70:110, 80:180] = 0.72 * 0.4 + picture[70:110, 80:180] * 0.6
    solid[70:110, 80:180] = 1  # the cutout takes fabric for solid
    _, alpha = split_layers(to8(picture), solid, sheer=["80,60 190,60 190,120 80,120"])["object"]
    assert abs(alpha[80:100, 100:160].mean() - 0.4) < 0.05
    assert alpha[100, 50] == 1
    assert alpha[30, 150] == 0


def test_smoke_is_found_in_its_area_only():
    picture, solid = scene()
    y, x = np.mgrid[:200, :200]
    thick = 0.5 * np.exp(-(((x - 140) / 6.0) ** 2)) * (y < 120)
    picture = picture * (1 - thick[..., None]) + 0.55 * thick[..., None]
    _, alpha = split_layers(to8(picture), solid, smoke=area(solid.shape, "110,0,170,130"))["effects"]
    assert abs(alpha[20:90, 140].mean() - 0.5) < 0.1
    assert alpha[:, :100].max() == 0


def test_shadow_is_measured_and_found_by_itself():
    n = 240
    picture = np.full((n, n, 3), 0.6, np.float32)
    solid = np.zeros((n, n), np.float32)
    solid[60:180, 90:130] = 1
    picture[165:190, 128:200] *= 0.5
    color, alpha = shadow_layer(picture, solid, ground_below(solid))
    assert color.max() == 0
    assert abs(alpha[172:182, 150:185].mean() - (0.5 - 0.12) / 0.88) < 0.08
    assert alpha[210:, :60].max() < 0.02


def test_join_matches_pasting_one_after_the_other():
    rng = np.random.default_rng(2)
    a, b = [(rng.random((9, 9, 3)), rng.random((9, 9))) for _ in range(2)]

    def paste(layer, on):
        return layer[0] * layer[1][..., None] + on * (1 - layer[1][..., None])

    assert np.allclose(paste(join([a, b]), 0.3), paste(a, paste(b, 0.3)))


def test_over_body_needs_body_on_both_sides():
    body = np.zeros((120, 200), bool)
    body[10:40, 20:80] = body[70:110, 20:80] = True
    fabric = np.zeros_like(body)
    fabric[40:70, 20:190] = True
    over = over_body(fabric, body, 40)
    assert over[55, 50]
    assert not over[55, 150]


def test_nothing_is_found_when_the_search_is_not_sure():
    _, solid = scene()
    unsure = {k: np.full(solid.shape, 0.1, np.float32) for k in ("smoke", "flame", "sheer", "body", "shadow")}
    assert search(np.zeros((200, 200, 3), np.uint8), solid, unsure) == {"smoke": None, "sheer": None, "ground": None}


def test_steam_away_from_the_subject_is_left_out():
    _, solid = scene()
    heat = {k: np.zeros(solid.shape, np.float32) for k in ("smoke", "flame", "sheer", "body", "shadow")}
    heat["smoke"][10:40, 150:180] = 0.9
    assert search(np.zeros((200, 200, 3), np.uint8), solid, heat)["smoke"] is None
    heat["smoke"][20:70, 40:60] = 0.9
    found = search(np.zeros((200, 200, 3), np.uint8), solid, heat)["smoke"]
    assert found[40, 50] > 0.9 and found[25, 165] == 0


def test_areas():
    assert area((100, 100), "20,20,80,80")[50, 50] == 1
    assert area((100, 100), "20,20 80,20 50,80")[35, 50] > 0.9
    for wrong in ("1,2,3", "1,2 3,4", "a,b c,d e,f"):
        with pytest.raises(ValueError):
            area((100, 100), wrong) if " " not in wrong else polygon((100, 100), wrong)
