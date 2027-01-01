import numpy as np

from picture_layercut.matte import colors, fuse, subject_box


def disk(n=128, r=36, soft=6.0):
    y, x = np.mgrid[:n, :n]
    return np.clip((r - np.hypot(x - n / 2, y - n / 2)) / soft + 0.5, 0, 1).astype(np.float32)


def test_colors_removes_the_background_from_the_edge():
    alpha = disk()
    subject, behind = np.array([0.8, 0.3, 0.1]), np.array([0.1, 0.5, 0.9])
    rgb = np.uint8(np.round((subject * alpha[..., None] + behind * (1 - alpha[..., None])) * 255))
    edge = (alpha > 0.2) & (alpha < 0.8)
    before = np.abs(rgb / 255 - subject)[edge].mean()
    after = np.abs(colors(rgb, alpha) / 255 - subject)[edge].mean()
    assert after < 0.1 * before


def test_colors_keeps_solid_pixels_exactly():
    rgb = np.random.default_rng(0).integers(0, 256, (60, 90, 3), np.uint8)
    assert np.array_equal(colors(rgb, np.ones((60, 90), np.float32)), rgb)


def test_fuse_drops_a_second_object_that_only_the_finder_saw():
    subject = disk(256, 50)
    find = subject.copy()
    find[10:80, 10:80] = 1
    out = fuse(find, subject, subject)
    assert out[20:70, 20:70].max() == 0
    assert out[128, 128] == 1


def test_fuse_fills_a_hole_that_only_the_hair_model_has():
    subject = disk(256, 80)
    edge = subject.copy()
    edge[120:136, 120:136] = 0.1
    assert fuse(subject, subject, edge)[120:136, 120:136].min() > 0.99


def test_subject_box():
    alpha = np.zeros((100, 200), np.float32)
    assert subject_box(alpha) is None
    alpha[40:60, 90:110] = 1
    x0, y0, x1, y1 = subject_box(alpha)
    assert 0 <= x0 < 90 and 110 < x1 <= 200 and 0 <= y0 < 40 and 60 < y1 <= 100
