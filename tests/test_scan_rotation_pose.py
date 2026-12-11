"""scan_rotation_pose: the rotation-only solve on synthetic matches, and frame orientation handling.

LoFTR itself is not exercised (it needs kornia and downloaded weights); everything after the
matches is: directions from pixels, the Kabsch/RANSAC solve, angles, and the overlay warp."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from pyproj import CRS, Transformer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from scan_rotation_pose import (angle_errors, kabsch, match_frames, pairs_photo_roll,  # noqa: E402
                                photo_bearings, roll_image, scan_bearings, solve_rotation, unroll_points,
                                upright, upright_to_stored, warp_frame)
from scan_to_pose import angles, grid_to_enu  # noqa: E402
from ufonet_geo.geometry import build_rotation_matrix  # noqa: E402

UTM18 = CRS.from_epsg(6347)
LAT, LON = 43.0, -76.1
K = np.array([[1500.0, 0, 960], [0, 1500.0, 720], [0, 0, 1]])
D = np.zeros(5)
INTR = (1400.0, 960.0, 720.0, 1920)       # scan frame f, cx, cy, width


def _rot(axis, deg):
    return cv2.Rodrigues(np.asarray(axis, float) / np.linalg.norm(axis) * np.radians(deg))[0]


def _setup(heading=304.5, pitch=-11.3, roll=11.7):
    e, n = Transformer.from_crs("EPSG:4326", UTM18, always_xy=True).transform(LON, LAT)
    G2E = grid_to_enu(UTM18, e, n, LAT, LON)
    Rw2c = build_rotation_matrix(heading, pitch, roll) @ G2E          # scene -> OpenCV camera
    # a scan frame looking roughly the same way: OPF camera (x right, y up, z back) -> scene
    flip = np.diag([1.0, -1.0, -1.0])                                  # OpenCV <-> OPF camera axes
    R_frame = (_rot([0.2, 1.0, 0.1], 7.0) @ Rw2c.T @ flip)
    return G2E, Rw2c, R_frame


def _project_photo(W, Rw2c):
    c = W @ Rw2c.T
    return np.c_[K[0, 0] * c[:, 0] / c[:, 2] + K[0, 2], K[1, 1] * c[:, 1] / c[:, 2] + K[1, 2]], c[:, 2] > 0


def _project_scan(W, R_frame):
    d = W @ R_frame
    f, cx, cy = INTR[:3]
    return np.c_[cx + f * d[:, 0] / -d[:, 2], cy - f * d[:, 1] / -d[:, 2]], d[:, 2] < 0


def _scene_dirs(Rw2c, n, rng):
    c = np.c_[rng.uniform(-0.4, 0.4, n), rng.uniform(-0.3, 0.3, n), np.ones(n)]
    c /= np.linalg.norm(c, axis=1)[:, None]
    return c @ Rw2c                                                    # camera -> scene


def test_kabsch_recovers_a_rotation():
    rng = np.random.default_rng(1)
    R = _rot([0.3, -0.5, 0.8], 40.0)
    B = rng.normal(size=(50, 3))
    B /= np.linalg.norm(B, axis=1)[:, None]
    assert np.allclose(kabsch(B, B @ R.T), R, atol=1e-9)


@pytest.mark.parametrize("pose", [(304.5, -11.3, 11.7), (45.0, -30.0, -5.0), (180.0, -2.0, 0.0)])
def test_solve_recovers_heading_pitch_roll_with_outliers(pose):
    rng = np.random.default_rng(0)
    G2E, Rw2c, R_frame = _setup(*pose)
    W = _scene_dirs(Rw2c, 400, rng)
    p_photo, ok1 = _project_photo(W, Rw2c)
    p_scan, ok2 = _project_scan(W, R_frame)
    assert ok1.all() and ok2.all()
    p_photo += rng.normal(scale=0.5, size=p_photo.shape)               # match noise
    bad = rng.random(len(W)) < 0.3                                      # 30% wrong matches
    p_scan[bad] = rng.uniform([0, 0], [1920, 1440], size=(bad.sum(), 2))
    B = photo_bearings(p_photo, K, D)
    S = scan_bearings(p_scan, INTR, R_frame)
    Rc2w, inl = solve_rotation(B, S, thr_deg=0.5)
    assert inl.sum() >= 0.6 * len(W) and not inl[bad].any()
    h, p, r, _ = angles(Rc2w.T, G2E)
    assert abs((h - pose[0] + 180) % 360 - 180) < 0.05
    assert abs(p - pose[1]) < 0.05 and abs(r - pose[2]) < 0.05


@pytest.mark.parametrize("orientation", [1, 3, 6, 8])
def test_upright_coordinates_map_back_to_the_stored_image(orientation):
    rng = np.random.default_rng(orientation)
    stored = rng.integers(0, 255, size=(6, 9), dtype=np.uint8)
    up = upright(stored, orientation)
    ys, xs = np.mgrid[0:up.shape[0], 0:up.shape[1]]
    pts_up = np.c_[xs.ravel(), ys.ravel()]
    back = upright_to_stored(pts_up, orientation, stored.shape).astype(int)
    assert (stored[back[:, 1], back[:, 0]] == up[ys.ravel(), xs.ravel()]).all()


def test_warp_puts_a_scene_point_where_the_photo_sees_it():
    G2E, Rw2c, R_frame = _setup()
    W = np.array([[0.0, 0.0, 1.0]]) @ Rw2c                               # the photo's center ray
    p_scan, _ = _project_scan(W, R_frame)
    frame = np.zeros((1440, 1920, 3), np.uint8)
    cv2.circle(frame, tuple(int(round(v)) for v in p_scan[0]), 12, (255, 255, 255), -1)
    photo = np.zeros((1440, 1920, 3), np.uint8)
    _, warp = warp_frame(photo, K, D, frame, INTR, R_frame, Rw2c, scale=0.25)
    ys, xs = np.nonzero(warp[:, :, 0] > 128)
    assert len(xs) and abs(xs.mean() / 0.25 - K[0, 2]) < 8 and abs(ys.mean() / 0.25 - K[1, 2]) < 8


def test_angle_errors_are_zero_for_the_true_rotation():
    rng = np.random.default_rng(2)
    R = _rot([1.0, 0.2, 0.0], 25.0)
    B = rng.normal(size=(20, 3))
    B /= np.linalg.norm(B, axis=1)[:, None]
    assert np.allclose(angle_errors(R, B, B @ R.T), 0.0, atol=1e-7)


def test_heading_spread_is_wrap_safe():
    from scan_rotation_pose import angle_spread
    assert angle_spread([359.9, 0.1, 359.8, 0.2]) < 0.2
    assert abs(angle_spread([10.0, 12.0]) - 1.0) < 0.01


def test_mirrored_orientations_are_refused():
    with pytest.raises(ValueError):
        upright(np.zeros((4, 6), np.uint8), 5)


def test_outputs_outside_private_are_refused(monkeypatch, tmp_path):
    import scan_rotation_pose as srp
    monkeypatch.setattr(sys, "argv", ["scan_rotation_pose.py", "--scan", str(tmp_path), "--photo", "p.jpg",
                                      "--calibration", "c.json", "--camera-alt", "100", "--camera-lat", "43",
                                      "--camera-lon", "-76", "--unit-id", "U", "--out-dir", str(tmp_path)])
    with pytest.raises(SystemExit, match="private"):
        srp.main()


@pytest.mark.parametrize("deg", [60.0, -45.0, 90.0, 170.0])
def test_roll_image_puts_a_dot_where_the_affine_says_and_maps_it_back(deg):
    img = np.zeros((240, 320), np.uint8)
    x, y = 250, 60
    cv2.circle(img, (x, y), 3, 255, -1)
    turned, M = roll_image(img, deg)
    assert turned.size > 0
    ys, xs = np.nonzero(turned > 128)
    seen = np.array([xs.mean(), ys.mean()])
    expect = M[:, :2] @ [x, y] + M[:, 2]
    assert np.allclose(seen, expect, atol=1.0)
    back, inside = unroll_points(seen[None], M, img.shape)
    assert inside.all() and np.allclose(back[0], [x, y], atol=1.0)
    _, outside = unroll_points(np.array([[0.0, 0.0]]), M, img.shape)   # a corner of the canvas
    assert not outside.any()


def test_positive_roll_turns_counterclockwise_on_screen():
    img = np.zeros((201, 201), np.uint8)
    cv2.circle(img, (180, 100), 3, 255, -1)              # right of center
    turned, _ = roll_image(img, 90.0)
    ys, xs = np.nonzero(turned > 128)
    cy, cx = (turned.shape[0] - 1) / 2, (turned.shape[1] - 1) / 2
    assert ys.mean() < cy - 60 and abs(xs.mean() - cx) < 3   # now above center


def _dots(shape, pts):
    """Dots whose gray level (60, 70, ...) is their index, so a matcher can find each one."""
    img = np.zeros(shape, np.uint8)
    for i, (x, y) in enumerate(pts):
        cv2.circle(img, (int(round(x)), int(round(y))), 7, 60 + 10 * i, -1)
    return img


def _find_dots(img, n):
    """Each blob's index from its brightest pixel (a turned image blends the dot edges with the
    background, so edge pixels take other dots' levels); its center from the whole blob."""
    out = np.full((n, 2), np.nan)
    count, labels = cv2.connectedComponents((img > 20).astype(np.uint8))
    for lab in range(1, count):
        ys, xs = np.nonzero(labels == lab)
        i = int(round((int(img[ys, xs].max()) - 60) / 10))
        if 0 <= i < n and len(xs) >= 5:
            out[i] = xs.mean(), ys.mean()
    return out


def test_match_frames_with_photo_roll_returns_points_in_the_stored_photo(tmp_path):
    """The matcher sees a level (turned) photo; the returned points must be in the stored photo."""
    rng = np.random.default_rng(3)
    gx, gy = np.meshgrid(np.linspace(80, 560, 6), np.linspace(170, 420, 3))   # spaced: no dots touch
    P = np.column_stack([gx.ravel(), gy.ravel()]) + rng.uniform(-8, 8, (18, 2))  # stored photo, below row 120
    n = len(P)
    photo = _dots((480, 640), P)
    Q = P * 0.9 + [30.0, 20.0]                                                  # same dots in the frame
    (tmp_path / "images").mkdir()
    cv2.imwrite(str(tmp_path / "images" / "Image_000001.jpg"), np.zeros((480, 640), np.uint8))
    roll = 60.0
    seen_shapes = []

    def fake_match(a, b):
        seen_shapes.append(a.shape)
        k0 = _find_dots(a, n)
        ok = ~np.isnan(k0[:, 0])
        return k0[ok], Q[ok], np.ones(ok.sum())

    Kp = np.array([[1400.0, 0, 320], [0, 1400.0, 240], [0, 0, 1]])
    intr = (700.0, 320.0, 240.0, 640)        # photo scaled by 0.5 before matching (s0 != 1)
    frames = [("Image_000001.jpg", None, None, np.eye(3))]
    pairs = match_frames(photo, Kp, np.zeros(5), tmp_path, frames, intr, [0], (0.25, 1.0), fake_match,
                         min_inliers=8, log=lambda *_: None, photo_roll=roll)
    assert seen_shapes and seen_shapes[0] != (180, 320)          # the matcher got the turned band
    assert len(pairs) == 1
    k0 = pairs[0][3]
    assert len(k0) >= 15
    d = np.linalg.norm(k0[:, None] - P[None], axis=2).min(axis=1)
    assert d.max() < 2.5                                        # back in stored-photo pixels (r0, s0 applied)


def test_reused_pairs_report_the_roll_they_were_matched_with(tmp_path):
    f = tmp_path / "pairs.npz"
    np.savez(f, photo_dirs=np.zeros((3, 3)), photo_roll=60.0)
    with np.load(f) as z:
        assert pairs_photo_roll(z, 0.0) == 60.0          # not the re-run's default flag
    old = tmp_path / "old.npz"
    np.savez(old, photo_dirs=np.zeros((3, 3)))
    with np.load(old) as z:
        assert pairs_photo_roll(z, 15.0) == 15.0         # older files: keep the flag
