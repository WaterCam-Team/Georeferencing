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
from scan_rotation_pose import (angle_errors, kabsch, photo_bearings, scan_bearings, solve_rotation,  # noqa: E402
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
