#!/usr/bin/env python3
"""Camera aim from a Pix4DCatch scan when the camera looks beyond the scan's depth.

scan_to_pose.py needs scan depth on what the node camera sees. A node that looks across
water at a far bank sees almost nothing within the iPhone LiDAR's ~4-8 m, so it finds no
3D matches. But scan frames taken right beside the mount look at the same far scene, and
for a scene tens of meters away a camera a meter or two to the side sees it from almost
the same direction. So this script solves only the camera's ROTATION:

  1. picks scan frames taken within --max-dist of the camera position (optionally only
     those facing roughly --azimuth);
  2. matches the node photo to each frame with LoFTR (kornia), the scan frame turned
     upright first (LoFTR is not rotation invariant; Pix4DCatch stores portrait frames
     sideways, EXIF orientation 6) and the photo scaled to the scan's angular resolution;
  3. turns every match into a pair of directions: the node camera's (from K, D) and the
     scene's (from the frame's RTK pose in the OPF files);
  4. finds the one rotation that maps the first set onto the second (Kabsch inside
     RANSAC), and the spread of per-frame solves (a consistency check, not an accuracy:
     an error shared by every frame does not show in it);
  5. takes the camera POSITION from an RTK point (--camera-csv/--camera-point) or
     --camera-lat/--camera-lon, and its height from --camera-alt or from the RTK
     point's height plus --height-above-point (it prints the scan's vertical profile
     above the point to help choose);
  6. writes pose_config_<unit>_<date>.json and scan_pose_report_<unit>_<date>.json in the
     form scan_survey_package.py reads, and with --overlay a check image plus an angle
     sweep: a scan frame warped into the photo through the solved rotation alone.

Accuracy: matches on things a few meters away carry parallax (frame-to-camera offset /
distance). Much of it is shared by every frame, so the frame-to-frame spread does not show
it: in one test with surveyed markers and a scene ending about 12 m away, the spread was
0.1 to 0.5 deg but the aim was 0.5 to 1.7 deg off the full 3D scan pose (markers 0.5 m RMS
off). Check against surveyed points before quoting an accuracy. Use frames taken close to the camera
(--max-dist), and restrict the photo to the far scene with --photo-rows when the near
part is water (waves move between photos and match nothing real). A photo from a unit
mounted with a large roll matches poorly as it is (LoFTR is not rotation invariant either):
--photo-roll turns it level for the matching only, and the matched points are mapped back
to the photo as stored, so the calibration and the solve see the real photo.

Needs kornia (`pip install kornia`; LoFTR outdoor weights download on first use).
Everything with site coordinates stays under private/: the script refuses other outputs.

Example:
    ../.venv-geo-api/bin/python -I scripts/scan_rotation_pose.py \\
        --scan private/<visit>/scan --photo private/<visit>/photo.jpg --calibration calibration.json \\
        --camera-csv private/<visit>/rtk.csv --camera-point MOUNT_CENTER --height-above-point 1.8 \\
        --unit-id <unit> --date <date> --out-dir private/<visit> \\
        --azimuth 300 --photo-rows 0,0.5 --overlay private/<visit>/rotation_overlay.jpg
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from datetime import date
from pathlib import Path

import cv2
import numpy as np
from pyproj import Proj, Transformer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from ufonet_geo.geometry import build_rotation_matrix  # noqa: E402
from scan_to_pose import angles, check_scan_gnss, grid_to_enu, load_scan, report_used_frames  # noqa: E402


# --------------------------------------------------------------------------- geometry

def kabsch(B: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Rotation R minimizing sum |W_i - R B_i|^2 (rows are unit vectors)."""
    U, _, Vt = np.linalg.svd(W.T @ B)
    d = np.sign(np.linalg.det(U @ Vt))
    return U @ np.diag([1.0, 1.0, d]) @ Vt


def angle_errors(R: np.ndarray, B: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Angle (rad) between R B_i and W_i."""
    return np.arccos(np.clip(np.sum((B @ R.T) * W, axis=1), -1.0, 1.0))


def solve_rotation(B: np.ndarray, W: np.ndarray, thr_deg: float = 1.0, iters: int = 3000,
                   seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Kabsch inside RANSAC (3-pair samples), then refits on the inliers; (R, inlier mask)."""
    if len(B) < 3:
        raise ValueError("need at least 3 direction pairs")
    rng = np.random.default_rng(seed)
    thr = math.radians(thr_deg)
    best = None
    for _ in range(iters):
        s = rng.choice(len(B), 3, replace=False)
        inl = angle_errors(kabsch(B[s], W[s]), B, W) < thr
        if best is None or inl.sum() > best.sum():
            best = inl
    R = kabsch(B[best], W[best])
    for _ in range(3):
        best = angle_errors(R, B, W) < thr
        R = kabsch(B[best], W[best])
    return R, best


def angle_spread(values_deg) -> float:
    """Standard deviation of angles in degrees, wrap-safe (359.9 and 0.1 are 0.2 apart)."""
    v = np.radians(np.asarray(values_deg, float))
    r = np.hypot(np.cos(v).mean(), np.sin(v).mean())
    return float(np.degrees(np.sqrt(-2.0 * np.log(max(min(r, 1.0), 1e-12)))))


def photo_bearings(pts: np.ndarray, K: np.ndarray, D: np.ndarray) -> np.ndarray:
    """Unit directions in the OpenCV camera frame (x right, y down, z forward)."""
    xn = cv2.undistortPoints(np.asarray(pts, np.float64).reshape(-1, 1, 2), K, D).reshape(-1, 2)
    b = np.c_[xn, np.ones(len(xn))]
    return b / np.linalg.norm(b, axis=1)[:, None]


def scan_bearings(pts: np.ndarray, intr, R_frame: np.ndarray) -> np.ndarray:
    """Unit scene directions of scan-frame pixels (stored orientation). The OPF camera is
    x right, y up, z back; R_frame takes it to the scene (grid E, N, up)."""
    f, cx, cy = intr[0], intr[1], intr[2]
    pts = np.asarray(pts, np.float64)
    d = np.c_[(pts[:, 0] - cx) / f, -(pts[:, 1] - cy) / f, -np.ones(len(pts))]
    w = d @ R_frame.T
    return w / np.linalg.norm(w, axis=1)[:, None]


# --------------------------------------------------------------- frame orientation

def upright(img: np.ndarray, orientation: int) -> np.ndarray:
    """The image as a viewer shows it (EXIF orientation 1, 3, 6 or 8)."""
    if orientation not in (1, 3, 6, 8):
        raise ValueError(f"EXIF orientation {orientation} not handled (mirrored)")
    return {1: lambda a: a, 3: lambda a: cv2.rotate(a, cv2.ROTATE_180),
            6: lambda a: cv2.rotate(a, cv2.ROTATE_90_CLOCKWISE),
            8: lambda a: cv2.rotate(a, cv2.ROTATE_90_COUNTERCLOCKWISE)}[orientation](img)


def upright_to_stored(pts: np.ndarray, orientation: int, stored_shape) -> np.ndarray:
    """Pixel coordinates in the upright image back to the stored image."""
    h, w = stored_shape[:2]
    p = np.asarray(pts, np.float64)
    if orientation == 1:
        return p.copy()
    if orientation == 3:
        return np.c_[w - 1 - p[:, 0], h - 1 - p[:, 1]]
    if orientation == 6:                       # stored (x, y) -> upright (h-1-y, x)
        return np.c_[p[:, 1], h - 1 - p[:, 0]]
    if orientation == 8:                       # stored (x, y) -> upright (y, w-1-x)
        return np.c_[w - 1 - p[:, 1], p[:, 0]]
    raise ValueError(f"EXIF orientation {orientation} not handled")


def roll_image(img: np.ndarray, deg: float):
    """img turned deg counterclockwise about its center, canvas enlarged to hold all of it.
    Returns the turned image and the 2x3 affine that maps img pixels into it."""
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    c, s = abs(M[0, 0]), abs(M[0, 1])
    W, H = int(round(h * s + w * c)), int(round(h * c + w * s))
    M[0, 2] += W / 2 - w / 2
    M[1, 2] += H / 2 - h / 2
    return cv2.warpAffine(img, M, (W, H)), M


def unroll_points(pts: np.ndarray, M: np.ndarray, shape):
    """Pixels in the turned image back to the original; also a mask of those inside it."""
    Mi = cv2.invertAffineTransform(M)
    back = np.asarray(pts, float).reshape(-1, 2) @ Mi[:, :2].T + Mi[:, 2]
    h, w = shape[:2]
    inside = (back[:, 0] >= 0) & (back[:, 0] <= w - 1) & (back[:, 1] >= 0) & (back[:, 1] <= h - 1)
    return back, inside


def pairs_photo_roll(saved) -> float:
    """The roll that reused pairs (a loaded scan_rotation_pairs npz) were matched with; files
    from before --photo-roll existed hold none and were matched unturned (0)."""
    return float(saved["photo_roll"]) if "photo_roll" in saved else 0.0


def exif_orientation(path: Path) -> int:
    from PIL import Image
    try:
        return int(Image.open(path).getexif().get(274, 1)) or 1
    except Exception:  # noqa: BLE001
        return 1


# ---------------------------------------------------------------------- matching

def make_matcher():
    try:
        import torch
        import kornia.feature as KF
    except ImportError as e:  # pragma: no cover - environment
        raise SystemExit(f"needs kornia and torch ({e}); pip install kornia") from e
    torch.set_grad_enabled(False)
    model = KF.LoFTR(pretrained="outdoor").eval()

    def match(a: np.ndarray, b: np.ndarray):
        a = a[: a.shape[0] // 8 * 8, : a.shape[1] // 8 * 8]
        b = b[: b.shape[0] // 8 * 8, : b.shape[1] // 8 * 8]
        t = lambda g: torch.from_numpy(g).float()[None, None] / 255.0  # noqa: E731
        out = model({"image0": t(a), "image1": t(b)})
        return out["keypoints0"].numpy(), out["keypoints1"].numpy(), out["confidence"].numpy()
    return match


def match_frames(photo_gray, K, D, scan: Path, frames, intr, idx, rows, match, min_conf=0.5,
                 min_inliers=60, log=print, photo_roll=0.0):
    """LoFTR photo <-> frames; per frame the homography-RANSAC inliers (a far scene seen from
    nearby is close to a homography), as direction pairs. photo_roll (deg, counterclockwise)
    turns the photo band before matching; matched points are mapped back to the stored photo."""
    f = intr[0]
    s0 = f / K[0, 0]                           # photo -> the scan's angular resolution
    g0 = cv2.resize(photo_gray, None, fx=s0, fy=s0, interpolation=cv2.INTER_AREA)
    r0, r1 = int(rows[0] * g0.shape[0]), int(rows[1] * g0.shape[0])
    band = g0[r0:r1]
    if photo_roll:
        band_m, M = roll_image(band, photo_roll)
    else:
        band_m, M = band, None
    pairs = []
    for i in idx:
        image, _, _, R = frames[i]
        path = scan / "images" / image
        g1 = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
        if g1 is None:
            continue
        o = exif_orientation(path)
        if o not in (1, 3, 6, 8):
            log(f"  {image}: skipped (EXIF orientation {o} is mirrored)")
            continue
        k0, ku, c = match(band_m, upright(g1, o))
        keep = c > min_conf
        if M is not None:
            k0, inside = unroll_points(k0, M, band.shape)
            keep &= inside
        k0 = (k0[keep] + [0, r0]) / s0
        k1 = upright_to_stored(ku[keep], o, g1.shape)
        n = 0
        if len(k0) >= 8:
            _, m = cv2.findHomography(k0, k1, cv2.RANSAC, 8.0)
            if m is not None:
                m = m.ravel().astype(bool)
                n = int(m.sum())
                if n >= min_inliers:
                    pairs.append((i, photo_bearings(k0[m], K, D), scan_bearings(k1[m], intr, R),
                                  k0[m], k1[m]))
        log(f"  {image}: {int(keep.sum())} matches, {n} consistent")
    return pairs


# ------------------------------------------------------------------- overlay check

def warp_frame(photo, K, D, frame_img, intr, R_frame, Rw2c, scale=0.4):
    """The scan frame warped into the photo through the rotation alone (far-scene model)."""
    H, W = photo.shape[:2]
    w, h = int(W * scale), int(H * scale)
    uu, vv = np.meshgrid(np.arange(w) / scale, np.arange(h) / scale)
    b = photo_bearings(np.c_[uu.ravel(), vv.ravel()], K, D)
    sc = (b @ Rw2c) @ R_frame                  # camera -> scene -> OPF camera
    f, cx, cy = intr[0], intr[1], intr[2]
    ok = sc[:, 2] < 0
    mx = np.where(ok, cx + f * sc[:, 0] / -sc[:, 2], -1).reshape(h, w).astype(np.float32)
    my = np.where(ok, cy - f * sc[:, 1] / -sc[:, 2], -1).reshape(h, w).astype(np.float32)
    warp = cv2.remap(frame_img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return cv2.resize(photo, (w, h), interpolation=cv2.INTER_AREA), warp


def structure_score(a, b, rows):
    ga = cv2.GaussianBlur(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 2)
    gb = cv2.GaussianBlur(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 2)
    h = a.shape[0]
    mask = (gb > 0)
    mask[: int(rows[0] * h)] = False
    mask[int(rows[1] * h):] = False
    if mask.sum() < 500:
        return float("nan")
    mag = lambda g: cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))[mask]  # noqa: E731
    return float(np.corrcoef(mag(ga), mag(gb))[0, 1])


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--scan", required=True, type=Path)
    ap.add_argument("--photo", required=True, type=Path, help="the node's photo, in the pose to solve")
    ap.add_argument("--calibration", required=True, type=Path, help="camera calibration JSON (K, D, img_size)")
    ap.add_argument("--camera-csv", type=Path, help="RTK CSV (Name, Latitude, Longitude, Ellipsoidal height)")
    ap.add_argument("--camera-point", help="point in --camera-csv at (or next to) the camera")
    ap.add_argument("--camera-lat", type=float)
    ap.add_argument("--camera-lon", type=float)
    hg = ap.add_mutually_exclusive_group(required=True)
    hg.add_argument("--camera-alt", type=float, help="camera height, ellipsoidal m")
    hg.add_argument("--height-above-point", type=float,
                    help="camera height above the RTK point (m): the mount height if the point is on the "
                         "ground, 0 if it was taken at the lens")
    ap.add_argument("--unit-id", required=True)
    ap.add_argument("--date", default=date.today().isoformat())
    ap.add_argument("--allow-no-rtk-fix", action="store_true",
                    help="run even if the scan's GNSS was not RTK-fixed (the aim may be degrees off)")
    ap.add_argument("--out-dir", required=True, type=Path, help="under private/")
    ap.add_argument("--max-dist", type=float, default=2.0, help="use frames within this of the camera (m)")
    ap.add_argument("--azimuth", type=float, help="only frames facing within --azimuth-tol of this (deg true)")
    ap.add_argument("--azimuth-tol", type=float, default=60.0)
    ap.add_argument("--frame-step", type=int, default=1)
    ap.add_argument("--photo-rows", default="0,1", help="fraction of photo rows to match, e.g. 0,0.5 (the far scene)")
    ap.add_argument("--photo-roll", type=float, default=0.0,
                    help="turn the photo this many degrees counterclockwise before matching, so its horizon "
                         "is roughly level (for a unit mounted with a large roll); the solve still uses the "
                         "photo as stored")
    ap.add_argument("--min-frame-matches", type=int, default=60)
    ap.add_argument("--threshold-deg", type=float, default=1.0, help="RANSAC inlier angle")
    ap.add_argument("--overlay", type=Path, help="write a checkerboard check image here (under private/)")
    ap.add_argument("--from-pairs", type=Path,
                    help="reuse the direction pairs a previous run saved (scan_rotation_pairs_*.npz) instead of "
                         "matching again; use the same --scan and --frame-step")
    a = ap.parse_args()
    gnss = check_scan_gnss(a.scan, a.allow_no_rtk_fix)   # first: a scan without a fix is meters off

    private = (ROOT / "private").resolve()
    for p in [a.out_dir] + ([a.overlay] if a.overlay else []):
        if not str(Path(p).resolve()).startswith(str(private) + os.sep):
            raise SystemExit(f"{p}: outputs must be under private/ (they hold site coordinates)")
    try:
        rows = tuple(float(x) for x in a.photo_rows.split(","))
        assert len(rows) == 2 and 0.0 <= rows[0] < rows[1] <= 1.0
    except (ValueError, AssertionError):
        raise SystemExit("--photo-rows takes two fractions, e.g. 0,0.5 (top half), first < second")
    match = None if a.from_pairs else make_matcher()   # fails fast if kornia or its weights are missing

    frames, intr, shift, crs = load_scan(a.scan, a.frame_step)
    to_grid = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    point_h = None
    if a.camera_point:
        if not a.camera_csv:
            raise SystemExit("--camera-point needs --camera-csv")
        pts = {r["Name"]: r for r in csv.DictReader(open(a.camera_csv, newline="", encoding="utf-8-sig"))}
        if a.camera_point not in pts:
            raise SystemExit(f"{a.camera_point} not in {a.camera_csv} ({', '.join(pts)})")
        cp = pts[a.camera_point]
        lat0, lon0 = float(cp["Latitude"]), float(cp["Longitude"])
        point_h = float(cp["Ellipsoidal height"]) if str(cp.get("Ellipsoidal height", "")).strip() else None
    elif a.camera_lat is not None and a.camera_lon is not None:
        lat0, lon0 = a.camera_lat, a.camera_lon
    else:
        raise SystemExit("give --camera-csv/--camera-point or --camera-lat/--camera-lon")
    if a.height_above_point is not None:
        if point_h is None:
            raise SystemExit("--height-above-point needs an RTK point with an ellipsoidal height")
        cam_alt = point_h + a.height_above_point
    else:
        cam_alt = a.camera_alt
    e, n = to_grid.transform(lon0, lat0)
    C_utm = np.array([e, n, cam_alt])
    C_loc = C_utm + shift                      # scene coordinates: utm = local - shift
    G2E = grid_to_enu(crs, e, n, lat0, lon0)

    # vertical profile of the scan above the camera point: helps judge the height
    try:
        from pix4d_to_las_dem import _depth_pointcloud
        xyz, _ = _depth_pointcloud(a.scan, frame_step=2, pixel_step=4)
        U = xyz - shift
        near = np.hypot(U[:, 0] - e, U[:, 1] - n) < 0.5
        if near.sum():
            hist, edges = np.histogram(U[near, 2], bins=np.arange(math.floor(U[near, 2].min() * 5) / 5,
                                                                  U[near, 2].max() + 0.2, 0.2))
            print("scan points within 0.5 m of the camera point, by height (ellipsoidal m): "
                  + "  ".join(f"{lo:.1f}:{c}" for lo, c in zip(edges[:-1], hist) if c))
        print(f"camera height used: {cam_alt:.2f} m ellipsoidal"
              + (f" (RTK point {point_h:.2f} + {a.height_above_point:.2f})" if a.height_above_point is not None else ""))
    except Exception as ex:  # noqa: BLE001
        print(f"(no height profile: {ex})")

    pos = np.array([fr[2] for fr in frames])
    dist = np.hypot(pos[:, 0] - C_loc[0], pos[:, 1] - C_loc[1])
    fwd = np.array([G2E @ (fr[3] @ [0.0, 0.0, -1.0]) for fr in frames])
    az = np.degrees(np.arctan2(fwd[:, 0], fwd[:, 1])) % 360
    idx = [i for i in np.argsort(dist) if dist[i] <= a.max_dist and
           (a.azimuth is None or abs((az[i] - a.azimuth + 180) % 360 - 180) <= a.azimuth_tol)]
    print(f"{len(frames)} frames; {len(idx)} within {a.max_dist} m of the camera"
          + (f" facing {a.azimuth:.0f} +- {a.azimuth_tol:.0f} deg" if a.azimuth is not None else ""))
    if not idx:
        raise SystemExit("no scan frames near the camera: is the camera point right, or raise --max-dist")

    cal = json.load(open(a.calibration))
    K = np.array(cal.get("K") or cal.get("camera_matrix"), float)
    D = np.array(cal.get("D") or cal.get("dist_coeffs"), float).ravel()
    photo = cv2.imread(str(a.photo))
    if photo is None:
        raise SystemExit(f"can't read {a.photo}")
    if list(photo.shape[1::-1]) != list(cal.get("img_size", photo.shape[1::-1])):
        raise SystemExit(f"photo is {photo.shape[1]}x{photo.shape[0]}, calibration is {cal['img_size']}")
    photo_roll = a.photo_roll
    if a.from_pairs:
        z = np.load(a.from_pairs)
        photo_roll = pairs_photo_roll(z)   # the roll the pairs were matched with
        if a.photo_roll and a.photo_roll != photo_roll:
            print(f"note: --photo-roll {a.photo_roll:g} ignored; {a.from_pairs} was matched with {photo_roll:g}")
        if "frame_step" in z and (int(z["frame_step"]) != a.frame_step or int(z["n_frames"]) != len(frames)):
            raise SystemExit(f"{a.from_pairs} was made with --frame-step {int(z['frame_step'])} "
                             f"({int(z['n_frames'])} frames); use the same --scan and --frame-step")
        fid, B, W = z["frame"].astype(int), z["photo_dirs"], z["scene_dirs"]
        if len(B) < 3 or fid.max() >= len(frames):
            raise SystemExit(f"{a.from_pairs}: no usable pairs for this scan")
        pairs = [(int(i), B[fid == i]) for i in sorted(set(fid))]
        print(f"reusing {len(B)} direction pairs from {a.from_pairs}")
    else:
        pairs = match_frames(cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY), K, D, a.scan, frames, intr, idx, rows,
                             match, min_inliers=a.min_frame_matches, photo_roll=a.photo_roll)
        if not pairs:
            raise SystemExit("no frame matched the photo well enough (check --photo-rows, --azimuth, --max-dist)")
        fid = np.concatenate([[p[0]] * len(p[1]) for p in pairs])
        B = np.vstack([p[1] for p in pairs])
        W = np.vstack([p[2] for p in pairs])
    Rc2w, inl = solve_rotation(B, W, a.threshold_deg)
    err = np.degrees(angle_errors(Rc2w, B, W))
    heading, pitch, roll, rresid = angles(Rc2w.T, G2E)
    frames_ok = report_used_frames(a.scan, [frames[i][0] for i in sorted(set(fid[inl]))], gnss, a.allow_no_rtk_fix)
    per = []
    for i in sorted(set(fid)):
        m = (fid == i) & inl
        if m.sum() >= 30:
            per.append((i, int(m.sum()), *angles(kabsch(B[m], W[m]).T, G2E)[:3]))
    if inl.sum() < max(20, a.min_frame_matches):
        raise SystemExit(f"only {int(inl.sum())} consistent directions: too few to trust a pose "
                         "(check --photo-rows, --azimuth, --max-dist, or the photo)")
    if len(per) > 1:
        arr = np.array([p[2:] for p in per])
        sd = np.array([angle_spread(arr[:, 0]), arr[:, 1].std(), arr[:, 2].std()])
    else:
        sd = np.full(3, float("nan"))
    fmt = lambda v: "n/a" if math.isnan(v) else f"{v:.2f}"  # noqa: E731
    print(f"{len(B)} direction pairs from {len(pairs)} frames; {int(inl.sum())} inliers, median "
          f"{np.median(err[inl]):.2f} deg")
    print(f"heading {heading:.2f}  pitch {pitch:.2f}  roll {roll:.2f} deg; frame-to-frame spread "
          f"{fmt(sd[0])} / {fmt(sd[1])} / {fmt(sd[2])} deg ({len(per)} frames)")

    lon, lat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(e, n)
    mount_h = a.height_above_point
    report = {
        "method": "rotation", "unit_id": a.unit_id, "photo": str(a.photo), "scan": str(a.scan),
        "scan_gnss": gnss,
        "calibration": str(a.calibration),
        "camera_lat": lat, "camera_lon": lon, "camera_alt_ellipsoid_m": float(cam_alt),
        "camera_point": a.camera_point, "camera_point_height_ellipsoid_m": point_h,
        "height_above_point_m": a.height_above_point,
        "heading_deg": heading, "pitch_deg": pitch, "roll_deg": roll, "roll_fit_residual": float(rresid),
        "meridian_convergence_deg": Proj(crs).get_factors(lon, lat).meridian_convergence,
        # the point is the ground only when the camera is above it (not when it was taken at the lens)
        "ground_at_base_ellipsoid_m": point_h if (a.height_above_point or 0) > 0 else None,
        "mount_height_m": mount_h,
        "pairs": int(len(B)), "inliers": int(inl.sum()), "frames_matched": len(pairs),
        "residual_median_deg": float(np.median(err[inl])),
        # the inlier residual in photo pixels (not held out); scan_survey_package falls back to this field
        "heldout_median_px": float(math.radians(np.median(err[inl])) * K[0, 0]),
        "bootstrap_sd": {"heading_deg": None if math.isnan(sd[0]) else float(sd[0]),
                         "pitch_deg": None if math.isnan(sd[1]) else float(sd[1]),
                         "roll_deg": None if math.isnan(sd[2]) else float(sd[2]), "position_m": None},
        "per_frame": [{"frame": frames[p[0]][0], "inliers": p[1], "heading_deg": p[2], "pitch_deg": p[3],
                       "roll_deg": p[4]} for p in per],
        "photo_rows": list(rows), "photo_roll_deg": photo_roll, "max_dist_m": a.max_dist, "azimuth_filter": a.azimuth,
    }
    report["method_text"] = (
        f"Camera pose: the node's photo was matched (LoFTR) to {len(pairs)} frames of an RTK Pix4DCatch scan "
        f"taken within {a.max_dist:g} m of the mount. The scene the camera sees is beyond the scan's depth, so "
        "the aim (heading, pitch, roll) was solved as a rotation from the matched directions "
        "(scripts/scan_rotation_pose.py), with the camera position from "
        + (f"the RTK point {a.camera_point}" if a.camera_point else "the given coordinates")
        + (f" and its height {a.height_above_point:.2f} m above that point" if a.height_above_point is not None
           else f" and a height of {cam_alt:.2f} m (ellipsoidal)")
        + ". Checked by warping scan frames into the photo.")
    report["accuracy_text"] = (
        f"Pose: {int(inl.sum())} matched directions, {np.median(err[inl]):.2f} deg median residual; "
        + (f"frame-to-frame spread {sd[0]:.1f} deg heading, {sd[1]:.1f} deg pitch, {sd[2]:.1f} deg roll "
           "(this shows how well the frames agree, not the accuracy: an error shared by all frames, such as "
           "parallax from a near scene, does not show in it; in one test with surveyed markers the spread was "
           "0.1 to 0.5 deg and the aim 0.5 to 1.7 deg off); "
           if len(per) > 1 else "one frame only, so no frame-to-frame spread; " if per
           else "no frame matched well enough on its own, so no frame-to-frame spread; ")
        + "the scan's own registration adds about 1 deg; check against surveyed points before quoting an accuracy. "
        "The camera position is as good as the RTK "
        "point's offset from the lens.")

    if a.overlay and not per:
        print("no frame has 30+ consistent matches on its own: skipping the overlay check")
    elif a.overlay:
        # the nearest frames with plenty of consistent matches: least parallax
        good = [p for p in per if p[1] >= 100] or per
        near3 = sorted(good, key=lambda p: dist[p[0]])[:3]
        imgs = {p[0]: cv2.imread(str(a.scan / "images" / frames[p[0]][0]),
                                 cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION) for p in near3}

        def render(i, dh=0.0, dp=0.0, dr=0.0):
            Rw2c = build_rotation_matrix(heading + dh, pitch + dp, roll + dr) @ G2E
            s, wpd = warp_frame(photo, K, D, imgs[i], intr, frames[i][3], Rw2c)
            return s, wpd, structure_score(s, wpd, rows)

        def score(**kw):
            v = [render(p[0], **kw)[2] for p in near3]
            v = [x for x in v if not math.isnan(x)]
            return None, None, float(np.mean(v)) if v else float("nan")
        i = near3[0][0]
        small, warp, s0 = render(i)
        cb = ((np.arange(small.shape[0])[:, None] // 64 + np.arange(small.shape[1])[None, :] // 64) % 2 == 1) \
            & (warp.sum(2) > 0)
        out = small.copy()
        out[cb] = warp[cb]
        a.overlay.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(a.overlay), out):
            print(f"WARNING: could not write {a.overlay}")
        sweep = {}
        for name, kw in (("heading", "dh"), ("pitch", "dp"), ("roll", "dr")):
            sweep[name] = {f"{d:+.1f}": score(**{kw: d})[2] for d in (-2, -1, -0.5, 0, 0.5, 1, 2)}
            row = sweep[name]
            peak = max(row, key=lambda k: -1 if math.isnan(row[k]) else row[k])
            print(f"  sweep {name:7s} " + "  ".join(f"{k}:{v:.3f}" for k, v in row.items()) + f"  (peak {peak})")
        report["overlay"] = {"frame": frames[i][0], "sweep_frames": [frames[p[0]][0] for p in near3],
                             "score": s0, "sweep": sweep}
        print(f"overlay ({frames[i][0]}, {dist[i]:.1f} m from the camera, score {s0:.3f}) -> {a.overlay}; sweep "
              f"averaged over {len(near3)} nearest frames: it should peak at +0.0 in every row")

    a.out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{a.unit_id}_{a.date}"
    pose_config = {"mount_height_m": mount_h, "camera_lat": round(lat, 9), "camera_lon": round(lon, 9),
                   "heading_deg": round(heading, 2), "pitch_deg": round(pitch, 2), "roll_deg": round(roll, 2)}
    if frames_ok:
        json.dump(pose_config, open(a.out_dir / f"pose_config_{tag}.json", "w"), indent=2)
    json.dump(report, open(a.out_dir / f"scan_pose_report_{tag}.json", "w"), indent=2, default=float)
    np.savez(a.out_dir / f"scan_rotation_pairs_{tag}.npz", photo_dirs=B, scene_dirs=W, frame=fid, inliers=inl,
             frame_step=a.frame_step, n_frames=len(frames), photo_roll=photo_roll)
    if not frames_ok:
        raise SystemExit(f"no pose config written: scan frames behind the pose have no RTK fix (see the report's "
                         f"scan_gnss). The pairs are saved: rerun with --from-pairs and --allow-no-rtk-fix to write it anyway.")
    print(f"wrote {a.out_dir}/pose_config_{tag}.json and scan_pose_report_{tag}.json; next: scan_survey_package.py")


if __name__ == "__main__":
    main()
