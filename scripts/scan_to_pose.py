"""Pix4DCatch scan + one node photo -> the camera's pose, without surveyed targets.

When no ArUco targets were surveyed (so survey_to_pose.py can't run), an RTK-fixed
Pix4DCatch scan of the camera's view still gives 3D positions for whatever the camera
sees. This script:

  1. finds SIFT features in the node photo and in every --frame-step-th scan frame
     (read in their stored orientation, which the depth maps and intrinsics use);
  2. keeps the ratio-test matches that pass a fundamental-matrix RANSAC per frame;
  3. gives each matched scan pixel a 3D position from that frame's depth map
     (confidence 2 only) and OPF pose; a photo feature seen in several frames gets the
     median, and is dropped if the frames disagree by more than 10 cm;
  4. solves the full 6-DoF pose with PnP RANSAC + Levenberg-Marquardt, using the node's
     calibration (K, D). Nothing is held fixed, so a surveyed camera point
     (--check-csv/--check-point) and any phone readings stay independent checks;
  5. converts the camera to lat/lon and ellipsoidal height, and the rotation to the
     heading (true north) / pitch / roll of ufonet_geo.geometry.build_rotation_matrix;
  6. takes mount_height_m as the camera's height above the 20th-percentile depth-cloud
     height 0.3-0.8 m around it (the ground at the pole base; check it);
  7. reruns PnP on 200 random halves of the inliers (spread = noise only; the scan's own
     frame-orientation sigma, about 1 deg, limits the real accuracy).

It writes pose_config_<unit>_<date>.json (the API pose config fields),
scan_pose_report_<unit>_<date>.json, and scan_pose_matches_<unit>_<date>.npz to --out-dir,
which must be under private/ (site coordinates). Check the result with
scan_pose_overlay.py before uploading it. See docs/SCAN_TO_POSE.md.

Example:
    ../.venv-geo-api/bin/python -I scripts/scan_to_pose.py \\
        --scan private/<visit>/scan --photo private/<visit>/photo.jpg \\
        --calibration calibration.json --unit-id <unit> --out-dir private/<visit> \\
        --check-csv private/<visit>/rtk.csv --check-point MOUNT_CENTER
"""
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
from pyproj import CRS, Proj, Transformer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from ufonet_geo.geometry import build_rotation_matrix, latlon_to_enu  # noqa: E402
from pix4d_to_las_dem import _depth_pointcloud, _rotation_opf  # noqa: E402


MIN_FIXED_FRACTION = 0.5      # share of the scan's GNSS readings (rtkGPS.csv) that must be RTK-fixed
MAX_SIGMA_H_M = 0.10          # largest median horizontal sigma of the frames (OPF)


def _sigma_h(capture):
    """Horizontal position sigma of one OPF capture (the larger of its x and y sigmas), or None if
    either is missing, not a number, NaN, infinite or negative."""
    try:
        sx, sy = (float(capture["geolocation"]["sigmas"][k]) for k in (0, 1))
    except (KeyError, TypeError, ValueError, IndexError, OverflowError):
        return None
    if not (math.isfinite(sx) and math.isfinite(sy) and sx >= 0 and sy >= 0):
        return None
    return max(sx, sy)


def scan_gnss_quality(scan):
    """RTK fix status of a Pix4DCatch scan: counts of the quality indicator in
    geolocations/rtkGPS.csv (if present) and the frames' median horizontal sigma (OPF).

    A scan made without an RTK fix (autonomous or plain differential GNSS, about 1 m)
    still gives frames that agree with each other and poses that reproject well, but the
    whole scan is shifted by meters: on 2026-07-15 such a scan gave poses 2.4 to 4.2 m off
    with at most 2.3 px held-out error. Nothing in the pose itself shows it, so check here.
    """
    scan = Path(scan)
    q = {"readings": 0, "counts": {}, "fixed_fraction": None, "sigma_h_median_m": None}
    gps = scan / "geolocations" / "rtkGPS.csv"
    if gps.exists():
        with open(gps, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
            has_col = "qualityIndicator" in (reader.fieldnames or [])
        counts = {}
        for r in rows:
            k = (r.get("qualityIndicator") or "?").strip() or "?"
            counts[k] = counts.get(k, 0) + 1
        q["readings"] = len(rows)
        q["counts"] = counts
        if rows and has_col:                             # no column: unknown, not 0% fixed
            q["fixed_fraction"] = counts.get("rtkFixed", 0) / len(rows)
    try:
        caps = json.loads((scan / "opf_files" / "input_cameras.json").read_text())["captures"]
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        caps = []
    sig = []
    for c in caps if isinstance(caps, list) else []:     # judge each capture alone: one bad one must not drop the test
        h = _sigma_h(c)
        if h is not None:
            sig.append(h)
    if sig:
        sig.sort()
        q["sigma_h_median_m"] = sig[len(sig) // 2]
    tests = []
    if q["fixed_fraction"] is not None:
        tests.append(q["fixed_fraction"] >= MIN_FIXED_FRACTION)
    if q["sigma_h_median_m"] is not None:
        tests.append(q["sigma_h_median_m"] <= MAX_SIGMA_H_M)
    q["ok"] = all(tests) if tests else None             # None: nothing to judge by
    return q


def check_scan_gnss(scan, allow=False):
    """Print the scan's fix status; stop unless it is RTK-fixed or allow is set. Returns the summary."""
    q = scan_gnss_quality(scan)
    frac = "n/a" if q["fixed_fraction"] is None else f"{q['fixed_fraction'] * 100:.0f}%"
    sig = "n/a" if q["sigma_h_median_m"] is None else f"{q['sigma_h_median_m']:.3f} m"
    print(f"scan GNSS: {q['readings']} readings {q['counts']}, RTK-fixed {frac}, median horizontal sigma {sig}")
    if q["ok"] is None:
        print("WARNING: no rtkGPS.csv and no frame sigmas: the scan's RTK fix status is unknown")
    elif not q["ok"]:
        msg = (f"the scan is not RTK-fixed (need at least {MIN_FIXED_FRACTION * 100:.0f}% fixed readings and a "
               f"median horizontal frame sigma of at most {MAX_SIGMA_H_M} m). A pose from it can look right "
               "and still be meters off.")
        if not allow:
            raise SystemExit(msg + " Use --allow-no-rtk-fix to run anyway.")
        print("WARNING: " + msg)
    return q


def used_frames_gnss(scan, used):
    """RTK fix of the scan frames a pose was built from: a frame counts as fixed when its horizontal
    position sigma in opf_files/input_cameras.json is at most MAX_SIGMA_H_M. The whole-scan check
    (check_scan_gnss) passes a scan that is fixed for only part of its readings; the matches can still
    fall in the unfixed part, where a frame is about 1 m off. Missing or malformed sigmas count as not fixed."""
    scan = Path(scan)
    names = sorted({Path(str(u)).name for u in used})
    sigma = {}
    try:
        opf = scan / "opf_files"
        uri = {c["id"]: Path(str(c["uri"])).name for c in json.loads((opf / "camera_list.json").read_text())["cameras"]}
        caps = json.loads((opf / "input_cameras.json").read_text())["captures"]
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        uri, caps = {}, []
    for cap in caps if isinstance(caps, list) else []:
        h = _sigma_h(cap)
        try:
            ids = [c["id"] for c in cap.get("cameras", [])]
        except (TypeError, KeyError, AttributeError):
            continue
        for i in ids:
            try:
                name = uri.get(i)
            except TypeError:                            # an id that cannot be a key
                continue
            if name is not None and h is not None:
                sigma[name] = h
    bad = [n for n in names if not sigma.get(n, math.inf) <= MAX_SIGMA_H_M]
    return {"used_frames": len(names), "used_frames_without_fix": len(bad), "frames_without_fix": bad[:20]}


def report_used_frames(scan, used, gnss, allow=False):
    """Add the used-frame fix status to the scan_gnss summary and print it. Returns False when a used
    frame has no fix and allow is not set: the caller then writes no pose config."""
    gnss.update(used_frames_gnss(scan, used))
    bad, n = gnss["used_frames_without_fix"], gnss["used_frames"]
    print(f"scan frames behind the pose: {n}, without an RTK fix: {bad}")
    if not bad:
        return True
    print(f"WARNING: {bad} of the {n} scan frames behind this pose have no RTK fix (horizontal sigma over "
          f"{MAX_SIGMA_H_M} m or missing). Such a frame can be about 1 m off, which can move a pose by meters or "
          "turn its aim by degrees while its pixel errors look good.")
    return allow


def load_scan(scan, frame_step):
    opf = scan / "opf_files"
    inp = json.loads((opf / "input_cameras.json").read_text())
    sen = inp["sensors"][0]
    intr = (float(sen["internals"]["focal_length_px"]), *map(float, sen["internals"]["principal_point_px"]),
            int(sen["image_size_px"][0]))
    proj = {c["id"]: c for c in json.loads((opf / "projected_input_cameras.json").read_text())["captures"]}
    uri = {c["id"]: c["uri"].replace("../images/", "")
           for c in json.loads((opf / "camera_list.json").read_text())["cameras"]}
    srf = json.loads((opf / "scene_reference_frame.json").read_text())
    frames = []
    for cap in inp["captures"][::max(1, frame_step)]:
        pc = proj.get(cap["id"])
        image = depth = None
        for cam in cap.get("cameras", []):
            if "Image" in uri.get(cam["id"], ""):
                image = uri[cam["id"]]
            dm = cam.get("extensions", {}).get("PIX4D_input_depth_map", {}).get("id")
            if dm in uri:
                depth = uri[dm]
        if pc and "position" in pc.get("geolocation", {}) and image and depth:
            frames.append((image, depth, np.array(pc["geolocation"]["position"], float),
                           _rotation_opf(*pc["orientation"]["angles_deg"])))
    shift = np.array(srf["base_to_canonical"]["shift"], float)
    return frames, intr, shift, CRS.from_wkt(srf["crs"]["definition"])


def correspondences(photo_gray, K, D, scan, frames, intr, ratio=0.75, max_depth=8.0):
    f, cx, cy, img_w = intr
    clahe = cv2.createCLAHE(2.0, (8, 8))
    kp0, de0 = cv2.SIFT_create(nfeatures=20000).detectAndCompute(clahe.apply(photo_gray), None)
    sift = cv2.SIFT_create(nfeatures=8000)
    flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=64))
    obs, per_frame = {}, []
    for image, depth, pos, R in frames:
        g = cv2.imread(str(scan / "images" / image), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
        dm = cv2.imread(str(scan / "images" / depth), cv2.IMREAD_UNCHANGED)
        cf = cv2.imread(str(scan / "images" / depth.replace("DepthMap", "Confidence")), cv2.IMREAD_UNCHANGED)
        if g is None or dm is None:
            continue
        kp1, de1 = sift.detectAndCompute(clahe.apply(g), None)
        if de1 is None or len(kp1) < 50:
            continue
        m = [a for a, b in flann.knnMatch(de0, de1, k=2) if a.distance < ratio * b.distance]
        if len(m) < 25:
            continue
        p0 = np.float32([kp0[x.queryIdx].pt for x in m])
        p1 = np.float32([kp1[x.trainIdx].pt for x in m])
        p0u = cv2.undistortPoints(p0.reshape(-1, 1, 2), K, D, P=K).reshape(-1, 2)
        F, inl = cv2.findFundamentalMat(p0u, p1, cv2.FM_RANSAC, 3.0, 0.999)
        if F is None or inl.sum() < 20:
            continue
        inl = inl.ravel().astype(bool)
        ds = dm.shape[1] / img_w
        n = 0
        for x, (u, v) in zip(np.array(m)[inl], p1[inl]):
            ud, vd = int(round(u * ds)), int(round(v * ds))
            if not (0 <= ud < dm.shape[1] and 0 <= vd < dm.shape[0]):
                continue
            z = float(dm[vd, ud])
            if (cf is not None and cf[vd, ud] < 2) or not (0.3 <= z <= max_depth):
                continue
            cam = np.array([(u - cx) / f * z, -(v - cy) / f * z, -z])   # OPF camera: x right, y up, z back
            obs.setdefault(x.queryIdx, []).append(pos + R @ cam)
            n += 1
        per_frame.append((image, int(inl.sum()), n))
    pts2, pts3 = [], []
    for i, L in obs.items():
        L = np.array(L)
        med = np.median(L, axis=0)
        if len(L) >= 2 and np.median(np.linalg.norm(L - med, axis=1)) > 0.10:
            continue
        pts2.append(kp0[i].pt)
        pts3.append(med)
    return np.float64(pts2), np.float64(pts3), per_frame


def pnp(P, Q, K, D, ransac=True):
    m = P.mean(0)
    if ransac:
        ok, rv, tv, inl = cv2.solvePnPRansac(P - m, Q, K, D, iterationsCount=20000, reprojectionError=6.0,
                                             confidence=0.9999, flags=cv2.SOLVEPNP_EPNP)
        if not ok:
            raise SystemExit("PnP RANSAC failed: too few consistent matches")
        inl = inl.ravel()
    else:
        ok, rv, tv = cv2.solvePnP(P - m, Q, K, D, flags=cv2.SOLVEPNP_EPNP)
        inl = np.arange(len(P))
    rv, tv = cv2.solvePnPRefineLM(P[inl] - m, Q[inl], K, D, rv, tv)
    Rw2c = cv2.Rodrigues(rv)[0]
    return Rw2c, m - Rw2c.T @ tv.ravel(), inl, (rv, tv, m)


def grid_to_enu(crs, e, n, lat, lon, step=10.0):
    """3x3 matrix taking scene (grid E, N, up) directions to the local ENU of ufonet_geo at (lat, lon).

    Built numerically through the same UTM -> lat/lon -> latlon_to_enu route the API's
    projection uses, so the meridian convergence (here about 0.7 deg) needs no sign convention."""
    to_geo = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    cols = []
    for de, dn in ((step, 0.0), (0.0, step)):
        lo, la = to_geo.transform(e + de, n + dn)
        x, y = latlon_to_enu(la, lo, lat, lon)
        cols.append([x / step, y / step, 0.0])
    M = np.array([cols[0], cols[1], [0.0, 0.0, 1.0]]).T
    u, _, vt = np.linalg.svd(M)          # drop the tiny scale factor, keep the rotation
    return u @ vt


def angles(Rw2c, G2E):
    """Scene -> camera rotation to true-north heading/pitch/roll (build_rotation_matrix convention)."""
    R = Rw2c @ G2E.T
    fwd = R[2]
    heading = math.degrees(math.atan2(fwd[0], fwd[1])) % 360
    pitch = math.degrees(math.asin(np.clip(fwd[2], -1, 1)))
    rolls = np.arange(-60, 60, 0.01)
    roll = float(rolls[np.argmin([np.linalg.norm(build_rotation_matrix(heading, pitch, r) - R) for r in rolls])])
    resid = np.linalg.norm(build_rotation_matrix(heading, pitch, roll) - R)
    return heading, pitch, roll, resid


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--scan", required=True, type=Path, help="Pix4DCatch project folder (opf_files/, images/)")
    ap.add_argument("--photo", required=True, type=Path, help="the node's photo, taken in the pose to solve")
    ap.add_argument("--calibration", required=True, type=Path, help="the camera calibration JSON (K, D)")
    ap.add_argument("--unit-id", required=True)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--frame-step", type=int, default=2, help="use every n-th scan frame (default 2)")
    ap.add_argument("--max-depth", type=float, default=8.0, help="ignore depth beyond this (m)")
    ap.add_argument("--check-csv", type=Path, help="RTK CSV (Name, Latitude, Longitude, Ellipsoidal height)")
    ap.add_argument("--check-point", default="CAM", help="point in --check-csv to compare the camera with")
    ap.add_argument("--date", default=date.today().isoformat(), help="survey date for the file names")
    ap.add_argument("--allow-no-rtk-fix", action="store_true",
                    help="run even if the scan's GNSS was not RTK-fixed (the pose may be meters off)")
    a = ap.parse_args()
    gnss = check_scan_gnss(a.scan, a.allow_no_rtk_fix)   # first: a scan without a fix is meters off

    out = a.out_dir.resolve()
    if not str(out).startswith(str((ROOT / "private").resolve()) + os.sep):
        raise SystemExit("--out-dir must be under private/: the outputs hold site coordinates")
    out.mkdir(parents=True, exist_ok=True)

    cal = json.loads(a.calibration.read_text())
    K = np.array(cal.get("K") or cal.get("camera_matrix"), float)
    D = np.array(cal.get("D") or cal.get("dist_coeffs"), float).ravel()
    photo = cv2.imread(str(a.photo), cv2.IMREAD_GRAYSCALE)
    if photo is None:
        raise SystemExit(f"can't read {a.photo}")
    if cal.get("img_size") and list(photo.shape[::-1]) != list(cal["img_size"]):
        raise SystemExit(f"photo is {photo.shape[::-1]} but the calibration is for {cal['img_size']}")

    frames, intr, shift, crs = load_scan(a.scan, a.frame_step)
    print(f"{len(frames)} scan frames; matching ...")
    Q, P, per_frame = correspondences(photo, K, D, a.scan, frames, intr, max_depth=a.max_depth)
    print(f"{len(Q)} photo-scan correspondences from {len(per_frame)} frames")
    frames_ok = report_used_frames(a.scan, [p[0] for p in per_frame if p[2]], gnss, a.allow_no_rtk_fix)
    if len(Q) < 12:
        raise SystemExit("too few matches: is the photo's view in the scan?")
    Rw2c, C, inl, (rv, tv, m) = pnp(P, Q, K, D)
    pr, _ = cv2.projectPoints(P[inl] - m, rv, tv, K, D)
    res = np.linalg.norm(pr.reshape(-1, 2) - Q[inl], axis=1)

    C_utm = C - shift
    lon, lat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(C_utm[0], C_utm[1])
    gamma = Proj(crs).get_factors(lon, lat).meridian_convergence   # reported only
    G2E = grid_to_enu(crs, C_utm[0], C_utm[1], lat, lon)
    heading, pitch, roll, rresid = angles(Rw2c, G2E)

    # bootstrap: noise of the solve
    rng = np.random.default_rng(0)
    Pi, Qi, boot, held = P[inl], Q[inl], [], []
    for _ in range(200):
        idx = rng.permutation(len(Pi))
        h1, h2 = idx[:len(Pi) // 2], idx[len(Pi) // 2:]
        R_b, C_b, _, (rvb, tvb, mb) = pnp(Pi[h1], Qi[h1], K, D, ransac=False)
        prb, _ = cv2.projectPoints(Pi[h2] - mb, rvb, tvb, K, D)
        held.append(np.median(np.linalg.norm(prb.reshape(-1, 2) - Qi[h2], axis=1)))
        boot.append([*angles(R_b, G2E)[:3], *C_b])
    boot = np.array(boot)
    sd = boot.std(0)

    # mount height: camera above the ground at the pole base
    xyz, _ = _depth_pointcloud(a.scan, frame_step=max(2, a.frame_step), pixel_step=4)
    U = xyz - shift
    r = np.hypot(U[:, 0] - C_utm[0], U[:, 1] - C_utm[1])
    ring = (r > 0.3) & (r < 0.8)
    ground = float(np.percentile(U[ring, 2], 20)) if ring.sum() > 100 else None
    mount_h = round(float(C_utm[2]) - ground, 3) if ground is not None else None

    P_utm = Pi - shift
    d = (P_utm - C_utm) @ G2E.T
    az = np.degrees(np.arctan2(d[:, 0], d[:, 1])) % 360
    rng_m = np.hypot(d[:, 0], d[:, 1])
    hull = cv2.convexHull(Qi.astype(np.float32))
    report = {
        "unit_id": a.unit_id, "photo": str(a.photo), "scan": str(a.scan), "calibration": str(a.calibration),
        "scan_gnss": gnss,
        "camera_lat": lat, "camera_lon": lon, "camera_alt_ellipsoid_m": float(C_utm[2]),
        "heading_deg": heading, "pitch_deg": pitch, "roll_deg": roll, "roll_fit_residual": float(rresid),
        "meridian_convergence_deg": gamma, "ground_at_base_ellipsoid_m": ground, "mount_height_m": mount_h,
        "correspondences": int(len(Q)), "inliers": int(len(inl)), "frames_matched": len(per_frame),
        "best_frames": sorted(per_frame, key=lambda t: -t[2])[:5],
        "rms_px": float(np.sqrt(np.mean(res ** 2))), "median_px": float(np.median(res)),
        "heldout_median_px": float(np.median(held)),
        "bootstrap_sd": {"heading_deg": sd[0], "pitch_deg": sd[1], "roll_deg": sd[2], "position_m": list(sd[3:])},
        "inlier_azimuth_deg_p5_p50_p95": list(np.percentile(az, [5, 50, 95])),
        "inlier_range_m_p5_p50_p95": list(np.percentile(rng_m, [5, 50, 95])),
        "inlier_photo_coverage": float(cv2.contourArea(hull) / photo.size),
        "frame_step": a.frame_step,
    }
    if a.check_csv:
        pts = {row["Name"]: row for row in csv.DictReader(open(a.check_csv, newline="", encoding="utf-8-sig"))}
        if a.check_point in pts:
            cp = pts[a.check_point]
            e, n = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(
                float(cp["Longitude"]), float(cp["Latitude"]))
            report["check_point"] = {"name": a.check_point,
                                     "horizontal_m": math.hypot(C_utm[0] - e, C_utm[1] - n)}
            if str(cp.get("Ellipsoidal height", "")).strip():
                report["check_point"]["camera_above_m"] = float(C_utm[2]) - float(cp["Ellipsoidal height"])

    pose_config = {"mount_height_m": mount_h, "camera_lat": round(lat, 9), "camera_lon": round(lon, 9),
                   "heading_deg": round(heading, 2), "pitch_deg": round(pitch, 2), "roll_deg": round(roll, 2)}
    tag = f"{a.unit_id}_{a.date}"
    if frames_ok:
        json.dump(pose_config, open(out / f"pose_config_{tag}.json", "w"), indent=2)
    json.dump(report, open(out / f"scan_pose_report_{tag}.json", "w"), indent=2, default=float)
    np.savez(out / f"scan_pose_matches_{tag}.npz", pts2=Q, pts3_local=P, inliers=inl, shift=shift)
    if not frames_ok:
        raise SystemExit(f"no pose config written: scan frames behind the pose have no RTK fix (see {out}/"
                         f"scan_pose_report_{tag}.json, scan_gnss). Use --allow-no-rtk-fix to write it anyway.")

    print(f"PnP inliers {len(inl)}/{len(Q)}, RMS {report['rms_px']:.2f} px, held-out median {report['heldout_median_px']:.2f} px, "
          f"photo coverage {report['inlier_photo_coverage'] * 100:.0f}%")
    print(f"heading {heading:.2f} ± {sd[0]:.2f}  pitch {pitch:.2f} ± {sd[1]:.2f}  roll {roll:.2f} ± {sd[2]:.2f} deg; "
          f"position ± {np.linalg.norm(sd[3:]) * 100:.1f} cm (noise only)")
    print(f"camera alt {C_utm[2]:.3f} m ellipsoidal, mount height {mount_h} m")
    if mount_h is not None and mount_h < 0.3:
        print(f"WARNING: mount height {mount_h} m is implausible: the ground ring 0.3-0.8 m around the camera "
              "probably caught the pole, tree or unit; check the camera height against a taped height or the "
              "RTK points before packaging")
    if "check_point" in report:
        print("check point:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in report["check_point"].items()})
    print(f"wrote {out}/pose_config_{tag}.json; check it with scan_pose_overlay.py before uploading")


if __name__ == "__main__":
    main()
