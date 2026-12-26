"""scan_to_pose.check_scan_gnss: a scan without an RTK fix stops the pose scripts.

On 2026-07-15 a scan with no RTK fix (every reading autonomous, about 1 m) gave poses that
reprojected well but were 2.4 to 4.2 m off; nothing in the pose showed it.
"""
import csv
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from scan_to_pose import check_scan_gnss, scan_gnss_quality  # noqa: E402


def _scan(tmp_path, indicators=None, sigma=None):
    """A minimal Pix4DCatch folder: geolocations/rtkGPS.csv and/or OPF frame sigmas."""
    if indicators is not None:
        (tmp_path / "geolocations").mkdir()
        with open(tmp_path / "geolocations" / "rtkGPS.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["Timestamp", "GPSLatitude", "GPSLongitude", "HAccuracy", "qualityIndicator"])
            for i, q in enumerate(indicators):
                w.writerow([i, 0.0, 0.0, 0.02, q])
    if sigma is not None:
        (tmp_path / "opf_files").mkdir()
        caps = [{"id": i, "geolocation": {"coordinates": [0, 0, 0], "sigmas": [sigma, sigma * 0.9, 2 * sigma]}}
                for i in range(5)]
        (tmp_path / "opf_files" / "input_cameras.json").write_text(json.dumps({"captures": caps}))
    return tmp_path


def test_fixed_scan_passes(tmp_path):
    s = _scan(tmp_path, ["rtkFixed"] * 95 + ["rtkFloat"] * 5, sigma=0.025)
    q = check_scan_gnss(s)
    assert q["ok"] is True
    assert q["fixed_fraction"] == pytest.approx(0.95)
    assert q["counts"] == {"rtkFixed": 95, "rtkFloat": 5}
    assert q["sigma_h_median_m"] == pytest.approx(0.025)


def test_mostly_fixed_scan_passes(tmp_path):
    # 2026-04-24: 87% fixed, the rest float or differential, frame sigma 3.7 cm: a good scan
    s = _scan(tmp_path, ["rtkFixed"] * 87 + ["rtkFloat"] * 12 + ["differential"], sigma=0.037)
    assert check_scan_gnss(s)["ok"] is True


def test_fixed_csv_but_large_frame_sigma_stops(tmp_path):
    s = _scan(tmp_path, ["rtkFixed"] * 100, sigma=0.6)
    with pytest.raises(SystemExit):
        check_scan_gnss(s)


def test_autonomous_scan_stops(tmp_path):
    # the 2026-07-15 case: 534 of 534 readings autonomous, frame sigma about 1 m
    s = _scan(tmp_path, ["autonomous"] * 534, sigma=1.035)
    with pytest.raises(SystemExit, match="not RTK-fixed"):
        check_scan_gnss(s)


def test_partly_fixed_scan_stops(tmp_path):
    # e.g. 243 of 1440 fixed: the frame sigmas alone might look fine, the CSV decides
    s = _scan(tmp_path, ["rtkFixed"] * 243 + ["rtkFloat"] * 660 + ["differential"] * 537, sigma=0.05)
    with pytest.raises(SystemExit):
        check_scan_gnss(s)


def test_allow_flag_warns_instead(tmp_path, capsys):
    s = _scan(tmp_path, ["differential"] * 10)
    q = check_scan_gnss(s, allow=True)
    assert q["ok"] is False
    assert "WARNING" in capsys.readouterr().out


def test_without_csv_uses_frame_sigma(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    assert scan_gnss_quality(_scan(tmp_path / "a", sigma=0.03))["ok"] is True
    with pytest.raises(SystemExit):
        check_scan_gnss(_scan(tmp_path / "b", sigma=1.1))


def test_nothing_to_judge_by_warns(tmp_path, capsys):
    q = check_scan_gnss(tmp_path)
    assert q["ok"] is None
    assert "unknown" in capsys.readouterr().out
