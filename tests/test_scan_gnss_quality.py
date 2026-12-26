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


def _caps(tmp_path, caps):
    (tmp_path / "opf_files").mkdir()
    (tmp_path / "opf_files" / "input_cameras.json").write_text(json.dumps(caps))
    return tmp_path


@pytest.mark.parametrize("caps", [[1, 2], {"captures": None}, {"captures": [{"geolocation": None}]},
                                  {"captures": [{"geolocation": {"sigmas": None}}]}])
def test_malformed_opf_gives_unknown_not_a_crash(tmp_path, caps):
    assert scan_gnss_quality(_caps(tmp_path, caps))["sigma_h_median_m"] is None


def test_one_bad_capture_does_not_drop_the_sigma_test(tmp_path):
    good = [{"geolocation": {"sigmas": [1.0, 1.0, 2.0]}} for _ in range(5)]
    s = _caps(tmp_path, {"captures": good + [{"geolocation": {"sigmas": [0.5]}}]})
    assert scan_gnss_quality(s)["sigma_h_median_m"] == pytest.approx(1.0)
    with pytest.raises(SystemExit):
        check_scan_gnss(s)


def test_nan_sigmas_are_skipped(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    caps = [{"geolocation": {"sigmas": [0.02, 0.02, 0.05]}} for _ in range(3)]
    caps.append({"geolocation": {"sigmas": [float("nan"), 5.0, 1.0]}})
    q = scan_gnss_quality(_caps(tmp_path / "a", {"captures": caps}))
    assert q["sigma_h_median_m"] == pytest.approx(0.02)
    # a lone NaN capture: unknown, not a NaN median (the report must stay valid JSON)
    q = scan_gnss_quality(_caps(tmp_path / "b", {"captures": [{"geolocation": {"sigmas": [float("nan"), 0.01, 1]}}]}))
    assert q["sigma_h_median_m"] is None
    json.dumps(q, allow_nan=False)


def test_huge_sigma_is_skipped(tmp_path):
    (tmp_path / "opf_files").mkdir()
    (tmp_path / "opf_files" / "input_cameras.json").write_text(
        '{"captures": [{"geolocation": {"sigmas": [1%s, 1, 1]}}]}' % ("0" * 400))
    assert scan_gnss_quality(tmp_path)["sigma_h_median_m"] is None


def test_missing_quality_column_is_unknown(tmp_path):
    (tmp_path / "geolocations").mkdir()
    (tmp_path / "geolocations" / "rtkGPS.csv").write_text("\ufeffTimestamp,HAccuracy\n1,0.02\n")
    assert scan_gnss_quality(tmp_path)["fixed_fraction"] is None


def test_bom_before_quality_column(tmp_path):
    (tmp_path / "geolocations").mkdir()
    (tmp_path / "geolocations" / "rtkGPS.csv").write_text("\ufeffqualityIndicator,HAccuracy\nrtkFixed,0.02\n")
    assert scan_gnss_quality(tmp_path)["fixed_fraction"] == 1.0


@pytest.mark.parametrize("module", ["scan_to_pose", "scan_rotation_pose"])
def test_main_stops_on_an_unfixed_scan_before_anything_else(tmp_path, monkeypatch, module):
    import importlib
    mod = importlib.import_module(module)
    s = _scan(tmp_path, ["autonomous"] * 20, sigma=1.0)
    monkeypatch.setattr(sys, "argv", [module, "--scan", str(s), "--photo", "missing.jpg",
                                      "--calibration", "missing.json", "--unit-id", "X", "--out-dir", "nowhere"]
                        + (["--camera-alt", "100"] if module == "scan_rotation_pose" else []))
    with pytest.raises(SystemExit, match="not RTK-fixed"):
        mod.main()


def test_nan_in_second_sigma_is_skipped(tmp_path):
    # max(0.02, nan) is 0.02: a capture with a NaN component must not count as a good sigma
    (tmp_path / "opf_files").mkdir()
    (tmp_path / "opf_files" / "input_cameras.json").write_text(json.dumps(
        {"captures": [{"geolocation": {"sigmas": [0.02, float("nan"), 1]}}]}))
    assert scan_gnss_quality(tmp_path)["sigma_h_median_m"] is None
