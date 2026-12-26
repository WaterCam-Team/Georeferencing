"""scan_to_pose.used_frames_gnss / report_used_frames: the RTK fix of the scan frames a pose is built from.

check_scan_gnss passes a scan that is RTK-fixed for only part of its readings (at least half). The matches
can still fall in the unfixed part, where a frame's position is about 1 m off, and the pose with them.
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from scan_to_pose import report_used_frames, used_frames_gnss  # noqa: E402


def _scan(tmp_path, sigmas):
    """A minimal Pix4DCatch project: one frame per entry of `sigmas` (None: no position)."""
    (tmp_path / "opf_files").mkdir()
    (tmp_path / "opf_files" / "camera_list.json").write_text(json.dumps(
        {"cameras": [{"id": i, "uri": f"../images/Image_{i}.jpg"} for i in range(len(sigmas))]}))
    (tmp_path / "opf_files" / "input_cameras.json").write_text(json.dumps({"captures": [
        {"cameras": [{"id": i}], **({"geolocation": {"sigmas": [s, s, s]}} if s is not None else {})}
        for i, s in enumerate(sigmas)]}))
    return tmp_path


def test_partly_fixed_scan_depends_on_the_frames_used(tmp_path):
    s = _scan(tmp_path, [0.02, 0.03, 1.1, 0.02])
    assert used_frames_gnss(s, ["Image_0.jpg", "Image_1.jpg"])["used_frames_without_fix"] == 0
    q = used_frames_gnss(s, ["Image_1.jpg", "Image_2.jpg", "Image_3.jpg"])
    assert q["used_frames"] == 3 and q["used_frames_without_fix"] == 1 and q["frames_without_fix"] == ["Image_2.jpg"]


def test_missing_position_or_unknown_frame_counts_as_unfixed(tmp_path):
    s = _scan(tmp_path, [0.02, None])
    assert used_frames_gnss(s, ["Image_1.jpg", "Image_9.jpg"])["used_frames_without_fix"] == 2


def test_names_with_folders_and_duplicates(tmp_path):
    s = _scan(tmp_path, [0.02])
    q = used_frames_gnss(s, ["Image_0.jpg", "../images/Image_0.jpg"])
    assert q["used_frames"] == 1 and q["used_frames_without_fix"] == 0


@pytest.mark.parametrize("bad", ["not json", "[1, 2]", '{"captures": null}'])
def test_malformed_opf_counts_frames_as_unfixed_without_crashing(tmp_path, bad):
    s = _scan(tmp_path, [0.02])
    (s / "opf_files" / "input_cameras.json").write_text(bad)
    assert used_frames_gnss(s, ["Image_0.jpg"])["used_frames_without_fix"] == 1


def test_report_used_frames_updates_summary_and_blocks_unless_allowed(tmp_path, capsys):
    s = _scan(tmp_path, [0.02, 1.0])
    g = {"ok": True}
    assert report_used_frames(s, ["Image_0.jpg"], g) is True and g["used_frames_without_fix"] == 0
    g = {"ok": True}
    assert report_used_frames(s, ["Image_0.jpg", "Image_1.jpg"], g) is False
    assert g["used_frames_without_fix"] == 1 and "WARNING" in capsys.readouterr().out
    assert report_used_frames(s, ["Image_1.jpg"], {}, allow=True) is True
    json.dumps(g, allow_nan=False)


@pytest.mark.parametrize("sig", [[0.02, float("nan"), 0.1], [float("nan"), 0.02, 0.1], [0.02, -1.0, 0.1], [0.02, float("inf"), 1]])
def test_bad_sigma_component_is_not_fixed(tmp_path, sig):
    s = _scan(tmp_path, [0.02])
    (s / "opf_files" / "input_cameras.json").write_text(json.dumps({"captures": [{"cameras": [{"id": 0}], "geolocation": {"sigmas": sig}}]}))
    assert used_frames_gnss(s, ["Image_0.jpg"])["used_frames_without_fix"] == 1


def test_unhashable_camera_id_does_not_crash(tmp_path):
    s = _scan(tmp_path, [0.02])
    (s / "opf_files" / "input_cameras.json").write_text(json.dumps({"captures": [
        {"cameras": [{"id": [0]}], "geolocation": {"sigmas": [0.02, 0.02, 0.05]}},
        {"cameras": [{"id": 0}], "geolocation": {"sigmas": [0.02, 0.02, 0.05]}}]}))
    assert used_frames_gnss(s, ["Image_0.jpg"])["used_frames_without_fix"] == 0
