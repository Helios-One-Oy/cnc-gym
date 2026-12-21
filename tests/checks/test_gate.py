"""The gate on the worked example of docs/SUBMISSION.md and on known-bad edits of it."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from cncgym.checks.gate import check, exit_code

FIX = Path(__file__).resolve().parent / "fixtures" / "plate2"
TASK = FIX / "task"


def _sub(tmp_path: Path, nc_edits=(), tools_edit=None) -> Path:
    out = tmp_path / "out"
    shutil.copytree(FIX / "out", out)
    nc = out / "nc" / "O1001.nc"
    text = nc.read_text()
    for old, new in nc_edits:
        assert old in text, old
        text = text.replace(old, new, 1)
    nc.write_text(text)
    if tools_edit:
        t = json.loads((out / "tools.json").read_text())
        tools_edit(t)
        (out / "tools.json").write_text(json.dumps(t))
    return out


def _codes(rep):
    return {f["code"] for f in rep["failures"]}


def test_good_example_passes(tmp_path):
    rep = check(TASK, FIX / "out", json_path=tmp_path / "gate.json")
    assert rep["gate"] == "pass", rep["failures"]
    assert rep["passed"] is True
    assert exit_code(rep) == 0
    assert rep["stats"]["tools_used"] == [1, 2, 3]
    saved = json.loads((tmp_path / "gate.json").read_text())
    assert set(saved) >= {"gate", "passed", "failures", "warnings", "stats"}


def test_cli_exit_codes(tmp_path):
    ok = subprocess.run([sys.executable, "-m", "cncgym", "check", str(TASK), str(FIX / "out")], capture_output=True)
    assert ok.returncode == 0, ok.stdout.decode()
    empty = tmp_path / "empty"
    empty.mkdir()
    bad = subprocess.run([sys.executable, "-m", "cncgym", "check", str(TASK), str(empty), "--json",
                          str(tmp_path / "r.json")], capture_output=True)
    assert bad.returncode == 2
    assert json.loads((tmp_path / "r.json").read_text())["gate"] == "invalid"


def _fails(rep, code):
    assert rep["gate"] == "fail", rep
    assert code in _codes(rep), [(f["code"], f["message"]) for f in rep["failures"]]
    return [f for f in rep["failures"] if f["code"] == code]


def test_gouge(tmp_path):
    out = _sub(tmp_path, [("G1 Z0. F30.", "G1 Z-0.03 F30.")])
    rows = _fails(check(TASK, out), "gouge")
    assert any(r["file"] == "O1001.nc" and r["line"] > 0 for r in rows)


def test_unfinished_face(tmp_path):
    out = _sub(tmp_path, [("G1 Z0. F30.", "G1 Z0.03 F30.")])
    _fails(check(TASK, out), "leftover")


def test_unfinished_hole(tmp_path):
    out = _sub(tmp_path, [("G98 G83 Z-0.6 R0.1 Q0.15 F18.\nX2.\n", "G98 G83 Z-0.6 R0.1 Q0.15 F18.\n")])
    _fails(check(TASK, out), "leftover")


def test_rapid_into_stock(tmp_path):
    out = _sub(tmp_path, [("G43 H3 Z1. M08\n", "G43 H3 Z1. M08\nG0 Z-0.3\nZ1.\n")])
    rows = _fails(check(TASK, out), "rapid_through_stock")
    assert any(r["file"] == "O1001.nc" for r in rows)


def test_missing_tool_length_offset(tmp_path):
    out = _sub(tmp_path, [("G43 H2 Z1. M08", "Z1. M08")])
    rows = _fails(check(TASK, out), "g43_h")
    assert rows[0]["file"] == "O1001.nc" and rows[0]["line"] > 0


def test_missing_units_and_work_offset(tmp_path):
    out = _sub(tmp_path, [("G20\n", ""), ("G0 G90 G54 X-1.2 Y0.5", "G0 G90 X-1.2 Y0.5")])
    rep = check(TASK, out)
    assert rep["gate"] in ("fail", "invalid")
    assert {"units", "wcs"} & _codes(rep), rep["failures"]


def test_tool_not_in_crib(tmp_path):
    def edit(t):
        t["tools"][1]["crib_id"] = "SPOT-0.333-77"
    _fails(check(TASK, _sub(tmp_path, tools_edit=edit)), "tool_not_in_crib")


def test_feed_over_machine(tmp_path):
    _fails(check(TASK, _sub(tmp_path, [("X4.2 F60.", "X4.2 F900.")])), "feed")


def test_rpm_over_machine(tmp_path):
    _fails(check(TASK, _sub(tmp_path, [("S6000 M03", "S12000 M03")])), "rpm")


def test_holder_collision(tmp_path):
    def edit(t):
        t["tools"][2]["stickout"] = 0.45
    rep = check(TASK, _sub(tmp_path, tools_edit=edit))
    _fails(rep, "holder_collision")


def test_machine_option(tmp_path):
    """check --machine judges against another machine definition (human references that ran at 12,000 rpm)."""
    out = _sub(tmp_path, [("S6000 M03", "S12000 M03")])
    _fails(check(TASK, out), "rpm")
    from cncgym.checks.crib import machine, shop_dir
    m = json.loads((shop_dir() / "machine.json").read_text())
    m.update(name="test mill 12k", max_rpm=12000)
    mf = tmp_path / "machine.json"
    mf.write_text(json.dumps(m))
    rep = check(TASK, out, machine=mf)
    assert rep["gate"] == "pass", rep["failures"]
    assert rep["stats"]["machine"] == "test mill 12k"
    assert machine()["max_rpm"] == 8100          # the override ends with the check
    cli = subprocess.run([sys.executable, "-m", "cncgym", "check", str(TASK), str(out), "--machine", str(mf)],
                         capture_output=True)
    assert cli.returncode == 0, cli.stdout.decode()


def test_face_mill_45(tmp_path):
    from cncgym.checks.crib import resolve
    t, f, _ = resolve({"number": 1, "crib_id": "FM-3.00-45"})
    assert not f and t["lead_diameter"] > t["diameter"] and t["taper_angle"] == 45

    def edit(t):
        t["tools"][0]["crib_id"] = "FM-2.00-45"
    rep = check(TASK, _sub(tmp_path, tools_edit=edit))
    assert rep["gate"] == "pass", rep["failures"]


def test_many_up_work_offsets(tmp_path):
    """A second station under G55 with the same code: the gate simulates every work offset on the one station."""
    out = _sub(tmp_path)
    nc = out / "nc" / "O1001.nc"
    text = nc.read_text()
    head, body = text.split("(FACE TOP)", 1)
    body, tail = body.rsplit("G28 Y0.", 1)
    nc.write_text(head + "(FACE TOP)" + body + "(STATION 2)\n(FACE TOP)" + body.replace("G54", "G55") + "G28 Y0." + tail)
    rep = check(TASK, out)
    assert rep["gate"] == "pass", rep["failures"]
