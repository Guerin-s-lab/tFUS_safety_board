"""AI interface checks: py -B -m pytest tests/test_ai_api.py

The first tests are the important ones: whatever an AI does, no frame that could start or prepare a shot
reaches the safety board.
"""

import ast
import io
import json
import os
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

import tfus_ai  # noqa: E402  (also puts python/ on the path)
import board  # noqa: E402
from tfus_ai import api as api_module  # noqa: E402
from tfus_ai import server  # noqa: E402
from tfus_ai.guard import FiringForbidden, GuardedSerial, check_frame  # noqa: E402
from tfus_ai.registry import tools as tool_table  # noqa: E402

PACKAGE = ROOT / "tfus_ai"
SHOT = {"transducer": "BrainSonix 30 mm", "prf_hz": 10, "pulse_ms": 10, "drive_v": 2.0, "tukey": 0.5,
        "tr_s": 2, "on_tr": 15, "off_tr": 15, "blocks": 5}
REFERENCE = Path(os.environ.get("MBN_REFERENCE_DIR", ROOT.parents[3] / "4_MBN" / "MBN_victor"))


def frame(kind, payload=b""):
    """A well-formed frame as the console would send it."""
    return board.BoardProtocol.encode(kind, 1, 7, payload)


@pytest.fixture
def api(tmp_path, monkeypatch):
    """An API whose shot and report folders are temporary."""
    monkeypatch.setattr(api_module, "SHOT_FOLDER", tmp_path / "protocols")
    monkeypatch.setattr(api_module, "REPORTS_FOLDER", tmp_path / "reports")
    instance = tfus_ai.TfusApi()
    yield instance
    instance.close()


# =============================================================================
# The guard: nothing that could start or prepare a shot gets through
# =============================================================================

def test_guard_allows_only_read_and_stop_commands():
    for kind in (board.STATUS, board.SESSION, board.HEARTBEAT, board.STOP, board.ESTOP):
        assert check_frame(frame(kind)) == kind
    assert check_frame(frame(board.PA_POWER, b"\x00")) == board.PA_POWER


@pytest.mark.parametrize("kind, payload", [
    (board.START, b"\x00\x00\x00\x00"),
    (board.CONFIG, bytes(48)),
    (board.CLEAR, b""),
    (board.PA_POWER, b"\x01"),
    (board.PA_POWER, b""),
    (99, b""),
    (0, b""),
])
def test_guard_refuses_everything_else(kind, payload):
    with pytest.raises(FiringForbidden):
        check_frame(frame(kind, payload))


def test_guard_refuses_malformed_frames():
    good = frame(board.STOP)
    for bad in (b"", b"\xa5\x5a", good[:-1], good + b"\x00", good[:-1] + bytes([good[-1] ^ 1]), b"\x00" + good[1:]):
        with pytest.raises(FiringForbidden):
            check_frame(bad)
    # two frames in one write: refused, so a START cannot ride behind a STATUS
    with pytest.raises(FiringForbidden):
        check_frame(frame(board.STATUS) + frame(board.START, bytes(4)))


def test_guarded_serial_never_forwards_a_refused_frame():
    class Raw:
        def __init__(self):
            self.written = []

        def write(self, data):
            self.written.append(data)
            return len(data)

        def read(self, size=1):
            return b""

        def close(self):
            pass

    raw = Raw()
    port = GuardedSerial(raw)
    port.write(frame(board.STATUS))
    for kind, payload in ((board.START, bytes(4)), (board.CONFIG, bytes(48)), (board.CLEAR, b""), (board.PA_POWER, b"\x01")):
        with pytest.raises(FiringForbidden):
            port.write(frame(kind, payload))
    assert raw.written == [frame(board.STATUS)]


def test_api_package_has_no_way_to_start_a_shot():
    """The package never imports the console's emission code and never names the commands the guard refuses."""
    forbidden_modules = {"app", "board_view", "console_panels", "shot_dialog", "firmware_flash", "calibration_view"}
    forbidden_names = {"START", "CONFIG", "CLEAR", "fire_shot", "start", "start_triggered", "arm"}
    attribute_ok = {"start"}   # Thread.start() is a thread, not a shot
    for path in PACKAGE.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom):
                names = {(node.module or "").split(".")[0]}
            else:
                names = set()
            assert not names & forbidden_modules, f"{path.name} imports {names & forbidden_modules}"
            if path.name != "guard.py":
                if isinstance(node, ast.Attribute):
                    assert node.attr in attribute_ok or node.attr not in forbidden_names, f"{path.name} uses .{node.attr}"
                if isinstance(node, ast.Name):
                    assert node.id not in forbidden_names, f"{path.name} uses {node.id}"
                if isinstance(node, ast.FunctionDef):
                    assert node.name not in forbidden_names, f"{path.name} defines {node.name}"


def test_no_tool_can_fire():
    names = set(tool_table())
    assert not {n for n in names if n.endswith(("start", "fire", "arm", "shoot", "emit", "config_send", "clear_faults"))}
    assert not [n for n in names if "phantom" in n or "flash" in n]


# =============================================================================
# The board through the guard, on the offline simulator
# =============================================================================

def wait_for(condition, seconds=5.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        value = condition()
        if value:
            return value
        time.sleep(0.05)
    raise AssertionError("timed out")


def test_board_simulator_read_and_stop_but_never_start(api):
    api.board_connect("Simulator")
    status = wait_for(lambda: api.board_status().get("state"))
    assert status in board.STATES
    assert api.board_status()["configured"] is False
    assert api.board_rails() and api.board_conditions()["conditions"]
    stop = api.board_stop()
    assert stop["accepted"] is True

    # an AI that tries to go around the tools still hits the guard, and the board never leaves its safe state
    for kind, payload in ((board.START, bytes(4)), (board.CONFIG, bytes(48)), (board.CLEAR, b""), (board.PA_POWER, b"\x01")):
        with pytest.raises(FiringForbidden):
            api.board.send(kind, payload)
    assert api.board_status()["state"] in ("BOOT", "SAFE")
    assert api.board_status()["configured"] is False
    assert api.board_amplifier_off()["accepted"] is True

    estop = api.board_emergency_stop()
    assert estop["accepted"] is True
    wait_for(lambda: api.board_status()["state"] == "FAULT")
    assert "STOP" in api.board_status()["faults"]
    with pytest.raises(FiringForbidden):   # a latched emergency stop is cleared by a person only
        api.board.send(board.CLEAR)
    assert api.board_status()["state"] == "FAULT"


def test_board_config_preview_is_not_sent(api):
    api.board_connect("Simulator")
    preview = api.board_config_preview(SHOT, profile_id=board.SimBoard.PROFILE_ID, forward_peak_w=2, reflected_peak_w=2,
                                       short_average_w=1, long_average_w=0.1)
    assert preview["sent"] is False and len(preview["payload_hex"]) == 96
    wait_for(lambda: api.board_status().get("state"))
    assert api.board_status()["configured"] is False


def test_board_calls_need_a_connection(api):
    with pytest.raises(RuntimeError):
        api.board_stop()


# =============================================================================
# Safety evaluation, timing, shots, reports
# =============================================================================

def test_evaluate_shot_matches_the_console_evaluator(api):
    import safety
    result = api.evaluate_shot(SHOT)
    td = api._transducer(SHOT["transducer"])
    expected = safety.evaluate({
        "f0_mhz": td["f0_mhz"], "drive_v": 2.0, "sensitivity_kpa_v": td["kpa_per_v"], "prf_hz": 10, "pulse_ms": 10,
        "duration_s": 30, "rest_s": 30, "tr_s": 2, "on_tr": 15, "off_tr": 15, "blocks": 5, "total_s": 300,
        "margin_pct": 0, "tukey": 0.5, "depth_cm": 0.0}, api.evaluator.limits)
    assert result["metrics"]["MI"]["value"] == pytest.approx(expected["mi"])
    assert result["metrics"]["ISPTA"]["value"] == pytest.approx(expected["ispta"])
    assert result["max_drive_v"] == pytest.approx(expected["v_threshold"])
    assert result["limits"] == "FDA" and result["within_limits"] is True
    assert result["total_pulses"] == 5 * 300


def test_max_drive_voltage_is_the_edge_of_the_limits(api):
    top = api.max_drive_voltage(SHOT)["max_drive_v"]
    assert api.evaluate_shot(dict(SHOT, drive_v=top))["within_limits"] is True
    over = api.evaluate_shot(dict(SHOT, drive_v=top + 0.5))
    assert over["within_limits"] is False and over["failures"]


def test_the_api_has_no_phantom_mode(api):
    assert api.safety_limits()["name"] == "FDA"
    assert api.safety_limits()["limits"]["mi"]["max"] == 1.9
    assert api.evaluate_shot(dict(SHOT, drive_v=80))["within_limits"] is False


def test_bad_shots_are_refused_with_a_reason(api):
    with pytest.raises(ValueError, match="lacks"):
        api.evaluate_shot({"prf_hz": 10})
    with pytest.raises(ValueError, match="unknown transducer"):
        api.evaluate_shot(dict(SHOT, transducer="nope"))
    with pytest.raises(ValueError):
        api.evaluate_shot(dict(SHOT, drive_v=-1))


def test_timing_helpers(api):
    assert api.pulse_timing({"prf_hz": 10, "on_ms": 10}) == pytest.approx(
        {"prf_hz": 10, "on_ms": 10, "off_ms": 90, "duty_pct": 10})
    with pytest.raises(ValueError):
        api.pulse_timing({"prf_hz": 10})
    assert api.session_schedule(2, 15, 15, 5) == {"on_s": 30, "off_s": 30, "total_s": 300, "acq_min": 5}
    envelope = api.pulse_envelope(SHOT, max_points=50)
    assert len(envelope["time_ms"]) <= 60 and envelope["v_threshold"] > 0


def test_shot_files_and_reports_stay_in_their_folders(api, tmp_path):
    assert api.save_shot("mine", SHOT)["saved"].endswith("mine.json")
    assert api.list_shots() == {"shots": ["mine.json"]}
    assert api.load_shot("mine")["drive_v"] == 2.0
    for bad in ("../x", "a/b", "..", "x y"):
        with pytest.raises(ValueError):
            api.save_shot(bad, SHOT)
    saved = api.export_report(SHOT, note="check")
    assert saved["within_limits"] is True
    name = Path(saved["saved"]).name
    report = api.read_report(name)
    assert report["outcome"].startswith("evaluated only") and report["phantom_mode"] is False
    assert api.list_reports() == {"reports": [name]}
    # the console's Import reads the file as it is
    data = json.loads((tmp_path / "protocols" / "mine.json").read_text())
    assert data["tfus_shot"] == 1 and all(k in data for k in api_module.SHOT_REQUIRED)


# =============================================================================
# Calibration
# =============================================================================

def test_calibration_read_and_evaluate_without_saving(api):
    status = api.calibration_status()
    assert status["total"] == len(status["steps"]) and {s["id"] for s in status["steps"]} >= {"orientation", "rms", "fast"}
    step = api.calibration_step("orientation")
    assert step["guide"] and step["fields"]
    good = api.calibration_evaluate("orientation", {"base_ch0_mv": 10, "base_ch1_mv": 10, "sig_ch0_mv": 200, "sig_ch1_mv": 20})
    assert good["pass"] is True
    bad = api.calibration_evaluate("orientation", {"base_ch0_mv": 10, "base_ch1_mv": 10, "sig_ch0_mv": 20, "sig_ch1_mv": 200})
    assert bad["pass"] is False
    with pytest.raises(ValueError):
        api.calibration_evaluate("nope")


def test_calibration_save_goes_to_a_store_we_choose(api, tmp_path):
    import calibration
    api.calibrations = calibration.Store(tmp_path / "cal.json")
    api.calibration_save("orientation", {"base_ch0_mv": 10, "base_ch1_mv": 10, "sig_ch0_mv": 200, "sig_ch1_mv": 20}, note="bench")
    record = api.calibration_step("orientation")["record"]
    assert record["verdict"] == "pass" and record["note"].startswith("[recorded through the AI interface]")
    api.calibration_clear("orientation")
    assert api.calibration_step("orientation")["record"] is None


# =============================================================================
# Jobs and MBN
# =============================================================================

def test_jobs_run_report_and_cancel(api):
    def quick(job):
        job.log("hello")
        job.set_progress(1, 2)
        return {"x": 1}

    started = api._job("test", "quick", quick)
    state = wait_for(lambda: api.job_status(started["job_id"])["state"] in ("done", "failed") and api.job_status(started["job_id"]))
    assert state["state"] == "done" and state["result"] == {"x": 1} and state["progress"] == {"done": 1, "total": 2}

    def slow(job):
        while not job.is_cancelled():
            time.sleep(0.01)

    running = api._job("test", "slow", slow)
    with pytest.raises(RuntimeError, match="still running"):
        api._job("test", "second", quick)
    api.job_cancel(running["job_id"])
    wait_for(lambda: api.job_status(running["job_id"])["state"] == "cancelled")


def test_failed_job_reports_its_error(api):
    def broken(job):
        raise FileNotFoundError("no such subject")

    started = api._job("test", "broken", broken)
    state = wait_for(lambda: api.job_status(started["job_id"])["state"] == "failed" and api.job_status(started["job_id"]))
    assert "no such subject" in state["error"]


def test_mbn_inspect_subject_and_missing_results(api, tmp_path):
    info = api.mbn_inspect_subject(str(tmp_path))
    assert info["ready_for_precalc"] is False and info["result_folders"] == []
    with pytest.raises(FileNotFoundError):
        api.mbn_open_results(str(tmp_path))
    with pytest.raises(RuntimeError, match="no results open"):
        api.mbn_summary()


@pytest.mark.skipif(not (REFERENCE / "Simulation_BrainSonix35").is_dir(), reason="reference MBN results not on this machine")
def test_mbn_planning_on_real_results(api):
    opened = api.mbn_open_results(str(REFERENCE / "Simulation_BrainSonix35"))
    assert opened["positions"] > 100
    summary = api.mbn_summary()["targets"]
    assert len(summary) == len(opened["targets"])
    best = api.mbn_best_position("Left Thalamus")
    assert best["pose"] == summary[0]["best_pose"]
    assert api.mbn_best_position(1)["pose"] == best["pose"]
    top = api.mbn_target_positions("Left Thalamus", top=3)["positions"]
    assert top[0]["pose"] == best["pose"] and top[0]["intensity"] >= top[-1]["intensity"]
    where = api.mbn_position(best["pose"], top=5)
    assert where["targets"][0]["name"] == "Left Thalamus" and len(where["targets"]) == 5
    near = api.mbn_nearest_position(*best["center_mm"])
    assert near["pose"] == best["pose"] and near["distance_mm"] < 1e-6
    with pytest.raises(ValueError):
        api.mbn_best_position("no such nucleus")
    report = api.read_report(Path(api.export_report(SHOT)["saved"]).name)
    assert report["mbn"]["ready"] is True


# =============================================================================
# MCP server and command line
# =============================================================================

def run_server(messages, api):
    stdin = io.StringIO("".join(json.dumps(m) + "\n" for m in messages))
    stdout = io.StringIO()
    server.serve(api, stdin, stdout)
    return [json.loads(line) for line in stdout.getvalue().splitlines()]


def test_mcp_server_lists_and_calls_tools(api):
    replies = run_server([
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "evaluate_shot", "arguments": {"shot": SHOT}}},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "board_start", "arguments": {}}},
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "evaluate_shot", "arguments": {}}},
        {"jsonrpc": "2.0", "id": 6, "method": "bogus"},
    ], api)
    by_id = {reply["id"]: reply for reply in replies}
    assert by_id[1]["result"]["capabilities"] == {"tools": {}}
    listed = {t["name"]: t for t in by_id[2]["result"]["tools"]}
    assert "evaluate_shot" in listed and "board_start" not in listed
    schema = listed["evaluate_shot"]["inputSchema"]
    assert schema["required"] == ["shot"] and schema["properties"]["shot"]["type"] == "object"
    assert "FDA" in listed["evaluate_shot"]["description"]
    assert listed["mbn_prepare"]["inputSchema"]["required"] == ["folder"]
    assert listed["board_connect"]["inputSchema"]["properties"]["port"]["default"] == "Simulator"
    ok = json.loads(by_id[3]["result"]["content"][0]["text"])
    assert by_id[3]["result"]["isError"] is False and ok["within_limits"] is True
    assert by_id[4]["result"]["isError"] is True and "UnknownTool" in by_id[4]["result"]["content"][0]["text"]
    assert by_id[5]["result"]["isError"] is True and "BadArguments" in by_id[5]["result"]["content"][0]["text"]
    assert by_id[6]["error"]["code"] == -32601


def test_a_refused_command_is_reported_as_an_error_not_a_crash(api):
    table = tool_table(api)
    api.board_connect("Simulator")
    # no tool sends START, so the nearest an AI can get is the raw link, which the guard stops
    payload, failed = server.call(api, table, "board_stop", {})
    assert not failed and payload["accepted"] is True
    with pytest.raises(FiringForbidden):
        api.board.send(board.START, bytes(4))


def test_every_tool_is_documented(api):
    for name, (_function, spec) in tool_table(api).items():
        assert spec["description"], name
        for pname, prop in spec["inputSchema"]["properties"].items():
            if pname in spec["inputSchema"]["required"]:
                assert "description" in prop, f"{name}.{pname}"
