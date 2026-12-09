"""`TfusApi`: the console's features as plain function calls that return JSON-safe dictionaries.

Every public method marked `@tool` is one tool for an AI. Nothing here can make the transducer emit: the board
link goes through `guard.GuardedSerial`, and the console's Start code is not imported. Limits are the FDA ones.
"""

import json
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np

import board
import calibration
import safety
import signals
import timing

from . import ROOT
from .board_access import ApiBoard
from .guard import policy as guard_policy
from .jobs import JobManager
from .util import inside, jsonable

SHOT_FOLDER = ROOT / "protocols"
REPORTS_FOLDER = ROOT / "reports"
SHOT_REQUIRED = ("prf_hz", "pulse_ms", "drive_v", "tr_s", "on_tr", "off_tr", "blocks")
DEFAULT_SHOT = {
    "transducer": None, "prf_hz": 10.0, "pulse_ms": 10.0, "tukey": 0.5, "drive_v": 1.0, "derated": False,
    "tr_s": 2.0, "on_tr": 15, "off_tr": 15, "blocks": 5,
}
DEFAULT_STANDOFF_MM = 3.0  # gel pad thickness used by MBN when the transducer file gives none
NO_FIRE = "This API evaluates and prepares; it cannot make the transducer emit."


def tool(function):
    """Mark a method as a tool exposed to the AI."""
    function.is_tool = True
    return function


def _nucleus_key(text):
    """Comparable form of a nucleus name."""
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


class TfusApi:
    """All the console's features except firing."""

    def __init__(self, root=None):
        """`root` is the GUI folder (default: the one this package lives in)."""
        self.root = Path(root) if root else ROOT
        self.evaluator = safety.SafetyEvaluator.from_file()
        self.transducers = None
        self.board = ApiBoard()
        self.jobs = JobManager()
        self.results = None
        self.calibrations = None

    # =============================================================================================
    # 0. Overview
    # =============================================================================================

    @tool
    def overview(self):
        """What this API is, what it may not do, and where to start."""
        return {
            "name": "tFUS console, AI interface",
            "rule": NO_FIRE,
            "policy": guard_policy(),
            "limits": self.evaluator.limits.get("name", "FDA"),
            "groups": {
                "safety": "safety_limits, list_transducers, evaluate_shot, max_drive_voltage, pulse_envelope",
                "timing": "pulse_timing, session_schedule",
                "shots": "shot_template, save_shot, load_shot, list_shots, export_report, list_reports, read_report",
                "board": "board_ports, board_connect, board_status, board_rails, board_conditions, board_tr_events, "
                         "board_stop, board_emergency_stop, board_amplifier_off, board_config_preview, board_reference",
                "calibration": "calibration_status, calibration_step, calibration_evaluate, calibration_save, "
                               "calibration_clear, calibration_export_profile",
                "mbn": "mbn_inspect_subject, mbn_prepare, mbn_precalc, mbn_open_results, mbn_summary, "
                       "mbn_target_positions, mbn_best_position, mbn_position, mbn_nearest_position, "
                       "mbn_read_localite, mbn_read_brainsight",
                "jobs": "job_status, job_list, job_cancel (data preparation and pre-calculation run in the background)",
            },
            "start": "list_transducers, then evaluate_shot with a shot (see shot_template).",
        }

    # =============================================================================================
    # 1. Safety limits and shot evaluation
    # =============================================================================================

    @tool
    def safety_limits(self):
        """The FDA limits (MI, ISPPA, ISPTA), the medium, the derating and the circuit margin used by every check."""
        return jsonable(self.evaluator.limits)

    @tool
    def list_transducers(self):
        """The transducers of the catalog (safety/transducers) with frequency, pressure per volt, focus, aperture."""
        return jsonable({"transducers": self._catalog()})

    @tool
    def shot_template(self):
        """A complete shot with default values, the format used by evaluate_shot and save_shot."""
        shot = dict(DEFAULT_SHOT)
        shot["transducer"] = self._catalog()[0]["name"]
        return shot

    @tool
    def evaluate_shot(self, shot: dict):
        """Check a shot against the FDA limits: MI, ISPPA, ISPTA, ratios, the maximum drive voltage and the verdict.

        Args:
            shot: transducer (name from list_transducers), prf_hz, pulse_ms, drive_v (peak volts at the transducer),
                tukey (0..1, default 0.5), derated (bool, default false), tr_s, on_tr, off_tr, blocks.
        """
        protocol, transducer, shot = self._protocol(shot)
        return self._verdict(protocol, transducer, shot)

    @tool
    def max_drive_voltage(self, shot: dict):
        """Highest drive voltage that stays within every FDA limit for this shot (its drive_v is ignored).

        Args:
            shot: same as evaluate_shot.
        """
        protocol, transducer, shot = self._protocol(shot)
        result = self.evaluator.evaluate(dict(protocol, drive_v=0.0))
        names = {key: self.evaluator.limits["limits"][key]["label"] for key in safety.KEYS}
        return jsonable({
            "transducer": transducer["name"],
            "max_drive_v": result["v_threshold"],
            "limiting_metric": names[result["binding"]],
            "max_drive_v_per_metric": {names[key]: result["vmax"][key] for key in safety.KEYS},
            "errors": result["errors"],
        })

    @tool
    def pulse_envelope(self, shot: dict, max_points: int = 400):
        """The planned drive envelope of three pulses (time in ms, peak volts) and the FDA voltage threshold.

        Args:
            shot: same as evaluate_shot.
            max_points: most points returned (the curve is thinned above this).
        """
        protocol, transducer, shot = self._protocol(shot)
        if not signals.PulseEnvelope.is_valid(protocol):
            raise ValueError("f0, PRF and pulse duration must define a drawable pulse train (duty cycle <= 100 %)")
        times, volts = signals.PulseEnvelope.sample_train(protocol)
        step = max(1, int(np.ceil(len(times) / max(int(max_points), 2))))
        result = self.evaluator.evaluate(protocol)
        return jsonable({"time_ms": times[::step] * 1000, "volts": volts[::step], "v_threshold": result["v_threshold"]})

    # =============================================================================================
    # 2. Timing helpers
    # =============================================================================================

    @tool
    def pulse_timing(self, known: dict):
        """Solve the four linked pulse parameters from any two of them.

        Args:
            known: exactly two of prf_hz, on_ms (T_RF), off_ms (T_gap), duty_pct, for example {"prf_hz": 10, "on_ms": 10}.
        """
        if len(known) != 2 or any(key not in timing.KEYS for key in known):
            raise ValueError(f"give exactly two of {list(timing.KEYS)}")
        first, second = ((key, float(value)) for key, value in known.items())
        solved = timing.PulseTiming.solve(first, second)
        if solved is None:
            raise ValueError("these two values are inconsistent (no valid pulse)")
        return jsonable(solved)

    @tool
    def session_schedule(self, tr_s: float, on_tr: int, off_tr: int, blocks: int):
        """Durations of the ON and OFF blocks and of the whole acquisition, from the MRI TR and the block design.

        Args:
            tr_s: MRI repetition time in seconds.
            on_tr: TRs per ON block.
            off_tr: TRs per OFF rest.
            blocks: number of blocks.
        """
        durations = timing.SessionSchedule.durations(tr_s, on_tr, off_tr, blocks)
        durations["acq_min"] = durations["total_s"] / 60
        return jsonable(durations)

    # =============================================================================================
    # 3. Shot files and reports
    # =============================================================================================

    @tool
    def save_shot(self, name: str, shot: dict):
        """Save a shot as protocols/<name>.json, the file the console's Import button reads.

        Args:
            name: file name without folder (letters, digits, _ - .).
            shot: same as evaluate_shot.
        """
        _protocol, _transducer, shot = self._protocol(shot)
        path = self._file(SHOT_FOLDER, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"tfus_shot": 1, **jsonable(shot)}, indent=2), encoding="utf-8")
        return {"saved": str(path)}

    @tool
    def load_shot(self, name: str):
        """Read a shot from protocols/<name>.json.

        Args:
            name: file name as listed by list_shots.
        """
        data = json.loads(self._file(SHOT_FOLDER, name, must_exist=True).read_text(encoding="utf-8"))
        data.pop("tfus_shot", None)
        return jsonable(self._protocol(data)[2])

    @tool
    def list_shots(self):
        """The shot files in protocols/."""
        return {"shots": sorted(p.name for p in SHOT_FOLDER.glob("*.json"))} if SHOT_FOLDER.is_dir() else {"shots": []}

    @tool
    def export_report(self, shot: dict, note: str = ""):
        """Write reports/ai_<time>.json: the shot, its FDA verdict and the MBN result when one is open. Nothing is fired.

        Args:
            shot: same as evaluate_shot.
            note: free text kept in the report.
        """
        protocol, transducer, shot = self._protocol(shot)
        verdict = self._verdict(protocol, transducer, shot)
        now = datetime.now()
        payload = {
            "app": "tfus_ai", "time": now.isoformat(timespec="seconds"), "phase": "EVALUATION",
            "outcome": "evaluated only: this API cannot fire", "phantom_mode": False,
            "limits": self.evaluator.limits, "protocol": protocol, "transducer": transducer, "result": verdict,
            "mbn": self._mbn_result(transducer), "note": note,
        }
        REPORTS_FOLDER.mkdir(parents=True, exist_ok=True)
        path = REPORTS_FOLDER / f"ai_{now:%Y%m%d_%H%M%S}.json"
        path.write_text(json.dumps(jsonable(payload), indent=2, ensure_ascii=False), encoding="utf-8")
        return {"saved": str(path), "within_limits": verdict["within_limits"]}

    @tool
    def list_reports(self):
        """The session reports in reports/ (written by the console or by export_report)."""
        return {"reports": sorted(p.name for p in REPORTS_FOLDER.glob("*.json"))} if REPORTS_FOLDER.is_dir() else {"reports": []}

    @tool
    def read_report(self, name: str):
        """Read one session report.

        Args:
            name: file name as listed by list_reports.
        """
        return json.loads(self._file(REPORTS_FOLDER, name, must_exist=True).read_text(encoding="utf-8"))

    # =============================================================================================
    # 4. Safety board (read, stop; never fire)
    # =============================================================================================

    @tool
    def board_ports(self):
        """Serial ports that may carry the safety board (ST-LINK first), and the offline simulator."""
        return {"ports": [{"port": port, "description": text} for port, text in board.BoardProtocol.ports()],
                "simulator": board.SIMULATOR}

    @tool
    def board_connect(self, port: str = "Simulator"):
        """Connect to the board on a serial port, or to the offline simulator (default). Close the console first
        when using a real port: only one program can hold it.

        Args:
            port: a port from board_ports, or "Simulator".
        """
        self.board.connect(port)
        return {"connected": True, "port": port, "note": "read and stop only: START, CONFIG, CLEAR and amplifier-on are refused"}

    @tool
    def board_disconnect(self):
        """Close the connection to the board."""
        self.board.disconnect()
        return {"connected": False}

    @tool
    def board_status(self):
        """State of the board (SAFE, READY, FAULT...), active faults, inputs, RMS power, ADC channels, link health."""
        snap = self._snapshot()
        status = snap["status"]
        if status is None:
            return {"connected": self.board.connected, "status": None, "error": self.board.error,
                    "message": "no status frame received yet, try again in a second"}
        state = board.BoardProtocol.state_name(status["state"])
        return jsonable({
            "connected": True, "port": self.board.port, "state": state,
            "state_meaning": board.STATE_TIPS.get(state, ""),
            "faults": board.BoardProtocol.fault_names(status["faults"]), "fault_mask": status["faults"],
            "inputs": [name for bit, (name, _) in enumerate(board.INPUTS) if status["inputs"] >> bit & 1],
            "amplifier_contactor_requested": bool(status["inputs"] & board.I_PA_REQ),
            "profile": {"id": f"0x{status['profile_id']:08x}", "flags": status["profile_flags"],
                        "usable": bool(status["profile_usable"])},
            "configured": status["configured"],
            "rms_w": {"forward_j1": status["rms_w"][0], "reflected_j2": status["rms_w"][1]},
            "mean_w": status["mean_w"], "peak_w": status["peak_w"],
            "channels": {name: {"label": label, "value": board.BoardProtocol.channel_value(i, status["codes"][i])}
                         for i, (name, label, _tip, _scale, _window) in enumerate(board.CHANNELS)},
            "age_s": round(time.monotonic() - status["received"], 2),
            "link": {"frames": snap["frames"], "lost": snap["lost"], "decode_errors": snap["errors"]},
            "error": self.board.error,
        })

    @tool
    def board_rails(self):
        """Supply rails measured by the board's microcontroller (12 V, 6.5 V, 5 V, 3.3 V, VDDA, in millivolts)."""
        return jsonable(self._snapshot()["rails"] or {"message": "no rails frame yet (one per second)"})

    @tool
    def board_conditions(self):
        """The hardware interlock conditions behind CLEAR_N (supplies, watchdog, gain, cut-off, over-voltage, armed)."""
        info = self._snapshot()["conditions"]
        if info is None:
            return {"message": "no conditions frame yet"}
        return jsonable({"conditions": info["ok"], "failed": info["failed"], "changes": info["changes"]})

    @tool
    def board_tr_events(self, limit: int = 10):
        """The last MRI TR trigger edges the board saw (index, interval).

        Args:
            limit: how many events at most.
        """
        return jsonable({"events": self._snapshot()["tr"][-max(int(limit), 1):]})

    @tool
    def board_stop(self):
        """Stop command: the board leaves READY and drops its configuration. Safe at any time."""
        return self._command(board.STOP)

    @tool
    def board_emergency_stop(self):
        """Emergency stop: outputs off and the board latched in FAULT until a person clears it in the console."""
        return self._command(board.ESTOP)

    @tool
    def board_amplifier_off(self):
        """Open the amplifier mains contactor (the only amplifier command this API can send)."""
        return self._command(board.PA_POWER, b"\x00")

    @tool
    def board_config_preview(self, shot: dict, profile_id: int, forward_peak_w: float, reflected_peak_w: float,
                             short_average_w: float, long_average_w: float, short_window_ms: int = 100,
                             host_timeout_ms: int = 250):
        """Build the firmware CONFIG for a shot and return it WITHOUT sending it (this API cannot send CONFIG).

        Args:
            shot: same as evaluate_shot.
            profile_id: calibration profile id the firmware reports (see board_status).
            forward_peak_w: forward peak power ceiling in watts.
            reflected_peak_w: reflected peak power ceiling in watts.
            short_average_w: average power ceiling over the short window.
            long_average_w: average power ceiling over 10 s.
            short_window_ms: short averaging window.
            host_timeout_ms: heartbeat timeout.
        """
        protocol, _transducer, _shot = self._protocol(shot)
        config = board.BoardProtocol.config_from_gui(
            protocol, self.evaluator.limits, profile_id=int(profile_id), forward_peak_w=forward_peak_w,
            reflected_peak_w=reflected_peak_w, short_average_w=short_average_w, long_average_w=long_average_w,
            short_window_ms=int(short_window_ms), host_timeout_ms=int(host_timeout_ms))
        return jsonable({"config": config, "payload_hex": board.BoardProtocol.pack_config(config).hex(), "sent": False,
                         "note": "preview only: a person sends the configuration from the console"})

    @tool
    def board_reference(self):
        """Meaning of the board states, fault bits, input flags and ADC channels."""
        return jsonable({
            "states": [{"name": name, "meaning": board.STATE_TIPS[name]} for name in board.STATES],
            "faults": [{"name": name, "meaning": text} for name, text in board.FAULTS],
            "inputs": [{"name": name, "meaning": text} for name, text in board.INPUTS],
            "channels": [{"id": c[0], "label": c[1], "meaning": c[2], "scale": c[3], "window_v": c[4]}
                         for c in board.CHANNELS],
        })

    # =============================================================================================
    # 5. Bench calibration
    # =============================================================================================

    @tool
    def calibration_status(self):
        """The bench calibration steps and whether each passed, failed or is still to do."""
        store = self._store()
        passed, total = store.counts()
        return jsonable({
            "passed": passed, "total": total, "updated": store.data.get("updated"),
            "steps": [{"id": s["id"], "title": s["title"], "needs_rf": s["needs_rf"], "status": store.status(s["id"]),
                       "goal": s["goal"]} for s in calibration.STEPS],
        })

    @tool
    def calibration_step(self, step_id: str):
        """One calibration step: its procedure, the values or points it needs, and its saved record.

        Args:
            step_id: an id from calibration_status.
        """
        step = self._step(step_id)
        return jsonable({
            "id": step["id"], "title": step["title"], "goal": step["goal"], "guide": step["guide"],
            "needs_rf": step["needs_rf"],
            "fields": [{k: v for k, v in f.items() if k != "live"} for f in step["fields"]],
            "points": step.get("points"), "record": self._store().record(step_id),
        })

    @tool
    def calibration_evaluate(self, step_id: str, values: Optional[dict] = None, points: Optional[list] = None):
        """Compute the pass/fail verdict and the fit of a step from measured values or points (nothing is saved).

        Args:
            step_id: an id from calibration_status.
            values: the scalar fields of the step (see calibration_step), for steps without points.
            points: list of points, each a list in the order given by "points" in calibration_step.
        """
        ok, lines, result = self._evaluate(step_id, values, points)
        return jsonable({"pass": ok, "summary": lines, "result": result})

    @tool
    def calibration_save(self, step_id: str, values: Optional[dict] = None, points: Optional[list] = None,
                         note: str = ""):
        """Evaluate a step and record it in safety/calibrations.json. Record only real bench measurements.

        Args:
            step_id: an id from calibration_status.
            values: as calibration_evaluate.
            points: as calibration_evaluate.
            note: free text; it is stored with the mark "recorded through the AI interface".
        """
        ok, lines, result = self._evaluate(step_id, values, points)
        step = self._step(step_id)
        self._store().save_step(step_id, values or {}, (points or []) if step.get("points") else [], ok, lines, result,
                                None, ("[recorded through the AI interface] " + note).strip())
        return jsonable({"saved": True, "pass": ok, "summary": lines})

    @tool
    def calibration_clear(self, step_id: str):
        """Delete the saved record of a step.

        Args:
            step_id: an id from calibration_status.
        """
        self._step(step_id)
        self._store().clear_step(step_id)
        return {"cleared": step_id}

    @tool
    def calibration_export_profile(self):
        """Write the firmware profile candidate (safety/profile_candidate.json) from the saved RMS and fast fits.
        It is never qualified: the production firmware rejects it, and this API cannot flash it."""
        return {"written": str(self._store().export_profile())}

    # =============================================================================================
    # 6. MBN: data preparation, pre-calculation, planning
    # =============================================================================================

    @tool
    def mbn_inspect_subject(self, folder: str):
        """Which data-preparation files a subject folder already holds, and whether it is ready for the next step.

        Args:
            folder: subject folder (the one with T1.nii, seg.nii, ...).
        """
        from mbn_core import prep, results
        folder = Path(folder)
        files = {stage: (folder / name).is_file() for stage, name in prep.FILES.items()}
        inputs = {name: (folder / prep.INPUTS / f"{name}_resliced.mat").is_file() for name in ("hmask", "poro", "aseg")}
        inputs["localite_offset"] = (folder / prep.INPUTS / "localite_offset.mat").is_file()
        found = sorted(p.name for p in folder.iterdir() if p.is_dir() and not results.missing_files(p)) if folder.is_dir() else []
        return jsonable({
            "folder": folder, "exists": folder.is_dir(), "stage_files": files, "mbn_inputs": inputs,
            "ready_for_precalc": all(inputs[k] for k in ("hmask", "poro", "aseg")),
            "result_folders": found,
            "stages": list(prep.STAGES),
        })

    @tool
    def mbn_prepare(self, folder: str, source: Optional[str] = None, existing_seg: Optional[str] = None,
                    existing_poro: Optional[str] = None, threads: int = 6, redo: bool = False,
                    stages: Optional[list] = None):
        """Start the data preparation in the background (raw MRI to the MBN inputs). Returns a job id: use job_status.
        The segmentation (SAMSEG, about 10 minutes) needs WSL and FreeSurfer unless existing_seg is given.

        Args:
            folder: subject folder that receives T1.nii, seg.nii, poro.nii, hmask.nii and mbn_inputs/.
            source: raw MRI (NIfTI file or DICOM folder); not needed when the stages are already cached.
            existing_seg: use this seg.nii instead of running SAMSEG.
            existing_poro: use this porosity volume instead of computing one.
            threads: SAMSEG threads.
            redo: recompute stages even when their file exists.
            stages: subset of load, conform, segment, porosity, hmask, export (default all).
        """
        from mbn_core import prep
        chosen = tuple(stages) if stages else prep.STAGES
        bad = [s for s in chosen if s not in prep.STAGES]
        if bad:
            raise ValueError(f"unknown stages {bad}; choose from {list(prep.STAGES)}")

        def task(job):
            worker = prep.Prep(folder, log=job.log, progress=job.set_progress, cancel=job.is_cancelled)
            reports = worker.run(source=source, existing_seg=existing_seg, existing_poro=existing_poro,
                                 threads=int(threads), redo=redo, stages=chosen,
                                 stage_callback=lambda stage, state: job.log(f"{stage}: {state}"))
            return jsonable({"folder": folder, "reports": reports})

        return self._job("mbn_prepare", f"data preparation of {folder}", task)

    @tool
    def mbn_precalc(self, folder: str, transducer: str, results_folder: Optional[str] = None,
                    edge_length_mm: float = 8.0, workers: int = 4, auto_cut: bool = True):
        """Start the pre-calculation in the background: scalp mesh, then the acoustic simulation at every scalp
        position (long). Needs the mbn_inputs of the data preparation. Returns a job id: use job_status.
        Finished positions are kept, so running it again resumes.

        Args:
            folder: subject folder holding mbn_inputs/.
            transducer: catalog transducer (name from list_transducers); it needs focal_mm, aperture_mm and f0_mhz.
            results_folder: where to write the results (default: <folder>/simulation_<transducer>).
            edge_length_mm: mesh edge length; 1000 to 4000 scalp positions is recommended.
            workers: parallel processes.
            auto_cut: cut the scalp below the automatic line (face and neck removed).
        """
        td = self._transducer(transducer)
        if not (td["focal_mm"] and td["aperture_mm"] and td["f0_mhz"]):
            raise ValueError(f"{td['name']} needs focal_mm, aperture_mm and f0_mhz in its catalog file")
        slug = "".join(c.lower() if c.isalnum() else "_" for c in td["name"]).strip("_")
        out = Path(results_folder) if results_folder else Path(folder) / f"simulation_{slug}"

        def task(job):
            from mbn_core import matio, precalc, prep
            inputs = Path(folder) / prep.INPUTS
            missing = [n for n in ("hmask", "poro", "aseg") if not (inputs / f"{n}_resliced.mat").is_file()]
            if missing:
                raise FileNotFoundError(f"missing in {inputs}: {missing}; run mbn_prepare first")
            volumes = {n: self._volume(inputs / f"{n}_resliced.mat", n) for n in ("hmask", "poro", "aseg")}
            job.log("scalp mesh...")
            vertices, faces = precalc.generate_head_mesh(volumes["hmask"].astype(float), float(edge_length_mm), log=job.log)
            polyline = precalc.auto_cut_polyline(volumes["aseg"]) if auto_cut else None
            us_faces, center, nor = precalc.scalp_geometry(vertices, faces, polyline)
            job.log(f"{len(us_faces)} scalp positions")
            standoff = DEFAULT_STANDOFF_MM if td["standoff_mm"] is None else td["standoff_mm"]
            data = precalc.PrecalcInputs(
                hmask=volumes["hmask"].astype(float), poro=volumes["poro"].astype(float),
                aseg=volumes["aseg"].astype(np.int32), skin_vertices=vertices, skin_faces=faces, us_faces=us_faces,
                center=center, nor=nor, transd_params=(td["focal_mm"], td["aperture_mm"], standoff, td["f0_mhz"] * 1000.0),
                polyline=polyline, edge_length=float(edge_length_mm))
            precalc.run_precalc(data, out, workers=int(workers), log=job.log, progress=job.set_progress,
                                cancel=job.is_cancelled)
            offset = inputs / "localite_offset.mat"
            if offset.is_file():
                matio.save_mat(out / "localite_offset.mat", {"c_ras": np.ravel(matio.load_mat(offset)["c_ras"]).reshape(1, 3)})
            return {"results_folder": str(out)}

        return self._job("mbn_precalc", f"pre-calculation of {folder} with {td['name']}", task)

    @tool
    def mbn_open_results(self, folder: str):
        """Open a pre-calculation result folder for planning (replaces the one open).

        Args:
            folder: folder with app_data.mat, mSOUND_inputs.mat, SOL_Beams.mat and SOL_ScalpMaps.mat.
        """
        from mbn_core import results
        missing = results.missing_files(folder)
        if missing:
            raise FileNotFoundError(f"missing in {folder}: {missing}")
        self.mbn_close_results()
        self.results = results.Results(folder)
        return {"opened": str(folder), "positions": int(len(self.results.us_faces)),
                "targets": [name.replace("_", " ") for name in self.results.labels],
                "frequency_mhz": self.results.summary()["freq_mhz"]}

    @tool
    def mbn_close_results(self):
        """Close the open result folder."""
        if self.results is not None:
            self.results.close()
            self.results = None
        return {"closed": True}

    @tool
    def mbn_summary(self):
        """Best scalp position and relative intensity for every target of the open results (poses are 1-based)."""
        info = self._results().summary()
        return jsonable({"folder": info["folder"], "frequency_mhz": info["freq_mhz"],
                         "targets": [{"number": k + 1, "name": t["name"].replace("_", " "), "best_pose": t["pose"],
                                      "intensity": t["intensity"]} for k, t in enumerate(info["targets"])],
                         "note": "intensity is relative, not a calibrated pressure"})

    @tool
    def mbn_target_positions(self, nucleus: str, top: int = 10):
        """The scalp positions that reach a target best, with their coordinates.

        Args:
            nucleus: target name (for example "Left Thalamus") or its number from mbn_summary.
            top: how many positions.
        """
        res = self._results()
        k = self._nucleus(nucleus)
        column = np.where(np.isfinite(res.maps_faces[:, k]), res.maps_faces[:, k], -np.inf)
        order = np.argsort(-column)[: max(int(top), 1)]
        return jsonable({"target": res.labels[k].replace("_", " "),
                         "positions": [{"pose": int(i) + 1, "intensity": column[i], **self._where(i)} for i in order]})

    @tool
    def mbn_best_position(self, nucleus: str):
        """The single best scalp position for a target, with the transducer centre and axis.

        Args:
            nucleus: target name or number from mbn_summary.
        """
        res = self._results()
        k = self._nucleus(nucleus)
        i = res.best_position(k)
        return jsonable({"target": res.labels[k].replace("_", " "), "pose": i + 1,
                         "intensity": res.maps_faces[i, k], **self._where(i)})

    @tool
    def mbn_position(self, pose: int, top: int = 5):
        """One scalp position: coordinates, transducer axis, and the targets it reaches best (the power-by-position chart).

        Args:
            pose: 1-based position number.
            top: how many targets to list.
        """
        res = self._results()
        i = self._pose(pose)
        row = np.where(np.isfinite(res.maps_faces[i]), res.maps_faces[i], -np.inf)
        order = np.argsort(-row)[: max(int(top), 1)]
        return jsonable({"pose": i + 1, **self._where(i),
                         "targets": [{"name": res.labels[k].replace("_", " "), "intensity": row[k]} for k in order]})

    @tool
    def mbn_nearest_position(self, x_mm: float, y_mm: float, z_mm: float):
        """The scalp position nearest to a point given in the planning frame (x anterior, y left, z up, millimetres).

        Args:
            x_mm: x in millimetres.
            y_mm: y in millimetres.
            z_mm: z in millimetres.
        """
        return jsonable(self._nearest(np.array([x_mm, y_mm, z_mm], float) / 1000.0))

    @tool
    def mbn_read_localite(self, host: str, port: int, wait_s: float = 5.0):
        """Read the current coil position from Localite and report the nearest scalp position. Read only.

        Args:
            host: Localite IP address.
            port: its JSON transmitting port.
            wait_s: how long to wait for a position.
        """
        from mbn_core import streaming
        res = self._results()
        connection = streaming.LocaliteConnection(host, int(port), res.c_ras)
        try:
            end = time.monotonic() + float(wait_s)
            point = None
            while point is None and time.monotonic() < end:
                point = connection.poll()
                time.sleep(0.05)
        finally:
            connection.close()
        if point is None:
            return {"position": None, "message": "no coil position received in time"}
        return jsonable(self._nearest(point))

    @tool
    def mbn_read_brainsight(self, path: str):
        """Read the latest tool position from a Brainsight streaming file and report the nearest scalp position.

        Args:
            path: the Brainsight streaming text file.
        """
        from mbn_core import streaming
        point = streaming.BrainsightTail(path).poll()
        if point is None:
            return {"position": None, "message": "no tool position on the last line"}
        return jsonable(self._nearest(point))

    # =============================================================================================
    # 7. Background jobs
    # =============================================================================================

    @tool
    def job_status(self, job_id: str, log_lines: int = 20):
        """State, progress, last log lines and result of a background job.

        Args:
            job_id: id returned by mbn_prepare or mbn_precalc.
            log_lines: how many log lines.
        """
        return jsonable(self.jobs.get(job_id).summary(int(log_lines)))

    @tool
    def job_list(self):
        """All background jobs of this session."""
        return {"jobs": [job.summary(0) for job in self.jobs.jobs.values()]}

    @tool
    def job_cancel(self, job_id: str):
        """Ask a running job to stop (a pre-calculation keeps its finished positions).

        Args:
            job_id: id of the job.
        """
        self.jobs.get(job_id).cancel()
        return {"cancel_requested": job_id}

    # =============================================================================================
    # Internals
    # =============================================================================================

    def close(self):
        """Release the board and the open results."""
        self.board.disconnect()
        self.mbn_close_results()

    def _catalog(self):
        """Transducer catalog, loaded once."""
        if self.transducers is None:
            self.transducers = safety.load_transducers()
        return self.transducers

    def _transducer(self, name):
        """The catalog entry called `name` (default: the first)."""
        catalog = self._catalog()
        if not name:
            return catalog[0]
        for item in catalog:
            if item["name"].lower() == str(name).lower():
                return item
        raise ValueError(f"unknown transducer {name!r}; choose from {[item['name'] for item in catalog]}")

    def _protocol(self, shot):
        """Normalised shot, the evaluator's protocol and the transducer."""
        if not isinstance(shot, dict):
            raise ValueError("a shot is an object, see shot_template")
        missing = [key for key in SHOT_REQUIRED if key not in shot]
        if missing:
            raise ValueError(f"the shot lacks {missing}; see shot_template")
        values = {key: float(shot[key]) for key in SHOT_REQUIRED}
        if values["drive_v"] < 0 or values["tr_s"] <= 0 or values["on_tr"] < 1 or values["off_tr"] < 0 or values["blocks"] < 1:
            raise ValueError("drive_v must be >= 0, tr_s > 0, on_tr >= 1, off_tr >= 0 and blocks >= 1")
        transducer = self._transducer(shot.get("transducer"))
        tukey = min(max(float(shot.get("tukey", DEFAULT_SHOT["tukey"])), 0.0), 1.0)
        derated = bool(shot.get("derated", False))
        normal = {"transducer": transducer["name"], **values, "tukey": tukey, "derated": derated}
        normal["on_tr"], normal["off_tr"], normal["blocks"] = (round(normal[k]) for k in ("on_tr", "off_tr", "blocks"))
        schedule = timing.SessionSchedule.durations(values["tr_s"], normal["on_tr"], normal["off_tr"], normal["blocks"])
        protocol = {
            "f0_mhz": transducer["f0_mhz"] or 0.0, "drive_v": values["drive_v"],
            "sensitivity_kpa_v": transducer["kpa_per_v"] or 0.0, "prf_hz": values["prf_hz"], "pulse_ms": values["pulse_ms"],
            "duration_s": schedule["on_s"], "rest_s": schedule["off_s"], "tr_s": values["tr_s"],
            "on_tr": normal["on_tr"], "off_tr": normal["off_tr"], "blocks": normal["blocks"],
            "total_s": schedule["total_s"], "margin_pct": float(self.evaluator.limits.get("circuit_margin_pct", 0)),
            "tukey": tukey, "depth_cm": transducer["focal_mm"] / 10 if derated and transducer["focal_mm"] else 0.0,
        }
        return protocol, transducer, normal

    def _verdict(self, protocol, transducer, shot):
        """Evaluation of a protocol, reshaped for an AI."""
        result = self.evaluator.evaluate(protocol)
        limits = self.evaluator.limits["limits"]
        metrics = {}
        for key in safety.KEYS:
            metrics[limits[key]["label"]] = {
                "value": result[key], "limit": limits[key]["max"], "unit": limits[key]["unit"].replace("cm2", "cm²"),
                "ratio": result["ratio"][key], "max_drive_v": result["vmax"][key],
            }
        return jsonable({
            "within_limits": result["ok"], "limits": self.evaluator.limits.get("name", "FDA"), "shot": shot,
            "transducer": transducer["name"], "metrics": metrics,
            "limiting_metric": limits[result["binding"]]["label"], "max_drive_v": result["v_threshold"],
            "pressure_mpa": result["pressure_mpa"], "derated_pressure_mpa": result["derated_mpa"],
            "duty_cycle": result["duty"], "pulses_per_block": result["pulses"],
            "total_pulses": result["pulses"] * protocol["blocks"], "block_on_s": protocol["duration_s"],
            "block_off_s": protocol["rest_s"], "total_s": protocol["total_s"],
            "failures": result["failures"], "errors": result["errors"], "note": NO_FIRE,
        })

    def _file(self, folder, name, must_exist=False):
        """A .json file directly in `folder`."""
        name = str(name)
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) or ".." in name:
            raise ValueError("a file name starts with a letter or digit and uses letters, digits, _ - . only")
        path = inside(folder, folder) / (name if name.endswith(".json") else name + ".json")
        if must_exist and not path.is_file():
            raise FileNotFoundError(path.name)
        return path

    def _mbn_result(self, transducer):
        """The planning result of the open folder, as the console's report carries it, or None."""
        if self.results is None:
            return None
        info = self.results.summary()
        return {"ready": True, "folder": info["folder"], "freq_mhz": info["freq_mhz"], "targets": info["targets"]}

    # --- board ---------------------------------------------------------------------------------

    def _snapshot(self):
        """Latest board frames; the board must be connected."""
        if not self.board.connected and self.board.status is None:
            raise RuntimeError("not connected: call board_connect (port \"Simulator\" for the offline board)")
        return self.board.snapshot()

    def _command(self, kind, payload=b""):
        """Send an allowed command and wait for its reply."""
        if not self.board.connected:
            raise RuntimeError("not connected: call board_connect")
        before = len(self.board.snapshot()["replies"])
        self.board.send(kind, payload)
        name = board.COMMANDS[kind]
        end = time.monotonic() + 1.5
        while time.monotonic() < end:
            replies = [r for r in self.board.snapshot()["replies"][before:] if r["command"] == kind]
            if replies:
                reply = replies[-1]
                return jsonable({"command": name, "accepted": reply["ok"],
                                 "state": board.BoardProtocol.state_name(reply["state"]),
                                 "faults": board.BoardProtocol.fault_names(reply["faults"])})
            time.sleep(0.05)
        return {"command": name, "accepted": None, "message": "sent, no reply within 1.5 s"}

    # --- calibration ---------------------------------------------------------------------------

    def _store(self):
        """The calibration store, loaded once."""
        if self.calibrations is None:
            self.calibrations = calibration.Store()
            self.calibrations.load()
        return self.calibrations

    @staticmethod
    def _step(step_id):
        """A calibration step by id."""
        if step_id not in calibration.STEP:
            raise ValueError(f"unknown step {step_id!r}; choose from {list(calibration.STEP)}")
        return calibration.STEP[step_id]

    def _evaluate(self, step_id, values, points):
        """Run a step's evaluator."""
        step = self._step(step_id)
        try:
            return step["eval"](values or {}, points or [])
        except (ZeroDivisionError, KeyError, ValueError, TypeError) as error:
            raise ValueError(f"cannot compute {step_id}: {error!r}") from error

    # --- MBN -----------------------------------------------------------------------------------

    def _job(self, kind, description, task):
        """Start a background job and return its first status."""
        job = self.jobs.launch(kind, description, task)
        return {"job_id": job.id, "state": job.state, "next": f"poll job_status with job_id {job.id!r}"}

    @staticmethod
    def _volume(path, name):
        """The 3-D array `name` of a .mat file."""
        from mbn_core import matio
        data = matio.load_mat(path)
        if name in data:
            return np.asarray(data[name])
        arrays = [v for v in data.values() if isinstance(v, np.ndarray) and v.ndim == 3]
        if len(arrays) != 1:
            raise ValueError(f"{path} has no variable {name!r}")
        return np.asarray(arrays[0])

    def _results(self):
        """The open results."""
        if self.results is None:
            raise RuntimeError("no results open: call mbn_open_results")
        return self.results

    def _nucleus(self, nucleus):
        """0-based target index from a name or a 1-based number."""
        res = self._results()
        names = res.labels[: res.maps_faces.shape[1]]
        if isinstance(nucleus, (int, float)) or str(nucleus).strip().isdigit():
            k = int(nucleus) - 1
            if not 0 <= k < len(names):
                raise ValueError(f"target number must be 1..{len(names)}")
            return k
        wanted = _nucleus_key(nucleus)
        for k, name in enumerate(names):
            if _nucleus_key(name) == wanted:
                return k
        raise ValueError(f"unknown target {nucleus!r}; choose from {[n.replace('_', ' ') for n in names]}")

    def _pose(self, pose):
        """0-based position index from a 1-based pose."""
        count = len(self._results().center)
        i = int(pose) - 1
        if not 0 <= i < count:
            raise ValueError(f"pose must be 1..{count}")
        return i

    def _where(self, i):
        """Coordinates of scalp position `i` (0-based): planning frame in mm, outward axis."""
        res = self._results()
        return {"center_mm": res.center[i] * 1000.0, "axis": res.nor[i]}

    def _nearest(self, point):
        """Nearest scalp position to `point` (planning frame, metres)."""
        res = self._results()
        distances = np.linalg.norm(res.center - point, axis=1)
        i = int(np.argmin(distances))
        return {"pose": i + 1, "distance_mm": distances[i] * 1000.0, "point_mm": point * 1000.0, **self._where(i),
                "best_targets": self.mbn_position(i + 1, 3)["targets"]}
