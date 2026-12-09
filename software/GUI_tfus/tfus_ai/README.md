# tfus_ai: the console for an AI, without the screen

Every feature of the tFUS console as a tool an AI can call, **except firing**. An AI can plan, check and read; it
cannot make the transducer emit.

## Use it

From the `software/GUI_tfus` folder.

**As an MCP server** (Claude Code, Claude Desktop, any MCP client):

```
claude mcp add tfus-ai -- python -m tfus_ai serve
```

or in a client's JSON configuration:

```json
{"mcpServers": {"tfus-ai": {"command": "python", "args": ["-m", "tfus_ai", "serve"],
                            "cwd": "C:/path/to/circuit_safety/software/GUI_tfus"}}}
```

**From a script or a shell:**

```python
from tfus_ai import TfusApi
api = TfusApi()
api.evaluate_shot({"transducer": "BrainSonix 30 mm", "prf_hz": 10, "pulse_ms": 10, "drive_v": 2,
                   "tr_s": 2, "on_tr": 15, "off_tr": 15, "blocks": 5})
```

```
python -m tfus_ai list
python -m tfus_ai call evaluate_shot '{"shot": {...}}'
```

Every tool returns plain JSON (numbers, text, lists). A failure returns `{"error": {"type", "message"}}`. The tool
`overview` is the place to start; each tool describes its own arguments.

## What it can do

| Group | Tools |
|---|---|
| Safety | `safety_limits`, `list_transducers`, `evaluate_shot`, `max_drive_voltage`, `pulse_envelope` |
| Timing | `pulse_timing`, `session_schedule` |
| Shots and reports | `shot_template`, `save_shot`, `load_shot`, `list_shots`, `export_report`, `list_reports`, `read_report` |
| Safety board | `board_ports`, `board_connect`, `board_status`, `board_rails`, `board_conditions`, `board_tr_events`, `board_stop`, `board_emergency_stop`, `board_amplifier_off`, `board_config_preview`, `board_reference` |
| Calibration | `calibration_status`, `calibration_step`, `calibration_evaluate`, `calibration_save`, `calibration_clear`, `calibration_export_profile` |
| MBN | `mbn_inspect_subject`, `mbn_prepare`, `mbn_precalc`, `mbn_open_results`, `mbn_summary`, `mbn_target_positions`, `mbn_best_position`, `mbn_position`, `mbn_nearest_position`, `mbn_read_localite`, `mbn_read_brainsight` |
| Jobs | `job_status`, `job_list`, `job_cancel` |

A shot is the same JSON the console's Import and Export buttons use: `transducer`, `prf_hz`, `pulse_ms`, `drive_v`,
`tukey`, `derated`, `tr_s`, `on_tr`, `off_tr`, `blocks`. `shot_template` gives one.

The data preparation (`mbn_prepare`) and the pre-calculation (`mbn_precalc`) take minutes to hours: they start a
background job and return its id. Poll `job_status`; `job_cancel` stops it (a pre-calculation keeps its finished
positions and resumes later). One job runs at a time. MBN poses are 1-based, as the planning view shows them; points
are millimetres in the planning frame (x anterior, y left, z up).

## What it cannot do, and why it cannot

**It cannot fire.** This is enforced at the last step before the safety board, not by leaving a button out:

* The board link goes through `guard.GuardedSerial`. Every frame is parsed and checked against a short allowlist
  (default deny): STATUS, SESSION, HEARTBEAT, STOP, ESTOP, and PA_POWER with payload 0 (amplifier off).
  Everything else raises `FiringForbidden` before a byte is written: **START**, **CONFIG** (it prepares a shot),
  **PA_POWER on**, **CLEAR** (clearing a latched fault is a person's decision), unknown commands, malformed frames,
  and two frames in one write.
* The package does not import the console's window code, and has no tool or function named start, arm, fire.
  `tests/test_ai_api.py` checks both by reading the source, and runs the board simulator to check that START,
  CONFIG and CLEAR never reach it.

Also not available, on purpose:

* **Phantom mode.** The limits are always the FDA ones (`safety/fda_limits.json`). A person unlocks phantom mode in
  the console.
* **Firmware flashing.**
* `board_config_preview` builds the firmware configuration for a shot and shows it; it does not send it.

To send a configuration or start a shot, a person uses the console, with its confirmation dialog and the physical
arm key.

## Things to know

* **One program per serial port.** To talk to a real board, close the console first. `board_connect` with
  `"Simulator"` (the default) needs no hardware.
* **Calibration records.** `calibration_save` writes `safety/calibrations.json` and marks the note "recorded
  through the AI interface". Save only real bench measurements: the records feed the firmware profile candidate.
* **Files it writes:** `protocols/` (shots), `reports/` (reports, named `ai_<time>.json`), the calibration files, and
  the subject and result folders you give to the MBN tools. Shot and report names cannot leave their folder.
* The tools run in the process of the caller; the console and this API are separate programs and do not share state.

## Tests

```
py -B -m pytest tests/test_ai_api.py
```
