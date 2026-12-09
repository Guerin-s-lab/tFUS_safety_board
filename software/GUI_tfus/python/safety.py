"""FDA acoustic limit evaluation and per-file transducer catalog loader.

Structure of this file:
1. `TransducerCatalog` — loads and validates individual transducer JSON files
   from `safety/transducers/`.
2. `SafetyEvaluator` — validates protocols against `safety/fda_limits.json`,
   delegates all physical calculations (MI, ISPPA, ISPTA, derating, duty cycle)
   to `safety_metrics.SafetyMetrics`, and computes voltage ceilings and verdicts.
3. Module-level compatibility helpers (`load_limits`, `load_transducers`, `evaluate`).
"""

import json
import math
from pathlib import Path

from safety_metrics import SafetyMetrics

ROOT = Path(__file__).resolve().parent.parent
LIMITS_FILE = ROOT / "safety" / "fda_limits.json"
PHANTOM_LIMITS_FILE = ROOT / "safety" / "phantom_limits.json"
TRANSDUCERS_DIR = ROOT / "safety" / "transducers"
KEYS = ("mi", "isppa", "ispta")
TRANSDUCER_VALUES = ("f0_mhz", "kpa_per_v", "focal_mm", "aperture_mm")


# =============================================================================
# 1. Transducer catalog loader
# =============================================================================

class TransducerCatalog:
    """Loads and validates operator-selectable transducers from JSON files in a folder."""

    def __init__(self, path=TRANSDUCERS_DIR):
        """Bind the catalog to a directory of transducer JSON files (or one JSON file)."""
        self.path = Path(path)

    def files(self):
        """Return sorted transducer JSON paths inside `self.path` (or `[self.path]` for a single file)."""
        if self.path.is_dir():
            return sorted(p for p in self.path.glob("*.json") if p.is_file() and not p.name.startswith("."))
        return [self.path] if self.path.is_file() else []

    def load(self):
        """Load and validate every transducer, rejecting empty folders and duplicate names."""
        found = []
        seen_names = set()

        for label, entry in self._iter_raw_entries():
            item = self._parse_entry(entry, label)
            if item["name"] in seen_names:
                raise ValueError(f"duplicate transducer name: {item['name']}")
            seen_names.add(item["name"])
            found.append(item)

        if not found:
            raise ValueError("no transducer found")
        return found

    # -------------------------------------------------------------------------
    # Auxiliary parsing helpers
    # -------------------------------------------------------------------------

    def _iter_raw_entries(self):
        """Yield `(label, raw_dict)` pairs from either a folder of JSON files or one file."""
        if self.path.is_dir():
            paths = self.files()
            if not paths:
                raise ValueError(f"no transducer JSON file in {self.path}")
            for file in paths:
                with open(file, encoding="utf-8") as handle:
                    yield file.name, json.load(handle)
            return

        with open(self.path, encoding="utf-8") as handle:
            data = json.load(handle)
        entries = data["transducers"] if isinstance(data, dict) and "transducers" in data else [data]
        for index, entry in enumerate(entries, start=1):
            yield f"transducer {index}", entry

    @staticmethod
    def _parse_entry(entry, label):
        """Validate and normalize one raw JSON transducer dict into standard keys."""
        if not isinstance(entry, dict):
            raise ValueError(f"{label}: expected a JSON object")
        name = str(entry.get("name") or "").strip()
        if not name:
            raise ValueError(f"{label} has no name")

        item = {"name": name}
        for key in TRANSDUCER_VALUES:
            value = entry.get(key)
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))):
                raise ValueError(f"{name}: {key} must be a number or null")
            item[key] = float(value) if value is not None and math.isfinite(value) and value > 0 else None

        standoff = entry.get("standoff_mm")
        if standoff is not None and (isinstance(standoff, bool) or not isinstance(standoff, (int, float)) or standoff < 0):
            raise ValueError(f"{name}: standoff_mm must be a number >= 0 or null")
        item["standoff_mm"] = None if standoff is None else float(standoff)  # gel pad thickness, used by MBN

        measured = entry.get("kpa_per_v_measured", False)
        if not isinstance(measured, bool):
            raise ValueError(f"{name}: kpa_per_v_measured must be true or false")
        item["measured"] = measured

        # Support source notes written either as a single string or a list of short lines.
        source = entry.get("source")
        item["source"] = "\n".join(str(line) for line in source) if isinstance(source, list) else str(source or "")

        if item["f0_mhz"] is None:
            raise ValueError(f"{name}: f0_mhz must be a positive number")
        return item


# =============================================================================
# 2. FDA safety evaluator
# =============================================================================

class SafetyEvaluator:
    """Evaluates a tFUS protocol against FDA Track 3 ceilings using `SafetyMetrics`."""

    def __init__(self, limits):
        """Store the FDA limits dictionary (medium properties, ceilings, and derating)."""
        self.limits = limits

    @classmethod
    def from_file(cls, path=LIMITS_FILE):
        """Create an evaluator by loading `safety/fda_limits.json`."""
        with open(path, encoding="utf-8") as handle:
            return cls(json.load(handle))

    # -------------------------------------------------------------------------
    # Public evaluation entry point
    # -------------------------------------------------------------------------

    def evaluate(self, protocol):
        """Return MI/ISPPA/ISPTA values, max allowable voltages, binding limit, and verdict."""
        rho = self.limits["medium"]["rho_kg_m3"]
        c = self.limits["medium"]["c_m_s"]
        alpha = self.limits.get("derating_db_cm_mhz", 0.3)

        f = protocol["f0_mhz"]
        k = protocol["sensitivity_kpa_v"]
        drive = protocol["drive_v"]
        prf = protocol["prf_hz"]
        pulse = protocol["pulse_ms"]
        duration = protocol["duration_s"]
        depth = protocol.get("depth_cm", 0.0)
        margin = protocol["margin_pct"]

        errors, duty = self.validate(protocol)

        # Compute free-field pressure and derating via SafetyMetrics (single source of truth).
        pressure = k * drive / 1000 if (SafetyMetrics.is_finite(k) and k >= 0 and SafetyMetrics.is_finite(drive) and drive >= 0) else math.nan
        factor = self._safe_derating_factor(f, depth, alpha)
        derated = pressure * factor if (SafetyMetrics.is_finite(pressure) and SafetyMetrics.is_finite(factor)) else math.nan

        if not errors:
            values = {
                "mi": SafetyMetrics.calc_mi(pressure, f, depth_cm=depth, alpha_db_cm_mhz=alpha),
                "isppa": SafetyMetrics.calc_isppa(pressure, rho, c, f0_mhz=f, depth_cm=depth, alpha_db_cm_mhz=alpha),
                "ispta": SafetyMetrics.calc_ispta(pressure, rho, c, prf, pulse, f0_mhz=f, depth_cm=depth, alpha_db_cm_mhz=alpha),
            }
            pmax, vmax, ratio, binding, v_limit, v_threshold = self._compute_ceilings(
                values, f, k, prf, pulse, depth, alpha, margin, rho, c
            )
            failures = self._check_failures(values, drive, v_threshold)
        else:
            values = {key: math.nan for key in KEYS}
            pmax = {key: math.nan for key in KEYS}
            vmax = {key: math.nan for key in KEYS}
            ratio = {key: math.nan for key in KEYS}
            binding = KEYS[0]
            v_limit = math.nan
            v_threshold = math.nan
            failures = []

        pulses = round(prf * duration) if (SafetyMetrics.is_finite(prf) and prf >= 0 and SafetyMetrics.is_finite(duration) and duration >= 0) else 0
        return {
            "duty": duty,
            "pressure_mpa": pressure,
            "derated_mpa": derated,
            "derating": factor,
            **values,
            "pulses": pulses,
            "ratio": ratio,
            "pmax_mpa": pmax,
            "vmax": vmax,
            "binding": binding,
            "v_limit": v_limit,
            "v_threshold": v_threshold,
            "errors": errors,
            "failures": failures,
            "ok": not errors and not failures,
        }

    # -------------------------------------------------------------------------
    # Auxiliary validation, ceiling inversion, and failure checks
    # -------------------------------------------------------------------------

    def validate(self, protocol):
        """Check both the FDA limits config and the protocol fields; return `(errors, duty)`."""
        errors = self._check_limits_config()
        proto_errors, duty = self._check_protocol(protocol)
        return errors + proto_errors, duty

    @staticmethod
    def _safe_derating_factor(f0_mhz, depth_cm, alpha_db_cm_mhz):
        """Return `SafetyMetrics.derating_factor` when inputs are valid, or NaN otherwise."""
        try:
            return SafetyMetrics.derating_factor(f0_mhz if SafetyMetrics.is_finite(f0_mhz) and f0_mhz > 0 else None, depth_cm, alpha_db_cm_mhz)
        except ValueError:
            return math.nan

    def _check_limits_config(self):
        """Verify that medium properties, derating attenuation, and FDA ceilings are valid."""
        errors = []
        rho = self.limits["medium"]["rho_kg_m3"]
        c = self.limits["medium"]["c_m_s"]
        alpha = self.limits.get("derating_db_cm_mhz", 0.3)
        lim = self.limits["limits"]

        if not (SafetyMetrics.is_finite(rho) and rho > 0 and SafetyMetrics.is_finite(c) and c > 0):
            errors.append("Medium density and speed of sound must be positive.")
        if not (SafetyMetrics.is_finite(alpha) and alpha >= 0):
            errors.append("Derating attenuation cannot be negative.")
        for key in KEYS:
            if lim[key]["max"] is None:
                # "No ceiling" is allowed only when a hardware ceiling bounds the drive instead.
                if self.hardware_voltage() == math.inf:
                    errors.append(f"Limit for {key} must be positive.")
            elif not (SafetyMetrics.is_finite(lim[key]["max"]) and lim[key]["max"] > 0):
                errors.append(f"Limit for {key} must be positive.")
        return errors

    def hardware_voltage(self):
        """Peak drive voltage allowed by the hardware ceiling (`hardware` block), or inf when there is none."""
        hw = self.limits.get("hardware")
        if not hw:
            return math.inf
        return math.sqrt(2 * hw["max_peak_power_w"] * hw["load_ohm"])

    @staticmethod
    def _check_protocol(protocol):
        """Verify that every protocol parameter is finite and inside its physical domain."""
        errors = []
        f = protocol["f0_mhz"]
        k = protocol["sensitivity_kpa_v"]
        drive = protocol["drive_v"]
        prf = protocol["prf_hz"]
        pulse = protocol["pulse_ms"]
        duration = protocol["duration_s"]
        depth = protocol.get("depth_cm", 0.0)
        margin = protocol["margin_pct"]

        if not (SafetyMetrics.is_finite(f) and f > 0):
            errors.append("f0 must be positive.")
        if not (SafetyMetrics.is_finite(k) and k > 0):
            errors.append("Enter the pressure per volt measured with the hydrophone.")
        if not (SafetyMetrics.is_finite(drive) and drive >= 0):
            errors.append("Transducer voltage cannot be negative.")

        duty = prf * pulse / 1000 if (SafetyMetrics.is_finite(prf) and SafetyMetrics.is_finite(pulse)) else math.nan
        if not (SafetyMetrics.is_finite(prf) and prf > 0 and SafetyMetrics.is_finite(pulse) and pulse > 0):
            errors.append("PRF and pulse duration must be positive.")
        else:
            try:
                duty = SafetyMetrics.duty_cycle(prf, pulse)
            except ValueError:
                errors.append("The pulse is longer than the PRF period.")

        if not (SafetyMetrics.is_finite(duration) and duration > 0):
            errors.append("The sonication duration must be positive.")
        if not (SafetyMetrics.is_finite(depth) and depth >= 0):
            errors.append("The derating depth cannot be negative.")
        if not (SafetyMetrics.is_finite(margin) and 0 <= margin < 100):
            errors.append("The margin must be between 0 and 100 %.")
        return errors, duty

    def _compute_ceilings(self, values, f, k, prf, pulse, depth, alpha, margin, rho, c):
        """Invert each FDA limit using SafetyMetrics at 1.0 MPa reference pressure."""
        lim = self.limits["limits"]
        # MI scales linearly with pressure; ISPPA and ISPTA scale with pressure squared.
        unit_mi = SafetyMetrics.calc_mi(1.0, f, depth_cm=depth, alpha_db_cm_mhz=alpha)
        unit_isppa = SafetyMetrics.calc_isppa(1.0, rho, c, f0_mhz=f, depth_cm=depth, alpha_db_cm_mhz=alpha)
        unit_ispta = SafetyMetrics.calc_ispta(1.0, rho, c, prf, pulse, f0_mhz=f, depth_cm=depth, alpha_db_cm_mhz=alpha)

        none = {key: lim[key]["max"] is None for key in KEYS}
        pmax = {
            "mi": math.inf if none["mi"] else lim["mi"]["max"] / unit_mi,
            "isppa": math.inf if none["isppa"] else math.sqrt(lim["isppa"]["max"] / unit_isppa),
            "ispta": math.inf if none["ispta"] else math.sqrt(lim["ispta"]["max"] / unit_ispta),
        }
        v_hw = self.hardware_voltage()
        vmax = {key: min(pmax[key] * 1000 / k, v_hw) for key in KEYS}
        ratio = {key: 0.0 if none[key] else values[key] / lim[key]["max"] for key in KEYS}
        binding = min(KEYS, key=lambda key: vmax[key])
        v_limit = vmax[binding]
        v_threshold = v_limit * (1 - margin / 100)
        if math.isfinite(v_threshold):
            # Round down to the hundredth of a volt so the threshold never exceeds the exact ceiling.
            v_threshold = math.floor(round(v_threshold * 100, 6)) / 100
        return pmax, vmax, ratio, binding, v_limit, v_threshold

    def _check_failures(self, values, drive, v_threshold):
        """Return human-readable failure messages for any exceeded FDA metric or drive voltage."""
        lim = self.limits["limits"]
        failures = []
        for key in KEYS:
            if lim[key]["max"] is not None and values[key] > lim[key]["max"]:
                failures.append(
                    f"{lim[key]['label']} {values[key]:.4g} exceeds {lim[key]['max']:.4g} {lim[key]['unit']}."
                )
        if drive > v_threshold:
            hw = self.limits.get("hardware")
            if hw and v_threshold == self.hardware_voltage():
                failures.append(
                    f"Drive {drive:.2f} V is above {v_threshold:.2f} V, the hardware ceiling "
                    f"({hw['max_peak_power_w']:g} W peak into {hw['load_ohm']:g} ohm).")
            else:
                failures.append(f"Drive {drive:.2f} V is above {v_threshold:.2f} V, where a {self.limits.get('name', 'FDA')} limit is exceeded.")
        return failures


# =============================================================================
# 3. Module-level compatibility helpers
# =============================================================================

def limit_text(lim):
    """Printed ceiling of one metric: "/ 190 W/cm²", or "no limit" when the metric has no ceiling."""
    if lim["max"] is None:
        return "no limit"
    unit = f" {lim['unit'].replace('cm2', 'cm²')}" if lim["unit"] else ""
    return f"/ {lim['max']:g}{unit}"


def load_limits(path=LIMITS_FILE):
    """Read the raw FDA limits JSON dictionary from disk."""
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def load_transducers(path=TRANSDUCERS_DIR):
    """Load and validate all transducers from `safety/transducers/` (or a specific path)."""
    return TransducerCatalog(path).load()


def evaluate(protocol, limits):
    """Evaluate one protocol against a loaded limits dictionary."""
    return SafetyEvaluator(limits).evaluate(protocol)
