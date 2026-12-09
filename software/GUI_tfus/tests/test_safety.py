"""Independent check of the FDA limit computation: py -B tests/test_safety.py"""

import json
import math
import random
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
import safety
import safety_metrics

LIMITS = safety.load_limits()
RHO = LIMITS["medium"]["rho_kg_m3"]
C = LIMITS["medium"]["c_m_s"]


def protocol(**changes):
    base = {"f0_mhz": 0.5, "sensitivity_kpa_v": 150, "drive_v": 2.5, "prf_hz": 10, "pulse_ms": 10,
            "duration_s": 40, "margin_pct": 12}
    return {**base, **changes}


def reference(p):
    """Same metrics recomputed in SI units, without sharing any code with safety.py."""
    pa = p["sensitivity_kpa_v"] * 1e3 * p["drive_v"]
    intensity = pa ** 2 / (2 * RHO * C)
    duty = p["prf_hz"] * p["pulse_ms"] * 1e-3
    return {"mi": pa / 1e6 / math.sqrt(p["f0_mhz"]), "isppa": intensity / 1e4, "ispta": intensity * duty / 10}


def close(a, b, rel=1e-12):
    return math.isclose(a, b, rel_tol=rel, abs_tol=1e-15)


def random_protocol(rng):
    prf = 10 ** rng.uniform(-1, 4)
    return protocol(f0_mhz=rng.uniform(0.1, 5), sensitivity_kpa_v=10 ** rng.uniform(0, 3),
                    drive_v=10 ** rng.uniform(-2, 2.5), prf_hz=prf, pulse_ms=rng.uniform(0.001, 1) * 1000 / prf,
                    duration_s=rng.uniform(1, 600), margin_pct=rng.uniform(0, 50))


def test_file():
    lim = LIMITS["limits"]
    assert (lim["mi"]["max"], lim["isppa"]["max"], lim["ispta"]["max"]) == (1.9, 190, 720)
    assert (lim["isppa"]["unit"], lim["ispta"]["unit"]) == ("W/cm2", "mW/cm2")


def test_hand_values():
    r = safety.evaluate(protocol(sensitivity_kpa_v=1000, drive_v=1, prf_hz=100, pulse_ms=1), LIMITS)
    assert close(r["pressure_mpa"], 1.0)
    assert abs(r["isppa"] - 33.8058) < 1e-3
    assert abs(r["ispta"] - 3380.58) < 1e-1
    assert abs(r["mi"] - 1.41421) < 1e-4
    r = safety.evaluate(protocol(), LIMITS)
    assert abs(r["pmax_mpa"]["ispta"] - 0.461500) < 1e-5
    assert abs(r["pmax_mpa"]["isppa"] - 2.370730) < 1e-5
    assert abs(r["pmax_mpa"]["mi"] - 1.343503) < 1e-5
    assert r["binding"] == "ispta" and abs(r["v_limit"] - 3.07666) < 1e-4
    assert r["v_threshold"] == 2.70


def test_random():
    rng = random.Random(1)
    for _ in range(20000):
        p = random_protocol(rng)
        r = safety.evaluate(p, LIMITS)
        ref = reference(p)
        assert not r["errors"], (p, r["errors"])
        for key in safety.KEYS:
            assert close(r[key], ref[key], 1e-10), (key, p)
            assert close(r["ratio"][key], ref[key] / LIMITS["limits"][key]["max"], 1e-10)
            at = reference(dict(p, drive_v=r["vmax"][key]))[key]
            assert close(at, LIMITS["limits"][key]["max"], 1e-10), (key, p)
        assert r["v_limit"] == min(r["vmax"].values())
        exact = r["v_limit"] * (1 - p["margin_pct"] / 100)
        assert exact - 0.01 - 1e-9 < r["v_threshold"] <= exact + 1e-9
        top = safety.evaluate(dict(p, drive_v=r["v_threshold"]), LIMITS)
        assert top["ok"] and all(top["ratio"][key] <= 1 for key in safety.KEYS), p
        over = safety.evaluate(dict(p, drive_v=r["v_limit"] * 1.0001), LIMITS)
        assert not over["ok"] and over["ratio"][over["binding"]] > 1, p
        assert not safety.evaluate(dict(p, drive_v=r["v_threshold"] + 0.01), LIMITS)["ok"], p
        assert r["ok"] == (p["drive_v"] <= r["v_threshold"])


def test_derating():
    p = protocol(f0_mhz=0.65, sensitivity_kpa_v=100, drive_v=3)
    water = safety.evaluate(p, LIMITS)
    r = safety.evaluate(dict(p, depth_cm=3), LIMITS)
    factor = 10 ** (-0.3 * 0.65 * 3 / 20)
    assert close(r["derating"], factor) and close(r["pressure_mpa"], water["pressure_mpa"])
    assert close(r["derated_mpa"], 0.3 * factor)
    for key in safety.KEYS:
        assert close(r[key], water[key] * (factor if key == "mi" else factor ** 2), 1e-10), key
        assert close(r["vmax"][key], water["vmax"][key] / factor, 1e-10), key
    top = safety.evaluate(dict(p, depth_cm=3, drive_v=r["v_limit"]), LIMITS)
    assert close(top["ratio"][top["binding"]], 1, 1e-10)
    assert safety.evaluate(dict(p, depth_cm=-1), LIMITS)["errors"]


def test_safety_metrics_direct():
    # Exact hand-checked values in water (rho = 998 kg/m3, c = 1482 m/s, Z = 1,479,036 Pa*s/m)
    sm = safety_metrics.SafetyMetrics
    assert close(sm.calc_mi(1.0, 0.5), math.sqrt(2))
    assert close(sm.calc_mi(0.0, 0.5), 0.0)
    expected_isppa = (1e6 ** 2) / (2 * 998 * 1482) / 1e4  # 33.80580325... W/cm^2
    assert close(sm.calc_isppa(1.0, 998, 1482), expected_isppa)
    assert close(sm.calc_isppa(0.0, 998, 1482), 0.0)
    # 100 Hz * 1 ms -> duty = 0.1 -> ISPTA = ISPPA * 0.1 * 1000 mW/cm^2
    assert close(sm.calc_ispta(1.0, 998, 1482, 100, 1), expected_isppa * 100.0)
    assert close(sm.calc_ispta(1.0, 998, 1482, 0, 1), 0.0)
    assert close(sm.calc_ispta(1.0, 998, 1482, 100, 0), 0.0)
    # Module-level shortcuts point to the exact same methods
    assert close(safety_metrics.calc_mi(1.0, 0.5), sm.calc_mi(1.0, 0.5))
    assert close(safety_metrics.calc_isppa(1.0, 998, 1482), sm.calc_isppa(1.0, 998, 1482))
    assert close(safety_metrics.calc_ispta(1.0, 998, 1482, 100, 1), sm.calc_ispta(1.0, 998, 1482, 100, 1))
    # 3 dB derating check: alpha = 0.3 dB/(cm*MHz), f0 = 1 MHz, z = 10 cm -> -3 dB
    f_3db = 10 ** (-3 / 20)
    assert close(sm.calc_mi(1.0, 1.0, depth_cm=10.0), f_3db)
    assert close(sm.calc_isppa(1.0, 998, 1482, f0_mhz=1.0, depth_cm=10.0), expected_isppa * (10 ** (-3 / 10)))
    assert close(sm.calc_ispta(1.0, 998, 1482, 100, 1, f0_mhz=1.0, depth_cm=10.0),
                 expected_isppa * (10 ** (-3 / 10)) * 100.0)
    # Reject invalid, negative, non-finite, boolean, or inconsistent inputs
    bad_calls = [
        lambda: sm.calc_mi(-0.1, 0.5),
        lambda: sm.calc_mi(1.0, 0.0),
        lambda: sm.calc_mi(1.0, -0.5),
        lambda: sm.calc_mi(1.0, 0.5, depth_cm=-1.0),
        lambda: sm.calc_mi(1.0, 0.5, alpha_db_cm_mhz=-0.3),
        lambda: sm.calc_mi(math.nan, 0.5),
        lambda: sm.calc_mi(math.inf, 0.5),
        lambda: sm.calc_mi(True, 0.5),
        lambda: sm.calc_isppa(-1.0, 998, 1482),
        lambda: sm.calc_isppa(1.0, 0, 1482),
        lambda: sm.calc_isppa(1.0, 998, 0),
        lambda: sm.calc_isppa(1.0, 998, 1482, depth_cm=3.0),  # missing f0_mhz when derating
        lambda: sm.calc_isppa(1.0, 998, 1482, f0_mhz=0.0, depth_cm=3.0),
        lambda: sm.calc_ispta(1.0, 998, 1482, -10, 1),
        lambda: sm.calc_ispta(1.0, 998, 1482, 10, -1),
        lambda: sm.calc_ispta(1.0, 998, 1482, 10, 101),  # duty > 1
        lambda: sm.calc_ispta(1.0, 998, 1482, math.nan, 1),
    ]
    for call in bad_calls:
        try:
            call()
        except ValueError:
            continue
        raise AssertionError("expected ValueError")


def test_errors():
    bad = [dict(f0_mhz=0), dict(sensitivity_kpa_v=0), dict(drive_v=-1), dict(prf_hz=0), dict(pulse_ms=0),
           dict(pulse_ms=200), dict(duration_s=0), dict(margin_pct=100), dict(margin_pct=-1),
           dict(drive_v=math.nan), dict(f0_mhz=math.nan), dict(prf_hz=math.inf), dict(depth_cm=math.nan)]
    for change in bad:
        r = safety.evaluate(protocol(**change), LIMITS)
        assert r["errors"] and not r["ok"], change
    assert safety.evaluate(protocol(pulse_ms=100), LIMITS)["ok"] is False
    assert not safety.evaluate(protocol(pulse_ms=100, drive_v=0.5), LIMITS)["errors"]


def test_transducers():
    found = safety.load_transducers()
    assert len(found) >= 2 and all(item["f0_mhz"] > 0 for item in found)
    assert len({item["name"] for item in found}) == len(found)
    assert all(item["source"] for item in found)

    # Directory loading (one JSON file per transducer)
    folder = Path(tempfile.mkdtemp())
    empty = folder / "empty"
    empty.mkdir()
    try:
        safety.load_transducers(empty)
        raise AssertionError("empty directory must fail")
    except ValueError:
        pass

    good_dir = folder / "good_dir"
    good_dir.mkdir()
    (good_dir / "a.json").write_text(json.dumps({
        "name": "A", "f0_mhz": 0.5, "kpa_per_v": 60, "focal_mm": None, "aperture_mm": 0, "source": ["line 1", "line 2"],
    }))
    item = safety.load_transducers(good_dir)[0]
    assert item == {
        "name": "A", "f0_mhz": 0.5, "kpa_per_v": 60.0, "focal_mm": None, "aperture_mm": None,
        "measured": False, "source": "line 1\nline 2", "standoff_mm": None,
    }

    # Duplicate transducer names across two files must fail
    (good_dir / "a_dup.json").write_text(json.dumps({"name": "A", "f0_mhz": 0.6}))
    try:
        safety.load_transducers(good_dir)
        raise AssertionError("duplicate names must fail")
    except ValueError:
        pass

    # Invalid transducer entries must fail
    for bad in ({"transducers": []}, {"name": "", "f0_mhz": 1},
                {"name": "D", "f0_mhz": 1, "kpa_per_v_measured": "yes"},
                {"name": "B", "f0_mhz": None}, {"name": "C", "f0_mhz": "1"}):
        (folder / "bad.json").write_text(json.dumps(bad))
        try:
            safety.load_transducers(folder / "bad.json")
        except ValueError:
            continue
        raise AssertionError(bad)


def test_phantom_limits():
    phantom = safety.load_limits(safety.PHANTOM_LIMITS_FILE)
    assert phantom["name"] == "Phantom" and LIMITS["name"] == "FDA"
    assert all(phantom["limits"][key]["max"] is None for key in safety.KEYS)
    assert phantom["hardware"] == {"max_peak_power_w": 100, "load_ohm": 50}
    evaluator = safety.SafetyEvaluator(phantom)
    assert abs(evaluator.hardware_voltage() - 100.0) < 1e-9
    # Far above any FDA ceiling, still accepted up to the hardware ceiling only.
    high = protocol(drive_v=100.0, prf_hz=1.25, pulse_ms=700, margin_pct=0)
    assert safety.evaluate(high, LIMITS)["failures"]
    out = evaluator.evaluate(high)
    assert not out["failures"] and not out["errors"] and out["v_threshold"] == 100.0
    assert all(out["vmax"][key] == 100.0 for key in safety.KEYS)
    over = evaluator.evaluate(protocol(drive_v=100.5, margin_pct=0))
    assert len(over["failures"]) == 1 and "hardware ceiling" in over["failures"][0]
    assert safety.limit_text(phantom["limits"]["mi"]) == "no limit"


if __name__ == "__main__":
    tests = [test_file, test_hand_values, test_safety_metrics_direct, test_random, test_derating, test_errors, test_transducers,
             test_phantom_limits]
    for test in tests:
        test()
        print("ok", test.__name__)
