import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from telemetry import simulate_truck, inject, SENSORS
from detector import FaultDetector

DET = FaultDetector().fit([simulate_truck(seed=9000 + i) for i in range(10)], SENSORS)


def _run(sensor, fault, seed=1):
    d = simulate_truck(seed=seed)
    d, lab = inject(d, sensor, fault, 1500, 600, np.random.default_rng(seed))
    return DET.detect(d, sensor), lab


def test_dropout_detected_immediately():
    pred, lab = _run("oil_pressure", "dropout")
    assert pred[np.where(lab)[0][0]]


def test_stuck_sensor_detected():
    pred, lab = _run("boost_pressure", "stuck")
    assert (pred & lab).sum() > 0.5 * lab.sum()


def test_drift_detected_within_two_minutes():
    pred, lab = _run("coolant_temp", "drift")
    first = np.where(pred & lab)[0][0] - np.where(lab)[0][0]
    assert first <= 120


def test_spikes_detected():
    pred, lab = _run("oil_pressure", "spike")
    assert (pred & lab).sum() >= 0.9 * lab.sum()


def test_no_false_alarms_on_healthy_truck():
    h = simulate_truck(seed=4242)
    for s in SENSORS:
        assert DET.detect(h, s).sum() == 0
