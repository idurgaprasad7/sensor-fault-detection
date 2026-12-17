"""Synthetic heavy-duty engine telemetry with labeled sensor faults.

Signals (1 Hz): engine speed (rpm), coolant temperature (C), oil pressure (kPa), boost pressure (kPa).
Physically linked: oil pressure and boost rise with rpm and load; coolant warms toward a thermostat set point.
Faults injected on one sensor at a time with ground-truth labels:
  stuck   - sensor freezes at its last value
  drift   - slow linear bias added over time
  spike   - short bursts of out-of-range values
  dropout - sensor reads 0 (open circuit)
"""
import numpy as np

SENSORS = ["coolant_temp", "oil_pressure", "boost_pressure"]
FAULTS = ["stuck", "drift", "spike", "dropout"]


def simulate_truck(n=3600, seed=0):
    rng = np.random.default_rng(seed)
    # duty cycle: idle / cruise / climb segments
    load = np.clip(np.convolve(rng.choice([0.1, 0.5, 0.9], size=n, p=[0.3, 0.5, 0.2]),
                               np.ones(60) / 60, mode="same"), 0, 1)
    rpm = 650 + 1150 * load + rng.normal(0, 15, n)
    coolant = np.empty(n); coolant[0] = 40.0
    for k in range(1, n):  # first-order warm-up toward thermostat (88 C) plus load heating
        target = 88 + 6 * load[k]
        coolant[k] = coolant[k - 1] + (target - coolant[k - 1]) / 300.0
    coolant += rng.normal(0, 0.3, n)
    oil = 140 + 0.17 * (rpm - 650) + 40 * load + rng.normal(0, 4, n)
    boost = 100 + 160 * load ** 1.3 + rng.normal(0, 3, n)
    return {"rpm": rpm, "load": load, "coolant_temp": coolant,
            "oil_pressure": oil, "boost_pressure": boost}


def inject(data, sensor, fault, start, length, rng):
    x = data[sensor].copy()
    label = np.zeros(len(x), dtype=bool)
    end = min(len(x), start + length)
    scale = {"coolant_temp": 1.0, "oil_pressure": 4.0, "boost_pressure": 3.0}[sensor]
    if fault == "stuck":
        x[start:end] = x[start]
    elif fault == "drift":
        x[start:end] += np.linspace(0, 25 * scale, end - start)
    elif fault == "spike":
        idx = rng.choice(np.arange(start, end), size=max(3, (end - start) // 40), replace=False)
        x[idx] += rng.choice([-1, 1], size=len(idx)) * 60 * scale
        label[idx] = True
    elif fault == "dropout":
        x[start:end] = 0.0
    if fault != "spike":
        label[start:end] = True
    out = dict(data); out[sensor] = x
    return out, label


def make_dataset(n_trucks=40, seed=7):
    """Each truck gets one fault on one sensor; returns list of (data, sensor, fault, label)."""
    rng = np.random.default_rng(seed)
    runs = []
    for i in range(n_trucks):
        d = simulate_truck(seed=seed * 100 + i)
        sensor, fault = SENSORS[i % 3], FAULTS[(i // 3) % 4]
        start = int(rng.integers(1200, 2400)); length = int(rng.integers(300, 900))
        d, lab = inject(d, sensor, fault, start, length, rng)
        runs.append((d, sensor, fault, lab))
    return runs
