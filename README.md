# Sensor Fault Detection with Model Residuals

*Example application: engine sensors in heavy-duty truck telemetry.*

Detects faulty engine sensors (coolant temperature, oil pressure, boost pressure) from 1 Hz telemetry by
comparing each sensor with what the engine's operating point says it *should* read, plus plausibility rules,
the same idea used in on-board diagnostics.

![Drift example](docs/drift_example.png)

## Why I built this
A truck's dashboard trusts its sensors completely, but sensors fail in quiet ways: a coolant sensor freezes at
a normal-looking value, or an oil pressure sensor slowly drifts. I wanted to see how far you can get by asking
a simple question every second: *given how hard the engine is working right now, does this reading make
sense?* This project answers that question with an engine model, plausibility rules and measured results.

## How it works
1. **Telemetry model (`src/telemetry.py`)**: simulates trucks over an hour-long duty cycle (idle, cruise,
   climb). Signals are physically linked: oil and boost pressure rise with rpm and load, and coolant warms
   toward the thermostat set point.
2. **Fault injection**: one fault per truck, with ground-truth labels: **stuck** (frozen value),
   **drift** (slow bias), **spike** (out-of-family samples) and **dropout** (open circuit reads 0).
3. **Detector (`src/detector.py`)**:
   - *Range check*: value outside physical limits → dropout and large spikes
   - *Model residual*: expected value from rpm and load (least squares fit on healthy trucks); a sustained
     residual means drift, and a single 8-sigma residual means a spike
   - *Flatline check*: sensor variance ~0 while rpm is changing → stuck sensor
4. **Evaluation (`src/evaluate.py`)**: 40 faulty trucks plus 10 healthy trucks never used for fitting.

## Results (`docs/results.json`)
| Metric | Result |
|---|---|
| Faulty trucks detected | **40 / 40** |
| Sample-level precision / recall | **94.7% / 95.7%** |
| False alarms on 10 unseen healthy trucks (3 sensors each, 1 hour) | **0** |
| Median detection delay: dropout / spike / stuck / drift | **0 s / 0 s / 15 s / 48.5 s** |

## Run it
```bash
pip install numpy matplotlib pytest
cd src && python3 evaluate.py ../docs/results.json && python3 plot.py ../docs/drift_example.png
cd .. && pytest -q
```

## Notes
The data is simulated with a simplified engine model so the fault labels are exact. On real J1939 data,
the same residual approach would be fit on fleet data from healthy engines.
