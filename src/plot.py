import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from telemetry import simulate_truck, inject, SENSORS
from detector import FaultDetector

det = FaultDetector().fit([simulate_truck(seed=9000 + i) for i in range(10)], SENSORS)
d = simulate_truck(seed=3)
d, lab = inject(d, "oil_pressure", "drift", 1500, 900, np.random.default_rng(3))
pred = det.detect(d, "oil_pressure")
expected = (np.column_stack([np.ones_like(d["rpm"]), d["rpm"], d["load"], d["load"] ** 1.3]) @ det.models["oil_pressure"])
t = np.arange(len(lab)) / 60
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(t, d["oil_pressure"], lw=0.7, color="#1f5fa8", label="Measured oil pressure (drifting sensor)")
ax.plot(t, expected, lw=0.7, color="#888", label="Expected from rpm and load (model)")
ax.fill_between(t, 0, 1, where=lab, transform=ax.get_xaxis_transform(), color="#f4b400", alpha=0.2, label="Injected fault")
ax.fill_between(t, 0, 0.06, where=pred, transform=ax.get_xaxis_transform(), color="#c0392b", alpha=0.8, label="Detector alarm")
ax.set_xlabel("Time (min)"); ax.set_ylabel("kPa"); ax.legend(fontsize=8, loc="upper left"); ax.grid(alpha=0.3)
ax.set_title("Oil pressure sensor drift: model residual vs measured")
fig.tight_layout(); fig.savefig(sys.argv[1] if len(sys.argv) > 1 else "docs/drift_example.png", dpi=120)
