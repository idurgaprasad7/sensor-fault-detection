"""Evaluate fault detection: per-sample precision/recall and per-run detection + delay by fault type."""
import json, sys
import numpy as np
from telemetry import make_dataset, simulate_truck, SENSORS, FAULTS
from detector import FaultDetector


def main(out="docs/results.json"):
    healthy = [simulate_truck(seed=9000 + i) for i in range(10)]
    det = FaultDetector().fit(healthy, SENSORS)
    runs = make_dataset()
    tp = fp = fn = 0
    by_fault = {f: {"runs": 0, "detected": 0, "delays": []} for f in FAULTS}
    for d, s, f, lab in runs:
        pred = det.detect(d, s)
        tp += int((pred & lab).sum()); fp += int((pred & ~lab).sum()); fn += int((~pred & lab).sum())
        b = by_fault[f]; b["runs"] += 1
        hit = np.where(pred & lab)[0]
        if len(hit):
            b["detected"] += 1
            b["delays"].append(int(hit[0] - np.where(lab)[0][0]))
    # false alarms on healthy trucks never seen in fitting
    fa_samples = total = 0
    for i in range(10):
        h = simulate_truck(seed=5000 + i)
        for s in SENSORS:
            p = det.detect(h, s); fa_samples += int(p.sum()); total += len(p)
    res = {
        "runs": len(runs),
        "precision": round(tp / (tp + fp), 3), "recall": round(tp / (tp + fn), 3),
        "healthy_false_alarm_rate": round(fa_samples / total, 5),
        "by_fault": {f: {"detected": f"{v['detected']}/{v['runs']}",
                         "median_delay_s": float(np.median(v["delays"])) if v["delays"] else None}
                     for f, v in by_fault.items()},
    }
    print(json.dumps(res, indent=2))
    with open(out, "w") as fh:
        json.dump(res, fh, indent=2)
    return res


if __name__ == "__main__":
    main(*(sys.argv[1:2]))
