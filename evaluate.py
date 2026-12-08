"""
evaluate.py - score a monitor run against the simulator's ground truth.

  python evaluate.py --gt sim_out --run run1

Reports: count error, belt speed error (overall / running / stopped),
per-object speed error at the moment each object was counted, and
which ground-truth objects were missed or double counted.
"""
import argparse, csv, json, collections
import numpy as np


def load(path):
    return list(csv.DictReader(open(path)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", default="sim_out"); ap.add_argument("--run", default="run")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    calib = json.load(open(f"{a.gt}/calibration.json"))
    line = calib["count_line_mm"]
    gt_b = load(f"{a.gt}/gt_belt.csv"); gt_c = load(f"{a.gt}/gt_counts.csv")
    gt_o = collections.defaultdict(list)
    for r in load(f"{a.gt}/gt_objects.csv"):
        gt_o[int(r["frame"])].append(r)
    fr = load(f"{a.run}/frames.csv"); ev = load(f"{a.run}/count_events.csv")

    # belt speed
    g = np.array([float(r["belt_speed_mm_s"]) for r in gt_b])[:len(fr)]
    m = np.array([float(r["belt_mm_s"]) for r in fr])[:len(g)]
    skip = 10
    e = np.abs(m - g)[skip:]; gg = g[skip:]
    run_ = gg > 20
    stop_ = gg == 0
    # state accuracy on stopped frames
    st = np.array([r["state"] for r in fr])[skip:len(g)]

    # object matching at count events: GT object whose centre is nearest the line
    fps = 25.0
    used, obj_err, rows = set(), [], []
    for e_ in ev:
        f = int(round(float(e_["t"]) * fps))
        cands = gt_o.get(f, [])
        best, bd = None, 1e9
        for o in cands:
            d = abs(float(o["x_mm"]) - line)
            if d < bd and o["id"] not in used: best, bd = o, d
        if best is not None and bd < 120:
            used.add(best["id"])
            err = float(e_["speed_mm_s"]) - float(best["speed_mm_s"])
            obj_err.append(err)
            rows.append((e_["n"], e_["t"], best["id"], float(best["speed_mm_s"]), float(e_["speed_mm_s"]), err))
        else:
            rows.append((e_["n"], e_["t"], "FALSE+", None, float(e_["speed_mm_s"]), None))
    gt_ids = [r["id"] for r in gt_c]
    missed = [i for i in gt_ids if i not in used]
    false_pos = [r for r in rows if r[2] == "FALSE+"]
    oe = np.abs(np.array(obj_err)) if obj_err else np.array([np.nan])
    rel = [abs(r[5]) / r[3] for r in rows if r[5] is not None and r[3] > 20]

    res = dict(
        gt_count=len(gt_c), measured_count=len(ev), matched=len(used),
        missed=missed, false_positives=len(false_pos),
        belt_mae_mm_s=round(float(e.mean()), 2), belt_p95_mm_s=round(float(np.percentile(e, 95)), 2),
        belt_mae_running_pct=round(float((e[run_] / gg[run_]).mean() * 100), 2),
        belt_stop_detect_pct=round(float((st[stop_] == "STOPPED").mean() * 100), 1) if stop_.any() else None,
        object_speed_mae_mm_s=round(float(oe.mean()), 2),
        object_speed_mae_pct=round(float(np.mean(rel) * 100), 2) if rel else None,
        proc_ms_mean=round(float(np.mean([float(r["proc_ms"]) for r in fr])), 2),
    )
    print(json.dumps(res, indent=2))
    print("\n  n      t   gt_id   gt_speed   measured    err")
    for r in rows:
        print(f"{r[0]:>3} {float(r[1]):6.2f}  {r[2]:>6}  {r[3] if r[3] is not None else '-':>8}  {r[4]:8.1f}  "
              f"{'' if r[5] is None else f'{r[5]:+6.1f}'}")
    if a.json:
        json.dump(dict(summary=res, events=rows), open(a.json, "w"), indent=2)


if __name__ == "__main__":
    main()
