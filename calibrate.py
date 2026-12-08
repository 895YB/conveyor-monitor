"""
calibrate.py - one-time set-up for a real camera.

  python calibrate.py --source 0 --out my_line.json --length 1200 --width 400
  python calibrate.py --source line2.mp4 --out my_line.json --length 1200 --width 400 --count-line 600

1. Put two strips of tape across the belt a known distance apart (e.g. 1200 mm) - or use the
   belt's frame/side guards - and measure the usable belt width.
2. Click the 4 corners of that rectangle IN THIS ORDER:
       1: upstream edge, near side      2: downstream edge, near side
       3: downstream edge, far side     4: upstream edge, far side
   ("upstream" = where objects come from). Right-click to undo, Enter/Space to save, Esc to quit.
3. Optional --cam-x/--cam-y: camera mount position in the same belt coordinates (mm, tape measure;
   x along the belt from the upstream tape, y across from the near edge, usually negative).
   Used to measure object speed at the ground-contact edge (removes height parallax).

The saved JSON is what conveyor_monitor.py --calib expects. A rectified preview is shown after the
4th click: belt edges should be straight and parallel, tape strips vertical.
"""
import argparse, json
import numpy as np
import cv2

ORDER = ["1 upstream / near", "2 downstream / near", "3 downstream / far", "4 upstream / far"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--length", type=float, required=True, help="mm between the two tape strips")
    ap.add_argument("--width", type=float, required=True, help="usable belt width, mm")
    ap.add_argument("--count-line", type=float, default=None, help="mm from upstream edge (default: middle)")
    ap.add_argument("--cam-x", type=float, default=None); ap.add_argument("--cam-y", type=float, default=None)
    ap.add_argument("--frame", type=int, default=0, help="frame index to use from a video file")
    a = ap.parse_args()

    src = int(a.source) if a.source.isdigit() else a.source
    cap = cv2.VideoCapture(src)
    if isinstance(src, str): cap.set(cv2.CAP_PROP_POS_FRAMES, a.frame)
    ok, frame = cap.read()
    if not ok: raise SystemExit("could not read a frame")
    pts = []

    def on_mouse(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < 4: pts.append((x, y))
        if ev == cv2.EVENT_RBUTTONDOWN and pts: pts.pop()

    cv2.namedWindow("calibrate"); cv2.setMouseCallback("calibrate", on_mouse)
    while True:
        vis = frame.copy()
        for i, p in enumerate(pts):
            cv2.circle(vis, p, 5, (0, 255, 255), -1); cv2.putText(vis, str(i + 1), (p[0] + 6, p[1] - 6), 0, 0.6, (0, 255, 255), 2)
        if len(pts) > 1: cv2.polylines(vis, [np.int32(pts)], len(pts) == 4, (0, 255, 255), 1)
        msg = f"click {ORDER[len(pts)]}" if len(pts) < 4 else "Enter = save, right-click = undo"
        cv2.putText(vis, msg, (10, 25), 0, 0.7, (0, 0, 0), 4); cv2.putText(vis, msg, (10, 25), 0, 0.7, (255, 255, 255), 2)
        cv2.imshow("calibrate", vis)
        if len(pts) == 4:
            s = 2.0
            H = cv2.getPerspectiveTransform(np.float32(pts), np.float32([[0, 0], [a.length / s, 0],
                                            [a.length / s, a.width / s], [0, a.width / s]]))
            cv2.imshow("rectified preview", cv2.flip(cv2.warpPerspective(frame, H, (int(a.length / s), int(a.width / s))), 0))
        k = cv2.waitKey(30) & 0xFF
        if k == 27: return
        if k in (13, 32) and len(pts) == 4: break
    cfg = {"image_points": [list(map(float, p)) for p in pts], "belt_length_mm": a.length, "belt_width_mm": a.width,
           "count_line_mm": a.count_line if a.count_line is not None else a.length / 2,
           "flow_direction": "point0 -> point1"}
    if a.cam_x is not None and a.cam_y is not None:
        cfg["camera_xy_mm"] = [a.cam_x, a.cam_y]
    json.dump(cfg, open(a.out, "w"), indent=2)
    print("saved", a.out)


if __name__ == "__main__":
    main()
