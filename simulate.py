"""
simulate.py - synthetic CCTV footage of a conveyor belt, with ground truth.

Renders an off-angle (side-on, elevated) pinhole camera looking at a 3D scene:
  * a textured rubber belt (seams, wear patches, dirt) that scrolls with a
    speed profile that ramps, cruises, slows, STOPS and restarts
  * boxes and cylinders with real height (visible side faces, soft shadows)
  * uneven spacing, end-to-end touching objects, side-by-side objects,
    a small object, and one object that slips (moves slower than the belt)
  * changing light: slow drift, a person's shadow sweeping across the belt,
    a light bank switching off (step change) with a colour cast, flicker
  * CCTV look: 640x480, 25 fps, sensor noise, blur, timestamp overlay, H.264

Outputs (in --out):
  conveyor_cctv.mp4      the camera feed
  calibration.json       4 clicked belt corners (with ~2 px "click" error) + belt size
  gt_belt.csv            frame, t, belt_speed_mm_s, belt_disp_mm
  gt_objects.csv         frame, t, id, x_mm, y_mm, speed_mm_s, len_mm, height_mm
  gt_counts.csv          id, t_cross, speed_mm_s   (centre crossing the count line)
"""
import argparse, csv, json, os, subprocess
import numpy as np
import cv2

FPS = 25
W_OUT, H_OUT = 640, 480
SS = 2                      # supersampling factor for rendering
BELT_W = 400.0              # mm, belt width
ROI_LEN = 1200.0            # mm, measured length of belt used for calibration
COUNT_LINE_X = 600.0        # mm
WX0, WX1, WY0, WY1 = -900, 2100, -1400, 1600     # world render extent (mm), 1 px = 1 mm
LIGHT = np.array([0.3, -0.25, 1.0]); LIGHT /= np.linalg.norm(LIGHT)
RAIL_H = 30.0


# ----------------------------------------------------------------------------- camera
def look_at(C, target, roll_deg):
    f = target - C; f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r)
    d = np.cross(f, r)
    R = np.stack([r, d, f])
    a = np.deg2rad(roll_deg)
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    R = Rz @ R
    t = -R @ C
    return R, t


C_POS = np.array([280.0, -560.0, 1500.0])
TARGET = np.array([640.0, 210.0, 0.0])
R_CAM, T_CAM = look_at(C_POS, TARGET, roll_deg=-7.0)
FX = 600.0 * SS
K = np.array([[FX, 0, W_OUT * SS / 2], [0, FX, H_OUT * SS / 2], [0, 0, 1]])


def project(P):
    """P: (N,3) world mm -> (N,2) render-image px."""
    Pc = (R_CAM @ np.asarray(P, float).T).T + T_CAM
    uv = (K @ Pc.T).T
    return uv[:, :2] / uv[:, 2:3]


def ground_homography(x0, y0, mm_per_px=1.0):
    """ground raster px (origin x0,y0 mm) -> render image px"""
    H = K @ np.column_stack([R_CAM[:, 0], R_CAM[:, 1], T_CAM])
    A = np.array([[mm_per_px, 0, x0], [0, mm_per_px, y0], [0, 0, 1.0]])
    return H @ A


# ----------------------------------------------------------------------------- speed / light profiles
def belt_speed(t):
    """mm/s. ramp, cruise, slow down, stop, restart faster."""
    if t < 3:   return 200 * t / 3
    if t < 20:  return 200
    if t < 24:  return 200 - 120 * (t - 20) / 4
    if t < 29:  return 80
    if t < 32:  return 80 * (1 - (t - 29) / 3)
    if t < 37:  return 0.0
    if t < 40:  return 260 * (t - 37) / 3
    return 260 * (1 + 0.05 * np.sin(2 * np.pi * (t - 40) / 6))


def light_gain(t, rng):
    g = 1.0 + 0.06 * np.sin(2 * np.pi * t / 23)
    if t >= 44: g *= 0.62                                      # one light bank goes off
    if t >= 52: g *= 1 + (0.85 / 0.62 - 1) * min(1.0, t - 52)  # partly restored over 1 s
    g *= 1 + 0.015 * rng.standard_normal()                     # flicker
    tint = np.array([1.0, 1.0, 1.0])
    if t >= 44: tint = np.array([1.08, 1.0, 0.92])             # cooler remaining lamps (BGR)
    return g, tint


def person_shadow(t):
    """returns (x_center_mm, strength) of a shadow band crossing the belt length-wise"""
    if 12 <= t <= 19:
        return -400 + (t - 12) / 7 * 2000, 0.5
    return None, 0


# ----------------------------------------------------------------------------- static textures
def make_textures(rng):
    q = 4                                            # floor raster: 4 mm / px
    h, w = (WY1 - WY0) // q, (WX1 - WX0) // q
    floor = np.full((h, w, 3), (92, 96, 99), np.float32)
    n = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), 8) * 50
    n += rng.standard_normal((h, w)).astype(np.float32) * 5
    floor += n[..., None]
    floor[(-250 - WY0) // q:(-220 - WY0) // q, :] = (40, 190, 220)      # painted safety line
    floor[(700 - WY0) // q:(760 - WY0) // q, :] = (60, 62, 66)          # cable trough
    for x in range(WX0, WX1, 1000):                                      # floor joints
        floor[:, (x - WX0) // q] *= 0.8

    # belt loop texture: 4800 mm long, 400 mm wide
    L = 4800
    belt = np.full((int(BELT_W), L), 58, np.float32)
    belt += cv2.GaussianBlur(rng.standard_normal(belt.shape).astype(np.float32), (0, 0), 3) * 10
    belt += cv2.GaussianBlur(rng.standard_normal(belt.shape).astype(np.float32), (0, 0), 30) * 14   # wear patches
    belt += rng.standard_normal(belt.shape).astype(np.float32) * 4
    for x in range(0, L, 600):                       # vulcanised seams / cleats
        belt[:, x:x + 4] += 30
    for _ in range(250):                             # dirt specks
        cx, cy = rng.integers(0, L), rng.integers(0, int(BELT_W))
        cv2.circle(belt, (int(cx), int(cy)), int(rng.integers(1, 4)), float(rng.uniform(75, 95)), -1)
    for _ in range(12):                              # longitudinal scuffs
        y = int(rng.integers(10, BELT_W - 10)); x = int(rng.integers(0, L - 400))
        cv2.line(belt, (x, y), (x + int(rng.integers(100, 400)), y), 72, 1)
    belt = np.clip(belt, 20, 120)
    return floor, belt


# ----------------------------------------------------------------------------- objects
PALETTE = {
    "cardboard": (60, 115, 175), "white": (225, 228, 230), "blue": (190, 95, 35),
    "red": (45, 45, 200), "green": (60, 160, 70), "yellow": (40, 200, 230),
    "grey": (170, 170, 168), "orange": (30, 120, 235),
}


def object_plan(rng):
    """list of object specs in feed order. gap = belt-distance gap to previous object (mm)."""
    P = []
    def add(kind, l, w, h, col, gap, y=None, slip=1.0, label=False, parallel=False):
        P.append(dict(kind=kind, l=l, w=w, h=h, col=col, gap=gap, y=y, slip=slip,
                      label=label, parallel=parallel))
    add("box", 220, 160, 140, "cardboard", 0, label=True)
    add("box", 180, 130, 110, "blue", 380)
    add("cyl", 110, 110, 180, "white", 260)
    add("box", 200, 150, 120, "cardboard", 0, label=True)          # touching, same colour
    add("box", 200, 150, 120, "cardboard", 0, label=True)          #   (end to end)
    add("box", 60, 60, 50, "red", 520)                             # small part
    add("box", 160, 110, 90, "green", 170)
    add("box", 150, 100, 90, "yellow", 0)                          # touching, different colour
    add("cyl", 100, 100, 160, "orange", 700, slip=0.78)            # slipping bottle
    add("box", 190, 120, 100, "grey", 650)
    add("box", 140, 110, 90, "blue", 0, y=105, parallel=True)      # side-by-side pair
    add("box", 140, 110, 90, "red", 0, y=295, parallel=True)
    add("cyl", 120, 120, 150, "white", 300)
    add("cyl", 120, 120, 150, "white", 0)                          # touching cylinders
    add("box", 240, 170, 150, "cardboard", 900, label=True)
    add("box", 130, 100, 80, "green", 90)                          # tight spacing
    add("box", 170, 140, 120, "white", 120)
    add("box", 210, 150, 130, "cardboard", 400, label=True)
    add("box", 160, 120, 100, "orange", 260)
    add("cyl", 110, 110, 170, "blue", 0)
    add("box", 200, 140, 110, "grey", 480)
    add("box", 150, 120, 100, "yellow", 220)
    add("box", 220, 160, 140, "cardboard", 330, label=True)
    add("box", 180, 130, 110, "red", 150)
    add("box", 170, 120, 100, "white", 0)
    add("cyl", 110, 110, 160, "green", 600)
    for i, p in enumerate(P):
        p["id"] = i + 1
        if p["y"] is None:
            p["y"] = float(np.clip(200 + rng.normal(0, 35), 40 + p["w"] / 2, BELT_W - 40 - p["w"] / 2))
        p["yaw"] = 0.0 if p["gap"] == 0 or p["parallel"] else float(rng.normal(0, 6))
        if p["kind"] == "cyl": p["yaw"] = 0.0
    # touching pairs share the same lateral position
    for i in range(1, len(P)):
        if P[i]["gap"] == 0 and not P[i]["parallel"]:
            P[i]["y"] = P[i - 1]["y"] + rng.normal(0, 8)
            P[i - 1]["yaw"] = 0.0
    return P


def footprint(o):
    """(N,2) world mm polygon of the object's base."""
    if o["kind"] == "box":
        hl, hw = o["l"] / 2, o["w"] / 2
        pts = np.array([[-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw]])
    else:
        a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        pts = np.stack([np.cos(a), np.sin(a)], 1) * (o["l"] / 2)
    c, s = np.cos(np.deg2rad(o["yaw"])), np.sin(np.deg2rad(o["yaw"]))
    pts = pts @ np.array([[c, s], [-s, c]])
    return pts + [o["x"], o["y"]]


def shade(col, n, gain_extra=1.0):
    d = max(0.0, float(np.dot(n, LIGHT)))
    return tuple(float(min(255, c * (0.42 + 0.62 * d) * gain_extra)) for c in col)


def draw_prism(img, base, h, col, label=False, outline=True):
    """draw a vertical prism with base polygon `base` (N,2 world mm), height h."""
    N = len(base)
    bot = np.column_stack([base, np.zeros(N)])
    top = np.column_stack([base, np.full(N, h)])
    pb, pt = project(bot), project(top)
    cam_xy = C_POS[:2]
    faces = []
    for i in range(N):
        j = (i + 1) % N
        e = base[j] - base[i]
        n = np.array([e[1], -e[0], 0.0]); n /= (np.linalg.norm(n) + 1e-9)
        mid = (base[i] + base[j]) / 2
        if np.dot(n[:2], cam_xy - mid) <= 0:
            continue                                         # back face
        quad = np.array([pb[i], pb[j], pt[j], pt[i]])
        faces.append((np.linalg.norm(mid - cam_xy), quad, shade(col, n)))
    for _, quad, c in sorted(faces, key=lambda f: -f[0]):
        cv2.fillPoly(img, [np.round(quad * 16).astype(np.int32)], c, cv2.LINE_AA, shift=4)
    topc = shade(col, np.array([0, 0, 1.0]))
    cv2.fillPoly(img, [np.round(pt * 16).astype(np.int32)], topc, cv2.LINE_AA, shift=4)
    if outline:
        dark = tuple(c * 0.55 for c in topc)
        cv2.polylines(img, [np.round(pt * 16).astype(np.int32)], True, dark, 2 * SS // 2 + 1, cv2.LINE_AA, shift=4)
    return pt


def draw_object(img, o):
    base = footprint(o)
    col = PALETTE[o["col"]]
    if o["kind"] == "box":
        draw_prism(img, base, o["h"], col)
        if o["label"]:                                       # shipping label on the lid
            lab = (base - [o["x"], o["y"]]) * 0.35 + [o["x"] - o["l"] * 0.12, o["y"] + o["w"] * 0.1]
            lp = project(np.column_stack([lab, np.full(len(lab), o["h"] + 0.5)]))
            cv2.fillPoly(img, [np.round(lp * 16).astype(np.int32)], (235, 238, 240), cv2.LINE_AA, shift=4)
    else:
        draw_prism(img, base, o["h"], col, outline=True)
        cap = (base - [o["x"], o["y"]]) * 0.45 + [o["x"], o["y"]]            # bottle cap
        draw_prism(img, cap, o["h"] + 18, tuple(c * 0.7 for c in col), outline=False)


# ----------------------------------------------------------------------------- main render loop
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="sim_out")
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    floor, belt_tex = make_textures(rng)
    BY0, BY1 = -70, int(BELT_W) + 70                 # belt band raster rows (mm)
    Hg = ground_homography(WX0, BY0)
    floor_img = cv2.warpPerspective(floor, ground_homography(WX0, WY0, 4.0), (W_OUT * SS, H_OUT * SS),
                                    flags=cv2.INTER_LINEAR, borderValue=(70, 72, 75))
    band_mask = cv2.warpPerspective(np.ones((BY1 - BY0, WX1 - WX0), np.float32), Hg, (W_OUT * SS, H_OUT * SS))[..., None]
    plan = object_plan(rng)
    RW, RH = W_OUT * SS, H_OUT * SS

    # calibration "clicked" by a user on the first frame: belt corners of a measured 1200 mm section
    corners_w = np.array([[0, 0, 0], [ROI_LEN, 0, 0], [ROI_LEN, BELT_W, 0], [0, BELT_W, 0]], float)
    corners_img = project(corners_w) / SS + rng.normal(0, 1.5, (4, 2))
    calib = {
        "image_points": np.round(corners_img, 1).tolist(),
        "belt_length_mm": ROI_LEN, "belt_width_mm": BELT_W,
        "flow_direction": "point0 -> point1",
        "camera_xy_mm": [round(float(C_POS[0]), -1), round(float(C_POS[1]), -1)],
        "count_line_mm": COUNT_LINE_X,
        "note": "image_points = belt corners clicked in the image; they map to belt coords (0,0), (L,0), (L,W), (0,W) mm. camera_xy_mm = tape-measured camera mount position in the same belt coords (optional, used for height-parallax correction)",
    }
    json.dump(calib, open(os.path.join(args.out, "calibration.json"), "w"), indent=2)

    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                           "-s", f"{W_OUT}x{H_OUT}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                           "-preset", "medium", "-crf", "27", "-pix_fmt", "yuv420p",
                           os.path.join(args.out, "conveyor_cctv.mp4")], stdin=subprocess.PIPE)

    fb = open(os.path.join(args.out, "gt_belt.csv"), "w", newline=""); wb = csv.writer(fb)
    fo = open(os.path.join(args.out, "gt_objects.csv"), "w", newline=""); wo = csv.writer(fo)
    fc = open(os.path.join(args.out, "gt_counts.csv"), "w", newline=""); wc = csv.writer(fc)
    wb.writerow(["frame", "t", "belt_speed_mm_s", "belt_disp_mm"])
    wo.writerow(["frame", "t", "id", "x_mm", "y_mm", "speed_mm_s", "len_mm", "height_mm"])
    wc.writerow(["id", "t_cross", "speed_mm_s"])

    SPAWN_X = -450.0
    active, next_i, disp, last_spawn_disp = [], 0, 0.0, None
    prev_len = 0.0
    nframes = int(args.seconds * FPS)
    belt_rows = slice(int(0 - BY0), int(BELT_W - BY0))
    xs = np.arange(WX0, WX1, dtype=np.float32)

    for f in range(nframes):
        t = f / FPS
        v = belt_speed(t)
        if f > 0:
            dd = (belt_speed(t - 1 / FPS) + v) / 2 / FPS
            disp += dd
            for o in active:
                ox = o["x"]; o["x"] += dd * o["slip"]
                if ox < COUNT_LINE_X <= o["x"]:
                    wc.writerow([o["id"], round(t, 3), round(v * o["slip"], 1)])
        # spawn
        while next_i < len(plan):
            p = plan[next_i]
            if p["parallel"] and next_i > 0 and plan[next_i - 1]["parallel"] and active and active[-1]["id"] == plan[next_i - 1]["id"]:
                o = dict(p); o["x"] = active[-1]["x"]; active.append(o); next_i += 1; continue
            need = 0 if last_spawn_disp is None else prev_len / 2 + p["gap"] + p["l"] / 2
            if last_spawn_disp is None or disp - last_spawn_disp >= need:
                o = dict(p)
                o["x"] = SPAWN_X + (0 if last_spawn_disp is None else (disp - last_spawn_disp - need))
                active.append(o); last_spawn_disp = disp - (o["x"] - SPAWN_X); prev_len = p["l"]; next_i += 1
            else:
                break
        active = [o for o in active if o["x"] < WX1 + 200]

        # --- ground layer (world raster) ---
        world = np.zeros((BY1 - BY0, WX1 - WX0, 3), np.float32)
        cols = ((xs - disp) % belt_tex.shape[1])
        i0 = np.floor(cols).astype(np.int64); fr = (cols - i0)[None, :]
        i1 = (i0 + 1) % belt_tex.shape[1]
        strip = belt_tex[:, i0] * (1 - fr) + belt_tex[:, i1] * fr
        world[belt_rows] = strip[..., None] * np.array([1.0, 1.0, 1.02], np.float32)
        # rails tops
        world[:int(0 - BY0)] = (150, 152, 158)
        world[int(BELT_W - BY0):] = (150, 152, 158)
        # soft object shadows
        sh = np.zeros(world.shape[:2], np.float32)
        for o in active:
            base = footprint(o)
            topp = base - LIGHT[:2] / LIGHT[2] * o["h"]
            hull = cv2.convexHull(np.vstack([base, topp]).astype(np.float32))
            cv2.fillPoly(sh, [np.round((hull.reshape(-1, 2) - [WX0, BY0]) * 4).astype(np.int32)], 1.0, cv2.LINE_AA, shift=2)
        sx, s_str = person_shadow(t)
        if sx is not None:
            band = np.exp(-((xs - sx) / 220.0) ** 2)[None, :] * s_str
            sh = sh * 0.3 + np.broadcast_to(band, sh.shape)
        else:
            sh = sh * 0.3
        sh = cv2.GaussianBlur(sh, (0, 0), 8)
        world *= (1 - np.clip(sh, 0, 0.8))[..., None]

        img = cv2.warpPerspective(world, Hg, (RW, RH), flags=cv2.INTER_LINEAR)
        img = img + floor_img * (1 - band_mask)
        # --- 3D layer: far rail, objects far->near, near rail ---
        far_rail = np.array([[WX0, BELT_W], [WX1, BELT_W], [WX1, BELT_W + 60], [WX0, BELT_W + 60]], float)
        draw_prism(img, far_rail, RAIL_H, (150, 152, 158), outline=False)
        for o in sorted(active, key=lambda o: -np.linalg.norm(np.array([o["x"], o["y"]]) - C_POS[:2])):
            draw_object(img, o)
        near_rail = np.array([[WX0, -60], [WX1, -60], [WX1, 0], [WX0, 0]], float)
        draw_prism(img, near_rail, RAIL_H, (150, 152, 158), outline=False)
        # --- camera: lighting, optics, sensor ---
        g, tint = light_gain(t, rng)
        img = img * g * tint
        img = cv2.resize(img, (W_OUT, H_OUT), interpolation=cv2.INTER_AREA)
        img = cv2.GaussianBlur(img, (0, 0), 0.7)
        # vignetting
        yy, xx = np.mgrid[0:H_OUT, 0:W_OUT]
        vig = 1 - 0.25 * (((xx - W_OUT / 2) / W_OUT) ** 2 + ((yy - H_OUT / 2) / H_OUT) ** 2) * 2
        img = img * vig[..., None] + rng.normal(0, 3.2, img.shape)
        frame = np.clip(img, 0, 255).astype(np.uint8)
        hh, mm_, ss_ = 14, 2 + int((31 + t) // 60), int(31 + t) % 60
        cv2.putText(frame, f"CAM-03 LINE-2  2026-12-08 {hh:02d}:{mm_:02d}:{ss_:02d}", (8, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 235, 235), 1, cv2.LINE_AA)
        ff.stdin.write(frame.tobytes())

        wb.writerow([f, round(t, 3), round(v, 2), round(disp, 2)])
        for o in active:
            wo.writerow([f, round(t, 3), o["id"], round(o["x"], 1), round(o["y"], 1), round(v * o["slip"], 1), o["l"], o["h"]])
        if f == 0:
            cv2.imwrite(os.path.join(args.out, "first_frame.png"), frame)
    ff.stdin.close(); ff.wait()
    fb.close(); fo.close(); fc.close()
    print("rendered", nframes, "frames;", next_i, "objects spawned")


if __name__ == "__main__":
    main()
