"""
conveyor_monitor.py - real-time conveyor monitoring from a single CCTV camera.

Gives three live numbers:
  1. COUNT        objects that crossed the count line
  2. OBJECT SPEED each tracked object's own speed (mm/s), and its slip vs the belt
  3. BELT SPEED   the belt surface speed (mm/s, m/min) + state (RUNNING/SLOWING/STOPPED)

Pipeline (per frame):
  camera frame --homography--> top-down "belt plane" image (2 mm/px)
     |-- lighting normalisation (per-column belt reference -> handles global & moving shadows)
     |-- foreground = brighter-than-belt OR different colour   (shadows are darker -> ignored)
     |-- marker watershed + merge rules -> splits touching objects, keeps one box = one blob
     |-- belt speed: phase correlation of belt TEXTURE with objects masked out
     |-- tracker: Hungarian matching, belt-speed prediction, coasting through merges/occlusion
     |-- per-object speed: regression of the ground-contact edge (no height parallax)
     '-- count: track reference point crosses the count line (once per track)

Usage:
  python conveyor_monitor.py --source sim_out/conveyor_cctv.mp4 --calib sim_out/calibration.json --out run1
  python conveyor_monitor.py --source 0 --calib my_line.json --display          # live USB camera
  python conveyor_monitor.py --source rtsp://user:pw@cam/stream --calib my_line.json --display
"""
import argparse, collections, csv, json, os, subprocess, time
import numpy as np
import cv2
from scipy.optimize import linear_sum_assignment

# ----------------------------------------------------------------------------- parameters
P = dict(
    mm_per_px=2.0,          # resolution of the rectified belt image
    side_margin_mm=40,      # ignore strips along the belt edges (rails / guides)
    bright_thr=0.38,        # foreground if L > (1+thr) * local belt level
    chroma_thr=16.0,        # ... or Lab chroma distance from belt colour > thr
    min_area_mm2=2000,      # smallest object to report (~45 x 45 mm)
    min_thickness_mm=20,    # largest inscribed radius a real object must have (~0.35 x smallest product side)
    max_object_len_mm=330,  # longest single product as seen (incl. height parallax); used to
                            # decide whether two same-coloured touching pieces are one object
    stop_speed=5.0,         # mm/s below which the belt is "STOPPED"
    vel_window_s=0.6,       # regression window for object speed
    max_coast_s=0.8,        # coast a lost track on prediction this long (then graveyard 2 s)
    gate_mm=70,             # association gate
    entry_zone_mm=300,      # tracks must be born here (after start-up) to count immediately
    startup_s=2.0,          # objects already on the belt when monitoring starts
    orphan_s=1.5,           # a mid-belt-born track counts only after living alone this long
)


# ----------------------------------------------------------------------------- geometry
class BeltGeometry:
    def __init__(self, calib):
        self.L = float(calib["belt_length_mm"]); self.W = float(calib["belt_width_mm"])
        s = P["mm_per_px"]
        self.rw, self.rh = int(round(self.L / s)), int(round(self.W / s))
        src = np.float32(calib["image_points"])
        dst = np.float32([[0, 0], [self.rw, 0], [self.rw, self.rh], [0, self.rh]])
        self.H = cv2.getPerspectiveTransform(src, dst)
        self.Hinv = np.linalg.inv(self.H)
        self.count_x = float(calib.get("count_line_mm", self.L / 2))
        self.cam_xy = calib.get("camera_xy_mm")          # optional, for parallax-free reference point
        m = int(P["side_margin_mm"] / s)
        self.valid = np.zeros((self.rh, self.rw), np.uint8); self.valid[m:self.rh - m] = 1
        self.r0, self.r1 = m, self.rh - m

    def rectify(self, frame):
        return cv2.warpPerspective(frame, self.H, (self.rw, self.rh), flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_REPLICATE)

    def to_image(self, pts_mm):
        p = np.asarray(pts_mm, np.float32).reshape(-1, 1, 2) / P["mm_per_px"]
        return cv2.perspectiveTransform(p, self.Hinv).reshape(-1, 2)


# ----------------------------------------------------------------------------- segmentation
class Segmenter:
    def __init__(self, geo):
        self.g = geo
        self.ab_ref = None
        self.prev_fg = np.zeros((geo.rh, geo.rw), np.uint8)
        self.k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

    def normalise(self, rect):
        g = self.g
        blur = cv2.medianBlur(rect, 5)
        lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB).astype(np.float32)
        Lc, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
        # belt brightness reference per column: 30th percentile across the belt width.
        # A shadow band, a lamp failing or auto-exposure all scale whole columns -> divided out.
        band = Lc[g.r0:g.r1]
        prof = np.percentile(band, 30, axis=0).astype(np.float32)
        prof = cv2.GaussianBlur(prof.reshape(1, -1), (0, 0), 6).ravel()
        prof = np.maximum(prof, 4.0)
        Ln = Lc / prof[None, :]
        # belt colour reference (slowly adapting; only from pixels that were belt last frame)
        bm = (self.prev_fg[g.r0:g.r1] == 0)
        if bm.sum() > 500:
            ab = np.array([np.median(a[g.r0:g.r1][bm]), np.median(b[g.r0:g.r1][bm])])
            self.ab_ref = ab if self.ab_ref is None else 0.9 * self.ab_ref + 0.1 * ab
        chroma = np.hypot(a - self.ab_ref[0], b - self.ab_ref[1])
        # a lightly smoothed copy keeps thin seams between touching objects (median would erase them)
        sharp = cv2.GaussianBlur(rect, (0, 0), 0.8)
        lab_s = cv2.cvtColor(sharp, cv2.COLOR_BGR2LAB).astype(np.float32)
        Ls = lab_s[..., 0] / prof[None, :]
        self.edge_src = (sharp, Ls, lab_s[..., 1] - self.ab_ref[0], lab_s[..., 2] - self.ab_ref[1])
        return blur, Ln, a - self.ab_ref[0], b - self.ab_ref[1], chroma, float(np.median(prof))

    def segment(self, rect):
        g, s2 = self.g, P["mm_per_px"] ** 2
        blur, Ln, da, db, chroma, level = self.normalise(rect)
        # colour cue only where not darker than the belt: H.264 4:2:0 smears the chroma of saturated
        # objects into the surrounding (shadowed) belt, which must not become foreground.
        fg = (((Ln > 1 + P["bright_thr"]) | ((chroma > P["chroma_thr"]) & (Ln > 0.8))) & (g.valid > 0)).astype(np.uint8)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self.k3)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self.k7)
        cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        fg[:] = 0
        for c in cnts:
            if cv2.contourArea(c) * s2 >= P["min_area_mm2"] * 0.5:
                cv2.drawContours(fg, [c], -1, 1, -1)          # also fills holes (labels, logos)
        regions = self.split(blur, Ln, da, db, fg)
        self.prev_fg = fg
        return regions, fg, Ln, level

    def split(self, blur, Ln, da, db, fg):
        """marker-controlled watershed on edges, then merge over-segments:
           (a) regions fully enclosed by another region (a label on a box)
           (b) a darker face of the same hue next to a brighter one (side face of a box)
           (c) fragments that are too small to be an object"""
        s2 = P["mm_per_px"] ** 2
        if fg.sum() == 0:
            return []
        sharp, Ls, das, dbs = self.edge_src
        gx = cv2.Sobel(Ls, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(Ls, cv2.CV_32F, 0, 1, ksize=3)
        gl = np.hypot(gx, gy)
        ca = cv2.Sobel(das, cv2.CV_32F, 1, 0, ksize=3) ** 2 + cv2.Sobel(das, cv2.CV_32F, 0, 1, ksize=3) ** 2
        cb = cv2.Sobel(dbs, cv2.CV_32F, 1, 0, ksize=3) ** 2 + cv2.Sobel(dbs, cv2.CV_32F, 0, 1, ksize=3) ** 2
        gc = np.sqrt(ca + cb)
        edge = ((gl > 0.9) | (gc > 28)).astype(np.uint8)
        # seeds come from lid-like pixels only: a side face is much darker than the lid next to it,
        # and a continuous side strip would otherwise chain touching objects into one seed.
        face = (Ls < 0.8 * cv2.dilate(Ls * fg, np.ones((25, 25), np.uint8))).astype(np.uint8)
        interior = cv2.erode(fg, self.k3) & (1 - cv2.dilate(edge, self.k3)) & (1 - face)
        n, lab = cv2.connectedComponents(interior, connectivity=4)
        markers = np.zeros(fg.shape, np.int32)
        k = 2
        areas = np.bincount(lab.ravel(), minlength=n)
        for i in range(1, n):
            if areas[i] * s2 >= 150:
                markers[lab == i] = k; k += 1
        if k == 2:                                             # no interior -> one region per blob
            n2, lab2 = cv2.connectedComponents(fg)
            return [lab2 == i for i in range(1, n2)]
        markers[cv2.dilate(fg, self.k7) == 0] = 1             # background marker
        ws = cv2.watershed(sharp, markers)
        ws[fg == 0] = 1
        labels = [i for i in range(2, k) if (ws == i).any()]
        parent = {i: i for i in labels}
        def find(i):
            while parent[i] != i: i = parent[i]
            return i
        ws_d = ws.copy(); ws_d[ws_d < 0] = 0          # 0 = watershed line, 1 = background
        lut = np.arange(k)
        drop = set()
        for _ in range(4):
            for i in labels: lut[i] = find(i)
            cur = lut[ws_d]
            roots = sorted(set(int(lut[i]) for i in labels))
            rs = {}
            for r in roots:
                m = cur == r
                rs[r] = dict(area=int(m.sum()), L=float(np.median(Ln[m])),
                             ab=np.array([float(da[m].mean()), float(db[m].mean())]), mask=m)
            changed = False
            drop.clear()
            for r in roots:
                if find(r) != r: continue
                m = rs[r]["mask"]
                ring = cv2.dilate(m.astype(np.uint8), self.k5).astype(bool) & ~m
                ring &= self.g.valid > 0                 # the crop margin is not "background"
                ring &= cur != 0                         # nor are watershed boundary pixels
                if ring.sum() == 0: continue
                nb = cur[ring]
                bg_touch = np.count_nonzero(nb == 1)
                nbrs = collections.Counter()
                for v in nb[nb >= 2]:
                    fv = find(int(v))
                    if fv != r: nbrs[fv] += 1
                if not nbrs:
                    continue
                best = max(nbrs, key=nbrs.get)
                target = None
                if nbrs[best] >= 0.55 * ring.sum() or bg_touch < 0.08 * ring.sum() \
                        or inside(rs[r]["mask"], rs[best]["mask"]):               # (a) enclosed / inside
                    target = best
                elif rs[r]["area"] * s2 < P["min_area_mm2"]:                     # (c) small fragment
                    target = best
                else:                                                             # (b) side face
                    for nbh, shared in nbrs.most_common():
                        if shared < 8 or nbh not in rs: continue
                        A, B = rs[r], rs[nbh]
                        if not same_hue(A["ab"], B["ab"]): continue
                        both = A["mask"] | B["mask"]
                        xs = np.nonzero(both.any(0))[0]
                        length = (xs[-1] - xs[0] + 1) * P["mm_per_px"]
                        if A["L"] >= 0.82 * B["L"]:
                            continue        # equally lit -> two lids side by side, keep apart
                        # a darker face of the same hue = side/end face of that object (overhead light)
                        if length <= P["max_object_len_mm"] and solidity(both) >= 0.75:
                            target = nbh; break
                        drop.add(r)                                               # (d) orphan side face
                if target is not None and target != r:
                    parent[r] = target; changed = True
            if not changed:
                break
        for i in labels: lut[i] = find(i)
        cur = lut[ws_d]
        out = []
        for r in sorted(set(int(lut[i]) for i in labels)):
            if r in drop: continue
            m = cur == r
            m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, self.k3).astype(bool) & (fg > 0)
            if m.sum() * s2 < P["min_area_mm2"]:
                continue
            # thickness: slivers (rim highlights, colour bleed, edge strips) are not objects
            if cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 3).max() * P["mm_per_px"] < P["min_thickness_mm"]:
                continue
            # region-level evidence: clearly brighter than belt, or strongly coloured on average
            # (rejects compression colour halos and faint shading that only just crossed a threshold)
            if np.median(Ln[m]) > 1 + P["bright_thr"] or np.median(np.hypot(da[m], db[m])) > 1.6 * P["chroma_thr"]:
                out.append(m)
        return out


def bbox(mask):
    ys = np.nonzero(mask.any(1))[0]; xs = np.nonzero(mask.any(0))[0]
    return xs[0], xs[-1], ys[0], ys[-1]


def inside(a, b, tol=3):
    """bounding box of a lies within bounding box of b (a label/logo on a lid)."""
    ax0, ax1, ay0, ay1 = bbox(a); bx0, bx1, by0, by1 = bbox(b)
    return ax0 >= bx0 - tol and ax1 <= bx1 + tol and ay0 >= by0 - tol and ay1 <= by1 + tol


def solidity(mask):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(cs) != 1:
        return 0.0
    a = cv2.contourArea(cs[0]); h = cv2.contourArea(cv2.convexHull(cs[0]))
    return a / h if h > 0 else 0.0


def same_hue(ab1, ab2):
    n1, n2 = np.linalg.norm(ab1), np.linalg.norm(ab2)
    if n1 < 9 and n2 < 9:
        return True                                    # both neutral (white / grey)
    if n1 < 5 or n2 < 5:
        return False
    return float(np.dot(ab1, ab2) / (n1 * n2)) > 0.85


# ----------------------------------------------------------------------------- belt speed
class BeltSpeed:
    """Belt surface speed from the belt's OWN texture (seams, splices, dirt, wear), not from objects.
    Each frame the rectified belt is band-pass filtered and contrast-normalised (cancels lighting
    level and slow shadows), objects are masked out (a slipping object can't bias the reading),
    and the remaining belt pixels are collapsed to a 1-D profile along the direction of travel.
    The shift between the current profile and the one ~4 frames ago (normalised cross-correlation,
    sub-pixel peak) gives displacement / time = belt speed. A longer baseline = more precision."""
    LAG = 4
    def __init__(self, geo, max_speed_mm_s=600):
        self.g = geo
        self.hist_prof = collections.deque(maxlen=self.LAG + 1)
        self.max_speed = max_speed_mm_s
        self.v = 0.0; self.conf = 0.0
        self.hist = collections.deque(maxlen=50)
        self.raw = collections.deque(maxlen=3)

    def profile(self, rect, fg):
        g = self.g
        band = cv2.cvtColor(rect[g.r0:g.r1], cv2.COLOR_BGR2GRAY).astype(np.float32)
        band = cv2.GaussianBlur(band, (0, 0), 1.0)
        lo = cv2.GaussianBlur(band, (0, 0), 20)
        hp = np.clip((band - lo) / (lo + 4.0), -0.4, 0.4)
        ok = cv2.dilate(fg[g.r0:g.r1], np.ones((9, 15), np.uint8)) == 0
        n = ok.sum(0)
        prof = np.where(n > 0, (hp * ok).sum(0) / np.maximum(n, 1), 0.0)
        valid = n > 0.3 * ok.shape[0]
        prof = prof - prof[valid].mean() if valid.any() else prof
        return prof.astype(np.float32), valid

    def match(self, ref, cur, max_shift):
        (pr, vr), (pc, vc) = ref, cur
        N = len(pr); scores = np.full(2 * max_shift + 1, -1.0)
        for k, sft in enumerate(range(-max_shift, max_shift + 1)):
            if sft >= 0: a, va, b, vb = pc[sft:], vc[sft:], pr[:N - sft], vr[:N - sft]
            else:        a, va, b, vb = pc[:N + sft], vc[:N + sft], pr[-sft:], vr[-sft:]
            m = va & vb
            if m.sum() < 0.35 * N: continue
            x, y = a[m] - a[m].mean(), b[m] - b[m].mean()
            den = np.sqrt((x * x).sum() * (y * y).sum())
            if den > 0: scores[k] = (x * y).sum() / den
        k = int(np.argmax(scores)); best = scores[k]
        off = 0.0
        if 0 < k < len(scores) - 1 and scores[k - 1] > -1 and scores[k + 1] > -1:
            d = scores[k - 1] - 2 * best + scores[k + 1]
            if d < 0: off = 0.5 * (scores[k - 1] - scores[k + 1]) / d
        return k - max_shift + off, best

    def update(self, rect, fg, t):
        cur = self.profile(rect, fg)
        self.hist_prof.append((t, cur))
        if len(self.hist_prof) > 1:
            t0, ref = self.hist_prof[0]
            dt = t - t0
            ms = int(self.max_speed * dt / P["mm_per_px"]) + 3
            shift, score = self.match(ref, cur, ms)
            self.conf = score
            if score > 0.35 and dt > 0:
                self.raw.append(shift * P["mm_per_px"] / dt)
        if self.raw:
            self.v = 0.5 * self.v + 0.5 * float(np.median(self.raw))
        if abs(self.v) < 1.5: self.v = 0.0
        self.hist.append(self.v)
        return self.v

    def state(self, fps):
        if abs(self.v) < P["stop_speed"]:
            return "STOPPED"
        h = list(self.hist)
        if len(h) >= int(fps):
            dv = (h[-1] - h[-int(fps)])            # change over ~1 s
            if dv < -15: return "SLOWING"
            if dv > 15: return "SPEEDING UP"
        return "RUNNING"


# ----------------------------------------------------------------------------- tracking
class Track:
    _next = 1
    def __init__(self, det, t, belt_v):
        self.id = None                       # assigned when confirmed
        self.x = det["cx"]; self.y = det["cy"]; self.length = det["len"]; self.side = det["side"]
        self.v = belt_v; self.v_meas = False
        self.hits, self.miss_t, self.last_t = 1, 0.0, t
        self.samples = collections.deque()   # (t, xref) clean samples
        self.counted = False; self.det = det; self.coasting = False
        self.vs = collections.deque(maxlen=5)
        self.t_birth = t
        # objects enter at the upstream edge; anything appearing mid-belt (after start-up) is suspect
        self.born_entry = det["box"][0] < P["entry_zone_mm"] or t < P["startup_s"]
        self.frames = 0; self.adj = 0
        self.add_sample(det, t)

    @property
    def confirmed(self):
        return self.id is not None

    def add_sample(self, det, t):
        if det["side"] != self.side:          # reference edge flipped (object passed under camera)
            self.samples.clear(); self.side = det["side"]
        if det["ref_ok"] and (self.hits < 4 or abs(det["len"] - self.length) < 0.2 * self.length + 8):
            self.samples.append((t, det["xref"]))
        while self.samples and t - self.samples[0][0] > P["vel_window_s"]:
            self.samples.popleft()

    def fit_speed(self, belt_v):
        if len(self.samples) >= 6 and self.samples[-1][0] - self.samples[0][0] > 0.3:
            ts = np.array([s[0] for s in self.samples]); xs = np.array([s[1] for s in self.samples])
            tt = ts - ts.mean()
            c = np.polyfit(tt, xs, 1)
            keep = np.abs(np.polyval(c, tt) - xs) < 12             # drop edge glitches, refit
            if keep.sum() >= 5:
                c = np.polyfit(tt[keep], xs[keep], 1)
            else:
                keep[:] = True
            v = c[0]
            res = np.polyval(c, tt[keep]) - xs[keep]
            if res.std() > 6.0:
                return                                              # inconsistent edge, skip
            self.vs.append(v)
            self.v = float(np.median(self.vs)); self.v_meas = True
        elif not self.v_meas:
            self.v = belt_v


class Tracker:
    """Hungarian association on centroids with belt-speed prediction.
    Robustness for real lines:
      * merged blobs (touching objects the segmenter could not split): a detection that contains the
        predicted positions of 2+ tracks supports all of them; they coast on prediction meanwhile
      * re-identification: lost tracks are kept in a graveyard (until they would have left the view,
        max 10 s) and revived if a detection
        appears where they should be now (occlusion, glare, a missed frame) -> no double count
      * fragments (halo, side face) that coast inside another object's detection are dropped
      * counting = crossing the line, once per track; coasting tracks may count only if well established
    """
    def __init__(self, geo):
        self.g = geo
        self.tracks = []
        self.grave = []
        self.count = 0
        self.events = []

    def _inside(self, det, x, y, pad=0):
        m = det["mask"]; s_ = P["mm_per_px"]
        px, py = int(round(x / s_)), int(round(y / s_))
        y0, y1 = max(0, py - pad), min(m.shape[0], py + pad + 1)
        x0, x1 = max(0, px - pad), min(m.shape[1], px + pad + 1)
        return y0 < y1 and x0 < x1 and m[y0:y1, x0:x1].any()

    def step(self, dets, t, dt, belt_v):
        for tr in self.tracks:
            tr.prev_x = tr.x
            tr.x += (tr.v if tr.v_meas else belt_v) * dt
        # merged detections: contain the predicted centre of >= 2 established tracks
        merged = {}
        for j, d in enumerate(dets):
            inside = [i for i, tr in enumerate(self.tracks) if tr.hits >= 5 and self._inside(d, tr.x, tr.y, 2)]
            if len(inside) >= 2:
                merged[j] = inside
        T, D = len(self.tracks), len(dets)
        matched_t, matched_d = set(), set()
        for j, idx in merged.items():                       # support all tracks inside, update none
            matched_d.add(j)
            for i in idx:
                tr = self.tracks[i]; matched_t.add(i)
                tr.det = dets[j]; tr.coasting = True; tr.miss_t = 0.0; tr.hits += 1
        if T and D:
            C = np.full((T, D), 1e6)
            for i, tr in enumerate(self.tracks):
                if i in matched_t: continue
                gate = P["gate_mm"] + 0.3 * tr.length + 150 * tr.miss_t
                for j, d in enumerate(dets):
                    if j in matched_d: continue
                    dx, dy = abs(tr.x - d["cx"]), abs(tr.y - d["cy"])
                    if dx < gate and dy < 80:
                        C[i, j] = dx + 1.5 * dy + 0.3 * abs(tr.length - d["len"])
            ri, ci = linear_sum_assignment(C)
            for i, j in zip(ri, ci):
                if C[i, j] >= 1e6: continue
                matched_t.add(i); matched_d.add(j)
                tr, d = self.tracks[i], dets[j]
                tr.coasting = False
                tr.len_before = tr.det["len"] if tr.det is not None else tr.length
                tr.x, tr.y = d["cx"], d["cy"]
                tr.length = d["len"] if tr.hits < 5 else 0.85 * tr.length + 0.15 * d["len"]
                tr.add_sample(d, t)
                tr.det = d; tr.hits += 1; tr.miss_t = 0.0; tr.last_t = t
                if tr.id is None and tr.hits >= 5:
                    tr.id = Track._next; Track._next += 1
                tr.fit_speed(belt_v)
        for i, tr in enumerate(self.tracks):
            if i not in matched_t:
                tr.miss_t += dt; tr.coasting = True; tr.det = None
        # fragments: a coasting track sitting inside another track's own detection
        live = [tr for tr in self.tracks if tr.det is not None and not tr.coasting]
        for tr in self.tracks:
            if tr.det is None and any(self._inside(o.det, tr.x, tr.y) for o in live):
                tr.miss_t = 1e9; tr.fragment = True
        # new detections: try to revive a recently lost track first (re-identification)
        # forget lost tracks once they would have travelled out of view or after 10 s
        self.grave = [gv for gv in self.grave if t - gv.last_t < 10.0
                      and gv.x + gv.v * (t - gv.grave_t) - gv.length / 2 < self.g.L + 50]
        for j, d in enumerate(dets):
            if j in matched_d: continue
            best, bd = None, 1e9
            for gv in self.grave:
                xp = gv.x + gv.v * (t - gv.grave_t)
                dx, dy = abs(xp - d["cx"]), abs(gv.y - d["cy"])
                if dx < 60 + 0.25 * abs(gv.v) * (t - gv.grave_t) + 0.3 * gv.length and dy < 60 and dx < bd:
                    best, bd = gv, dx
            if best is not None:
                self.grave.remove(best)
                best.prev_x = best.x + best.v * (t - best.grave_t) - best.v * dt
                best.x, best.y, best.det, best.coasting, best.miss_t = d["cx"], d["cy"], d, False, 0.0
                best.samples.clear(); best.add_sample(d, t); best.hits += 1
                self.tracks.append(best)
            else:
                nt = Track(d, t, belt_v)
                if not nt.born_entry:
                    # genuine split of a merged pair: a neighbour's blob shrank by about this one's size
                    for o in self.tracks:
                        if o.det is None or o.coasting or not hasattr(o, "len_before"): continue
                        c, b = o.det["box"], d["box"]
                        gx = max(c[0] - b[1], b[0] - c[1]); gy = max(c[2] - b[3], b[2] - c[3])
                        if gx < 15 and gy < 15 and o.len_before - o.det["len"] >= 0.6 * d["len"]:
                            nt.born_entry = o.born_entry; break
                self.tracks.append(nt)
        # adjacency bookkeeping (is this track glued to another object?)
        livedets = [tr for tr in self.tracks if tr.det is not None]
        for tr in livedets:
            tr.frames += 1
            b = tr.det["box"]
            for o in livedets:
                if o is tr or o.det is tr.det: continue
                c = o.det["box"]
                gx = max(c[0] - b[1], b[0] - c[1]); gy = max(c[2] - b[3], b[2] - c[3])
                if gx < 15 and gy < 15:
                    tr.adj += 1; break
        # count
        for tr in self.tracks:
            if not tr.confirmed or tr.counted:
                continue
            if tr.miss_t > 0 and (tr.hits < 12 or tr.miss_t > 0.6):
                continue                       # only well-established tracks may count while coasting
            trusted = tr.born_entry or (t - tr.t_birth >= P["orphan_s"] and tr.adj < 0.3 * max(tr.frames, 1))
            crossed = hasattr(tr, "prev_x") and tr.prev_x < self.g.count_x <= tr.x
            late = (not tr.born_entry) and trusted and tr.x >= self.g.count_x     # re-found past the line
            if trusted and (crossed or late):
                tr.counted = True; self.count += 1
                self.events.append(dict(n=self.count, t=round(t, 3), id=tr.id, speed_mm_s=round(tr.v, 1),
                                        belt_mm_s=round(belt_v, 1), coasting=tr.coasting))
        # prune (lost confirmed tracks go to the graveyard)
        keep = []
        for tr in self.tracks:
            if tr.x - tr.length / 2 > self.g.L + 20: continue
            if not tr.confirmed and tr.miss_t > 0.12: continue
            if tr.miss_t > P["max_coast_s"]:
                if tr.confirmed and not getattr(tr, "fragment", False) and tr.miss_t < 1e8:
                    tr.grave_t = t; self.grave.append(tr)
                continue
            keep.append(tr)
        self.tracks = keep


def make_detections(regions, geo):
    s = P["mm_per_px"]
    dets = []
    for m in regions:
        ys, xs = np.nonzero(m)
        x_lo, x_hi = np.percentile(xs, 2) * s, np.percentile(xs, 98) * s
        cx, cy = xs.mean() * s, ys.mean() * s
        at_entry = xs.min() <= 2; at_exit = xs.max() >= geo.rw - 3
        # reference point = the edge nearest the camera along the belt: that edge is the
        # object's ground contact, so it has no height parallax (a tall box's top 'slides'
        # faster than the box itself in an off-angle view).
        if geo.cam_xy is not None:
            up = geo.cam_xy[0] <= cx
            xref = x_lo if up else x_hi
            ref_ok = (not at_entry) if up else (not at_exit)
        else:
            xref, ref_ok = cx, not (at_entry or at_exit)
        side = 0 if geo.cam_xy is None else (1 if up else -1)
        dets.append(dict(mask=m, xref=float(xref), side=side, cx=float(cx), cy=float(cy), len=float(x_hi - x_lo),
                         box=(float(xs.min() * s), float(xs.max() * s), float(ys.min() * s), float(ys.max() * s)),
                         area=float(m.sum() * s * s), ref_ok=bool(ref_ok)))
    return dets


# ----------------------------------------------------------------------------- lighting monitor
class LightMonitor:
    def __init__(self):
        self.base = None; self.event_until = -1; self.msg = ""
    def update(self, level, t):
        if self.base is None: self.base = level
        r = level / max(self.base, 1e-3)
        if abs(r - 1) > 0.12:
            self.event_until = t + 3; self.msg = f"LIGHT CHANGE {100 * (r - 1):+.0f}% (compensated)"
            self.base = level
        else:
            self.base = 0.98 * self.base + 0.02 * level
        return self.msg if t < self.event_until else "light OK"


# ----------------------------------------------------------------------------- drawing
COL = dict(txt=(235, 235, 235), dim=(150, 150, 150), acc=(0, 215, 255), ok=(90, 220, 90),
           warn=(0, 140, 255), bad=(60, 60, 235), trk=(255, 200, 60), panel=(32, 30, 28))


def put(img, s, xy, sc=0.5, col=COL["txt"], th=1, outline=True):
    if outline:
        cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, sc, (0, 0, 0), th + 2, cv2.LINE_AA)
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, sc, col, th, cv2.LINE_AA)


def pput(*a, **k):
    put(*a, outline=False, **k)


def draw(frame, rect, fg, geo, trk, belt, state, t, fps_proc, light, speed_hist):
    H, W = frame.shape[:2]
    cam = frame.copy()
    # ROI + count line on the camera view
    roi = geo.to_image([[0, 0], [geo.L, 0], [geo.L, geo.W], [0, geo.W]])
    cv2.polylines(cam, [np.int32(roi)], True, (200, 200, 200), 1, cv2.LINE_AA)
    cl = geo.to_image([[geo.count_x, 0], [geo.count_x, geo.W]])
    cv2.line(cam, tuple(np.int32(cl[0])), tuple(np.int32(cl[1])), COL["acc"], 2, cv2.LINE_AA)
    put(cam, "COUNT LINE", tuple(np.int32(cl[1]) + [-40, -8]), 0.4, COL["acc"])
    s = P["mm_per_px"]
    placed = []                                   # label boxes already drawn (avoid overlaps)
    for tr in sorted(trk.tracks, key=lambda q: -q.x):
        if not tr.confirmed: continue
        col = COL["ok"] if tr.counted else COL["trk"]
        if tr.det is not None:
            cs, _ = cv2.findContours(tr.det["mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in cs:
                pts = geo.to_image(c.reshape(-1, 2) * s)
                cv2.polylines(cam, [np.int32(pts)], True, col, 2, cv2.LINE_AA)
            top = geo.to_image([[tr.det["cx"], tr.det["cy"]]])[0]
        else:
            top = geo.to_image([[tr.x, tr.y]])[0]
            cv2.circle(cam, tuple(np.int32(top)), 5, COL["dim"], 1, cv2.LINE_AA)
        vv = 0.0 if abs(tr.v) < 3 else tr.v
        lab = f"#{tr.id} {vv:.0f} mm/s" if tr.v_meas else f"#{tr.id} ~{vv:.0f}"
        (tw_, th2), _ = cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        x0, y0 = int(top[0]) - tw_ // 2, int(top[1]) - 14
        for _ in range(6):
            if not any(abs(x0 - px) < (tw_ + pw) / 2 + 4 and abs(y0 - py) < th2 + 6 for px, py, pw in placed):
                break
            y0 -= th2 + 6
        placed.append((x0, y0, tw_))
        cv2.rectangle(cam, (x0 - 3, y0 - th2 - 3), (x0 + tw_ + 3, y0 + 4), (0, 0, 0), -1)
        cv2.putText(cam, lab, (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    # top HUD on camera
    cv2.rectangle(cam, (0, H - 34), (W, H), (0, 0, 0), -1)
    scol = {"STOPPED": COL["bad"], "SLOWING": COL["warn"], "SPEEDING UP": COL["acc"]}.get(state, COL["ok"])
    put(cam, f"COUNT {trk.count}", (10, H - 10), 0.7, COL["acc"], 2)
    put(cam, f"BELT {belt:5.0f} mm/s  {belt * 0.06:4.1f} m/min", (165, H - 10), 0.6, COL["txt"], 1)
    put(cam, state, (470, H - 10), 0.6, scol, 2)

    # side panel
    PW = 400
    pan = np.full((H, PW, 3), COL["panel"], np.uint8)
    pput(pan, "CONVEYOR MONITOR", (12, 24), 0.6, COL["txt"], 1)
    pput(pan, f"t={t:6.1f}s  proc {fps_proc:4.0f} fps", (220, 24), 0.42, COL["dim"])
    pput(pan, "OBJECTS PASSED", (12, 52), 0.42, COL["dim"]); pput(pan, f"{trk.count}", (12, 92), 1.3, COL["acc"], 3)
    pput(pan, "BELT SPEED", (150, 52), 0.42, COL["dim"])
    pput(pan, f"{belt / 1000:.3f} m/s", (150, 78), 0.7, COL["txt"], 2)
    pput(pan, f"{belt * 0.06:.1f} m/min  {state}", (150, 98), 0.45, scol, 1)
    # top-down view (flipped so far side is up, like the camera)
    td = rect.copy()
    ov = td.copy(); ov[fg > 0] = (0.5 * ov[fg > 0] + [0, 90, 120]).astype(np.uint8); td = ov
    cxp = int(geo.count_x / s); cv2.line(td, (cxp, 0), (cxp, geo.rh), COL["acc"], 1)
    td = cv2.flip(td, 0)                                   # far side up, like the camera view
    for tr in trk.tracks:
        if tr.confirmed:
            p = (int(tr.x / s), geo.rh - 1 - int(tr.y / s))
            cv2.circle(td, p, 3, COL["ok"] if tr.counted else COL["trk"], -1)
            put(td, str(tr.id), (p[0] + 4, p[1] - 4), 0.5, COL["txt"])
    tw = PW - 20; th_ = int(td.shape[0] * tw / td.shape[1])
    td = cv2.resize(td, (tw, th_), interpolation=cv2.INTER_AREA)
    y0 = 112; pan[y0:y0 + th_, 10:10 + tw] = td
    pput(pan, "top-down (rectified) view, flow ->", (12, y0 + th_ + 14), 0.38, COL["dim"])
    # speed chart, last 20 s
    y1 = y0 + th_ + 24; ch = 100
    cv2.rectangle(pan, (10, y1), (10 + tw, y1 + ch), (55, 52, 50), 1)
    vmax = 320.0
    for gv in (100, 200, 300):
        yy = int(y1 + ch - gv / vmax * ch); cv2.line(pan, (10, yy), (10 + tw, yy), (55, 52, 50), 1)
        pput(pan, str(gv), (12, yy - 2), 0.3, COL["dim"])
    if len(speed_hist) > 1:
        hs = list(speed_hist)
        pts = [(10 + int(tw * (i / (speed_hist.maxlen - 1))), int(y1 + ch - np.clip(v, 0, vmax) / vmax * ch))
               for i, v in enumerate(hs)]
        cv2.polylines(pan, [np.int32(pts)], False, COL["acc"], 1, cv2.LINE_AA)
    pput(pan, "belt speed mm/s (last 20 s)", (240, y1 - 4), 0.35, COL["dim"])
    # recent objects
    y2 = y1 + ch + 18
    pput(pan, "LAST COUNTED      speed      vs belt    time", (12, y2), 0.4, COL["dim"])
    for k, e in enumerate(reversed(trk.events[-4:])):
        slip = (e["speed_mm_s"] / e["belt_mm_s"] - 1) * 100 if e["belt_mm_s"] > 20 else 0
        c = COL["warn"] if abs(slip) > 10 else COL["txt"]
        pput(pan, f"#{e['n']:<3d} id{e['id']:<3d} {e['speed_mm_s']:5.0f} mm/s   {slip:+4.0f}%   {e['t']:5.1f}s",
            (12, y2 + 18 + 16 * k), 0.4, c)
    pput(pan, light, (12, H - 10), 0.4, COL["warn"] if "CHANGE" in light else COL["dim"])
    return np.hstack([cam, pan])


# ----------------------------------------------------------------------------- main loop
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="video file, camera index, or RTSP url")
    ap.add_argument("--calib", required=True)
    ap.add_argument("--out", default="run")
    ap.add_argument("--display", action="store_true", help="show a live window (q to quit)")
    ap.add_argument("--realtime", action="store_true", help="pace a video file at its native fps")
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    calib = json.load(open(args.calib))
    geo = BeltGeometry(calib)
    seg, belt, trk, light = Segmenter(geo), BeltSpeed(geo), Tracker(geo), LightMonitor()

    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {args.source}")
    is_file = isinstance(src, str) and os.path.exists(src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    speed_hist = collections.deque(maxlen=int(20 * fps))

    writer = None
    fcsv = open(os.path.join(args.out, "frames.csv"), "w", newline=""); wf = csv.writer(fcsv)
    wf.writerow(["frame", "t", "belt_mm_s", "state", "count", "n_tracks", "proc_ms"])
    tcsv = open(os.path.join(args.out, "tracks.csv"), "w", newline=""); wt = csv.writer(tcsv)
    wt.writerow(["frame", "t", "id", "x_mm", "y_mm", "speed_mm_s", "measured", "coasting", "len_mm"])

    f, t_prev, t0_wall = 0, None, time.monotonic()
    proc_ms_hist = collections.deque(maxlen=50)
    while True:
        ok, frame = cap.read()
        if not ok: break
        t = f / fps if is_file else time.monotonic() - t0_wall
        dt = 0.0 if t_prev is None else t - t_prev
        tic = time.perf_counter()

        rect = geo.rectify(frame)
        regions, fg, Ln, level = seg.segment(rect)
        v_belt = belt.update(rect, fg, t)
        dets = make_detections(regions, geo)
        trk.step(dets, t, dt, v_belt)
        state = belt.state(fps)
        lmsg = light.update(level, t)

        proc_ms = (time.perf_counter() - tic) * 1000; proc_ms_hist.append(proc_ms)
        speed_hist.append(v_belt)
        wf.writerow([f, round(t, 3), round(v_belt, 1), state, trk.count, len(trk.tracks), round(proc_ms, 2)])
        for tr in trk.tracks:
            if tr.confirmed:
                wt.writerow([f, round(t, 3), tr.id, round(tr.x, 1), round(tr.y, 1), round(tr.v, 1),
                             int(tr.v_meas), int(tr.coasting), round(tr.length, 1)])

        if not args.no_video or args.display:
            vis = draw(frame, rect, fg, geo, trk, v_belt, state, t, 1000 / np.mean(proc_ms_hist), lmsg, speed_hist)
            if not args.no_video:
                if writer is None:
                    writer = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
                        "-pix_fmt", "bgr24", "-s", f"{vis.shape[1]}x{vis.shape[0]}", "-r", str(fps), "-i", "-",
                        "-c:v", "libx264", "-preset", "medium", "-crf", "22", "-pix_fmt", "yuv420p",
                        os.path.join(args.out, "monitor_output.mp4")], stdin=subprocess.PIPE)
                writer.stdin.write(vis.tobytes())
            if args.display:
                cv2.imshow("conveyor monitor", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"): break
        if args.realtime and is_file:
            lag = (time.monotonic() - t0_wall) - t
            if lag < 0: time.sleep(-lag)
        t_prev = t; f += 1

    if writer: writer.stdin.close(); writer.wait()
    fcsv.close(); tcsv.close()
    with open(os.path.join(args.out, "count_events.csv"), "w", newline="") as fe:
        w = csv.DictWriter(fe, fieldnames=["n", "t", "id", "speed_mm_s", "belt_mm_s", "coasting"])
        w.writeheader(); w.writerows(trk.events)
    pm = np.array(proc_ms_hist)
    print(f"frames {f}  count {trk.count}  mean processing {pm.mean():.1f} ms/frame (vision only) "
          f"-> {1000 / pm.mean():.0f} fps capacity")


if __name__ == "__main__":
    main()
