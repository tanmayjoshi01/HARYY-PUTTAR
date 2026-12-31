"""Watch the webcam, draw a dark wand in your hand, and cast AVADA KEDAVRA."""
import argparse
from collections import deque
from dataclasses import dataclass
from pathlib import Path
import random
import sys
import time
import urllib.request

import cv2
import numpy as np
import sounddevice as sd
import soundfile as sf

from dabs import DabDetector, ELBOW, SHOULDER, WRIST

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_full/float16/1/pose_landmarker_full.task")
FOLDER = Path(__file__).resolve().parent
SOUND_FILE = FOLDER / "sounds" / "avada-kedavra-warning.mp3"
WINDOW = "Avada Kedavra"

# Colours are (blue, green, red), as OpenCV expects.
CURSE_GREEN = (50, 255, 40)
ACID_GREEN = (110, 255, 130)
EMERALD = (55, 200, 15)
TOXIC_LIME = (30, 255, 140)
DARK_GREEN = (25, 130, 10)
CORE_WHITE = (225, 255, 225)
WHITE, GREY, DARK = (240, 255, 240), (140, 165, 140), (14, 22, 14)

WAND_DARK = (18, 22, 18)
WAND_WOOD = (32, 42, 34)
WAND_LIGHT = (70, 95, 72)
WAND_RING = (120, 220, 120)

HAND_COLOR = {"Left": EMERALD, "Right": ACID_GREEN}
HAND_POINTS = {"Left": (15, 17, 19, 21), "Right": (16, 18, 20, 22)}   # wrist, pinky, index, thumb
INDEX_TIP = {"Left": 19, "Right": 20}
PINKY_TIP = {"Left": 17, "Right": 18}
SPELL_COLORS = (CURSE_GREEN, ACID_GREEN, EMERALD, TOXIC_LIME)
POP_LIFE = 1.4
HAND_MODES = ("right", "left", "both")


# ---------- Model ----------

def download_model():
    """Download Google's pose model straight into memory. Nothing is saved to disk."""
    print("Downloading the pose model ...", flush=True)
    with urllib.request.urlopen(MODEL_URL, timeout=30) as response:
        return response.read()


def create_landmarker(model):
    import mediapipe as mp
    vision = mp.tasks.vision
    options = vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=model),
        running_mode=vision.RunningMode.VIDEO)
    return vision.PoseLandmarker.create_from_options(options)


# ---------- Sound ----------

def load_sound():
    """Preload the Avada Kedavra audio clip into memory for instant playback."""
    if not SOUND_FILE.exists():
        print(f"Warning: audio file not found at {SOUND_FILE}", file=sys.stderr)
        return None
    try:
        data, samplerate = sf.read(str(SOUND_FILE), dtype="float32")
        print(f"Loaded audio: {SOUND_FILE.name}", flush=True)
        return (data, samplerate)
    except Exception as err:
        print(f"Could not load {SOUND_FILE}: {err}", file=sys.stderr)
        return None


SPELL_CLIP = load_sound()


def play_spell():
    """Play the Avada Kedavra clip without blocking the webcam feed."""
    if SPELL_CLIP is not None:
        data, samplerate = SPELL_CLIP
        try:
            sd.play(data, samplerate)
        except Exception as err:
            print(f"Audio error: {err}", file=sys.stderr)


# ---------- Wand & Killing Curse VFX ----------

@dataclass
class Spark:
    x: float
    y: float
    vx: float
    vy: float
    size: float
    color: tuple
    born: float
    life: float


@dataclass
class ShockRing:
    x: float
    y: float
    born: float
    life: float = 0.55
    max_radius: float = 185.0


@dataclass
class LightningBolt:
    segments: list
    born: float
    life: float = 0.38


def add_glow_circle(frame, center, radius, color, strength=1.0):
    """Fast additive radial glow on a small ROI."""
    cx, cy = int(round(center[0])), int(round(center[1]))
    r = max(4, int(round(radius)))
    pad = int(r * 1.8) + 8
    x0, y0 = max(0, cx - pad), max(0, cy - pad)
    x1, y1 = min(frame.shape[1], cx + pad), min(frame.shape[0], cy + pad)
    if x1 <= x0 or y1 <= y0:
        return
    layer = np.zeros((y1 - y0, x1 - x0, 3), dtype=np.uint8)
    local = (cx - x0, cy - y0)
    scaled = tuple(min(255, int(c * strength)) for c in color)
    cv2.circle(layer, local, r, scaled, -1, cv2.LINE_AA)
    sigma = max(2.0, r * 0.65)
    layer = cv2.GaussianBlur(layer, (0, 0), sigma)
    frame[y0:y1, x0:x1] = cv2.add(frame[y0:y1, x0:x1], layer)


def compute_wand(hands, visibility, side, shoulder_width):
    """Compute (base, grip, tip, direction) for the wand held in `side` hand."""
    if visibility[WRIST[side]] < 0.45:
        return None
    wrist = hands[WRIST[side]].astype(float)

    forearm_dir = None
    if visibility[ELBOW[side]] >= 0.35:
        forearm = wrist - hands[ELBOW[side]].astype(float)
        forearm_len = np.linalg.norm(forearm)
        if forearm_len > 1e-3:
            forearm_dir = forearm / forearm_len

    hand_dir = None
    grip = wrist
    idx_id, pnk_id = INDEX_TIP[side], PINKY_TIP[side]
    if visibility[idx_id] >= 0.35 and visibility[pnk_id] >= 0.35:
        knuckle = 0.65 * hands[idx_id].astype(float) + 0.35 * hands[pnk_id].astype(float)
        hand_vec = knuckle - wrist
        hand_len = np.linalg.norm(hand_vec)
        if hand_len > 4.0:
            hand_dir = hand_vec / hand_len
            grip = wrist + 0.5 * hand_vec

    if hand_dir is not None and forearm_dir is not None:
        blended = 0.65 * hand_dir + 0.35 * forearm_dir
        norm = np.linalg.norm(blended)
        direction = blended / norm if norm > 1e-3 else forearm_dir
    elif hand_dir is not None:
        direction = hand_dir
    elif forearm_dir is not None:
        direction = forearm_dir
    else:
        direction = np.array([0.0, -1.0])

    wand_len = float(np.clip(0.95 * shoulder_width, 95.0, 260.0))
    base = grip - 0.20 * wand_len * direction
    tip = grip + wand_len * direction
    return base, grip, tip, direction


def draw_wand(frame, base, grip, tip, direction, intensity=0.4):
    """Render a dark carved wand with a crackling emerald-green curse at the tip."""
    perp = np.array([-direction[1], direction[0]])
    handle_end = grip + 0.22 * (tip - grip)

    poly_shaft = np.array([
        grip + perp * 4.5,
        grip - perp * 4.5,
        tip - perp * 1.8,
        tip + perp * 1.8,
    ], dtype=np.int32)
    cv2.fillConvexPoly(frame, poly_shaft, WAND_WOOD, cv2.LINE_AA)
    cv2.polylines(frame, [poly_shaft], True, WAND_DARK, 1, cv2.LINE_AA)

    cv2.line(
        frame,
        tuple((grip + perp * 1.5).astype(int)),
        tuple((tip + perp * 0.6).astype(int)),
        WAND_LIGHT, 1, cv2.LINE_AA,
    )

    poly_handle = np.array([
        base + perp * 6.5,
        base - perp * 6.5,
        handle_end - perp * 5.2,
        handle_end + perp * 5.2,
    ], dtype=np.int32)
    cv2.fillConvexPoly(frame, poly_handle, WAND_DARK, cv2.LINE_AA)
    cv2.line(
        frame,
        tuple((handle_end + perp * 5.5).astype(int)),
        tuple((handle_end - perp * 5.5).astype(int)),
        WAND_RING, 2, cv2.LINE_AA,
    )

    glow_r = 10 + 28 * intensity
    add_glow_circle(frame, tip, glow_r * 1.7, DARK_GREEN, 0.55 + 0.45 * intensity)
    add_glow_circle(frame, tip, glow_r, CURSE_GREEN, 0.65 + 0.45 * intensity)
    add_glow_circle(frame, tip, max(3, glow_r * 0.35), CORE_WHITE, 0.90)


def make_lightning_bolt(origin, direction, now, length=360.0):
    """Build a jagged green lightning bolt with forks shooting out of the wand tip."""
    d = np.asarray(direction, dtype=float)
    norm = np.linalg.norm(d)
    d = d / norm if norm > 1e-3 else np.array([0.0, -1.0])
    perp = np.array([-d[1], d[0]])

    steps = 9
    main = [np.asarray(origin, dtype=float)]
    for i in range(1, steps + 1):
        t = i / steps
        jitter = random.uniform(-28, 28) * (0.4 + 0.8 * t)
        pt = origin + d * (length * t) + perp * jitter
        main.append(pt)

    segments = [np.array(main, dtype=np.int32)]

    for _ in range(2):
        idx = random.randint(2, steps - 3)
        start = main[idx]
        angle = random.choice([-1, 1]) * random.uniform(0.35, 0.85)
        c, s = np.cos(angle), np.sin(angle)
        fork_dir = np.array([d[0] * c - d[1] * s, d[0] * s + d[1] * c])
        fork_perp = np.array([-fork_dir[1], fork_dir[0]])
        fork = [start]
        fork_len = length * random.uniform(0.25, 0.42)
        for j in range(1, 5):
            ft = j / 4
            fork.append(start + fork_dir * (fork_len * ft) + fork_perp * random.uniform(-14, 14))
        segments.append(np.array(fork, dtype=np.int32))

    return LightningBolt(segments, now)


def spawn_sparks(sparks, origin, direction, count, now, burst=False):
    """Emit crackling green sparks from the wand tip."""
    for _ in range(count):
        if burst:
            angle = random.uniform(0, 2 * np.pi)
            spd = random.uniform(90, 360)
            vx = np.cos(angle) * spd + direction[0] * 180
            vy = np.sin(angle) * spd + direction[1] * 180
            life = random.uniform(0.40, 0.90)
            size = random.uniform(2.5, 6.0)
        else:
            vx = random.uniform(-50, 50) - direction[0] * 25
            vy = random.uniform(-65, 25) - direction[1] * 25
            life = random.uniform(0.20, 0.50)
            size = random.uniform(1.5, 3.8)
        sparks.append(Spark(
            float(origin[0]), float(origin[1]),
            float(vx), float(vy),
            size, random.choice(SPELL_COLORS), now, life,
        ))


def draw_magic_effects(frame, trails, sparks, rings, bolts, now, dt):
    """Draw wand trails, lightning bolts, sparks, and curse shockwaves."""
    for trail in trails.values():
        pts = [(p, t) for p, t in trail if now - t < 0.35]
        for i in range(1, len(pts)):
            p0, _ = pts[i - 1]
            p1, t1 = pts[i]
            fade = max(0.0, 1.0 - (now - t1) / 0.35)
            thick = max(1, int(round(8 * fade)))
            x0, y0 = max(0, int(min(p0[0], p1[0])) - 14), max(0, int(min(p0[1], p1[1])) - 14)
            x1 = min(frame.shape[1], int(max(p0[0], p1[0])) + 14)
            y1 = min(frame.shape[0], int(max(p0[1], p1[1])) + 14)
            if x1 <= x0 or y1 <= y0:
                continue
            layer = np.zeros((y1 - y0, x1 - x0, 3), dtype=np.uint8)
            a = (int(p0[0]) - x0, int(p0[1]) - y0)
            b = (int(p1[0]) - x0, int(p1[1]) - y0)
            col = tuple(int(c * fade * 0.8) for c in CURSE_GREEN)
            cv2.line(layer, a, b, col, thick + 3, cv2.LINE_AA)
            cv2.line(layer, a, b, tuple(int(c * fade) for c in CORE_WHITE), max(1, thick // 2), cv2.LINE_AA)
            frame[y0:y1, x0:x1] = cv2.add(frame[y0:y1, x0:x1], layer)

    alive_bolts = []
    for bolt in bolts:
        age = now - bolt.born
        if age >= bolt.life:
            continue
        fade = (1.0 - age / bolt.life) ** 0.7
        all_pts = np.vstack(bolt.segments)
        pad = 26
        x0 = max(0, int(all_pts[:, 0].min()) - pad)
        y0 = max(0, int(all_pts[:, 1].min()) - pad)
        x1 = min(frame.shape[1], int(all_pts[:, 0].max()) + pad)
        y1 = min(frame.shape[0], int(all_pts[:, 1].max()) + pad)
        if x1 > x0 and y1 > y0:
            layer = np.zeros((y1 - y0, x1 - x0, 3), dtype=np.uint8)
            glow_col = tuple(int(c * fade) for c in CURSE_GREEN)
            core_col = tuple(int(c * fade) for c in CORE_WHITE)
            for idx, seg in enumerate(bolt.segments):
                shifted = seg - np.array([x0, y0])
                outer_w = 10 if idx == 0 else 6
                cv2.polylines(layer, [shifted], False, glow_col, outer_w, cv2.LINE_AA)
            layer = cv2.GaussianBlur(layer, (0, 0), 5)
            for idx, seg in enumerate(bolt.segments):
                shifted = seg - np.array([x0, y0])
                inner_w = 3 if idx == 0 else 2
                cv2.polylines(layer, [shifted], False, core_col, inner_w, cv2.LINE_AA)
            frame[y0:y1, x0:x1] = cv2.add(frame[y0:y1, x0:x1], layer)
        alive_bolts.append(bolt)

    alive_rings = []
    for ring in rings:
        age = now - ring.born
        if age >= ring.life:
            continue
        progress = age / ring.life
        radius = int(16 + ring.max_radius * (1 - (1 - progress) ** 2))
        fade = (1.0 - progress) ** 1.4
        pad = radius + 16
        x0, y0 = max(0, int(ring.x) - pad), max(0, int(ring.y) - pad)
        x1, y1 = min(frame.shape[1], int(ring.x) + pad), min(frame.shape[0], int(ring.y) + pad)
        if x1 > x0 and y1 > y0:
            layer = np.zeros((y1 - y0, x1 - x0, 3), dtype=np.uint8)
            center = (int(ring.x) - x0, int(ring.y) - y0)
            cv2.circle(layer, center, radius, tuple(int(c * fade * 0.95) for c in CURSE_GREEN), 6, cv2.LINE_AA)
            cv2.circle(layer, center, radius, tuple(int(c * fade) for c in CORE_WHITE), 2, cv2.LINE_AA)
            layer = cv2.GaussianBlur(layer, (0, 0), 3)
            frame[y0:y1, x0:x1] = cv2.add(frame[y0:y1, x0:x1], layer)
        alive_rings.append(ring)

    alive_sparks = []
    for s in sparks:
        age = now - s.born
        if age >= s.life:
            continue
        s.x += s.vx * dt
        s.y += s.vy * dt
        s.vx *= 0.93
        s.vy = s.vy * 0.93 - 12 * dt
        fade = 1.0 - age / s.life
        cx, cy = int(s.x), int(s.y)
        r = max(1, int(round(s.size * fade)))
        if 0 <= cx < frame.shape[1] and 0 <= cy < frame.shape[0]:
            add_glow_circle(frame, (cx, cy), r * 2.2, s.color, fade * 0.8)
            cv2.circle(frame, (cx, cy), max(1, r // 2), CORE_WHITE, -1, cv2.LINE_AA)
        alive_sparks.append(s)

    return alive_sparks, alive_rings, alive_bolts


# ---------- HUD & Pop Drawing ----------

def label(frame, text, x, y, color=CURSE_GREEN, scale=0.52):
    """Text on a dark box with a coloured edge."""
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    w, h = tw + 24, th + baseline + 20
    x = int(np.clip(x, 0, frame.shape[1] - w))
    y = int(np.clip(y, 0, frame.shape[0] - h))
    box = frame[y:y + h, x:x + w]
    box[:] = box * 0.18 + np.array(DARK) * 0.82
    cv2.rectangle(frame, (x, y), (x + 2, y + h - 1), color, -1)
    cv2.putText(frame, text, (x + 12, y + th + 9), cv2.FONT_HERSHEY_SIMPLEX, scale, WHITE, 1, cv2.LINE_AA)


def draw_hands(frame, xy, visibility, wand_sides, active_side=None):
    """Corner brackets around ONLY the wand hand(s)."""
    height, width = frame.shape[:2]
    shoulder_width = np.linalg.norm(xy[SHOULDER["Left"]] - xy[SHOULDER["Right"]])
    for side in wand_sides:
        ids = HAND_POINTS[side]
        if visibility[ids[0]] < 0.45:
            continue
        points = xy[list(ids)].astype(float)
        wrist, fingers = points[0], points[1:].mean(axis=0)
        center = wrist + 0.9 * (fingers - wrist)
        half = max(1.4 * np.linalg.norm(points - center, axis=1).max(), 0.22 * shoulder_width, 28)
        x0, y0 = np.maximum(center - half, 0).astype(int)
        x1, y1 = np.minimum(center + half, (width - 1, height - 1)).astype(int)
        if x1 <= x0 or y1 <= y0:
            continue
        color = CURSE_GREEN if side == active_side else HAND_COLOR[side]
        for x, y, dx, dy in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
            cv2.line(frame, (x, y), (x + 14 * dx, y), color, 2, cv2.LINE_AA)
            cv2.line(frame, (x, y), (x, y + 14 * dy), color, 2, cv2.LINE_AA)


def draw_speed_meter(frame, speed, threshold, x, y, w=240, h=14):
    """Bar showing wand speed. The white tick in the middle is the speed needed to cast."""
    fill = int(w * min(speed / (2 * threshold), 1))
    cv2.rectangle(frame, (x, y), (x + w, y + h), DARK, -1)
    cv2.rectangle(frame, (x, y), (x + fill, y + h), CURSE_GREEN if speed >= threshold else EMERALD, -1)
    cv2.line(frame, (x + w // 2, y - 4), (x + w // 2, y + h + 4), WHITE, 2)


@dataclass
class Pop:
    """One AVADA KEDAVRA! cast on screen."""
    x: float
    y: float
    angle: float
    size: float
    color: tuple
    born: float


def make_pop(count, origin, width, height, now, others=(), rng=random):
    """A new spell pop near the wand tip, away from existing ones."""
    if origin is None:
        origin = (rng.uniform(0.3, 0.7) * width, rng.uniform(0.3, 0.55) * height)
    taken = [(p.x, p.y - 50 * (now - p.born)) for p in others]

    def space_around(spot):
        return min((np.hypot((spot[0] - x) / 2.5, spot[1] - y) for x, y in taken), default=1e9)

    spots = [(np.clip(origin[0] + rng.uniform(-180, 180), 0.2 * width, 0.8 * width),
              np.clip(origin[1] - 30 + rng.uniform(-100, 100), 0.2 * height, 0.8 * height))
             for _ in range(20)]
    x, y = max(spots, key=space_around)
    return Pop(float(x), float(y), rng.uniform(-10, 10), rng.uniform(0.95, 1.35),
               SPELL_COLORS[count % len(SPELL_COLORS)], now)


def draw_pop(frame, pop, now):
    """Draw a glowing green two-line AVADA KEDAVRA! that floats up and fades."""
    age = now - pop.born
    if age >= POP_LIFE:
        return False
    size = pop.size * (1 + 0.45 * max(0, 1 - age / 0.14))
    opacity = min(1, (POP_LIFE - age) / 0.45)
    thick = max(2, round(2.5 * size))

    lines = ("AVADA", "KEDAVRA!")
    metrics = [cv2.getTextSize(line, cv2.FONT_HERSHEY_DUPLEX, size, thick) for line in lines]
    max_tw = max(m[0][0] for m in metrics)
    line_h = max(m[0][1] for m in metrics)
    baseline = max(m[1] for m in metrics)
    gap = int(line_h * 0.45)
    pad = thick + 24

    w = max_tw + 2 * pad
    h = 2 * line_h + gap + baseline + 2 * pad
    word = np.zeros((h, w, 3), np.uint8)
    mask = np.zeros((h, w), np.uint8)

    positions = []
    y = pad + line_h
    for (tw, _), _ in metrics:
        positions.append(((w - tw) // 2, y))
        y += line_h + gap

    for line, pos in zip(lines, positions):
        cv2.putText(word, line, pos, cv2.FONT_HERSHEY_DUPLEX, size, pop.color, thick + 8, cv2.LINE_AA)
        cv2.putText(mask, line, pos, cv2.FONT_HERSHEY_DUPLEX, size, 230, thick + 8, cv2.LINE_AA)
    word = cv2.GaussianBlur(word, (0, 0), 7)
    mask = cv2.GaussianBlur(mask, (0, 0), 7)

    for line, pos in zip(lines, positions):
        cv2.putText(word, line, pos, cv2.FONT_HERSHEY_DUPLEX, size, CORE_WHITE, thick, cv2.LINE_AA)
        cv2.putText(mask, line, pos, cv2.FONT_HERSHEY_DUPLEX, size, 255, thick, cv2.LINE_AA)

    square = int(np.hypot(w, h)) + 2
    tilt = cv2.getRotationMatrix2D((w / 2, h / 2), pop.angle, 1)
    tilt[:, 2] += ((square - w) / 2, (square - h) / 2)
    word = cv2.warpAffine(word, tilt, (square, square))
    mask = cv2.warpAffine(mask, tilt, (square, square))

    left, top = int(pop.x) - square // 2, int(pop.y - 50 * age) - square // 2
    x0, y0 = max(0, left), max(0, top)
    x1, y1 = min(frame.shape[1], left + square), min(frame.shape[0], top + square)
    if x1 > x0 and y1 > y0:
        inside = (slice(y0 - top, y1 - top), slice(x0 - left, x1 - left))
        weight = (mask[inside][..., None] / 255.0) * opacity
        area = frame[y0:y1, x0:x1]
        area[:] = area * (1 - weight) + word[inside] * weight
    return True


def sides_for_mode(mode):
    if mode == "both":
        return ("Left", "Right")
    return (mode.capitalize(),)


def describe(event):
    what = "CURSE" if event.kind == "cast" else "FLICK"
    return f"{event.side.upper()} {what}  /  {event.speed:.1f} SHOULDERS/S"


# ---------- App ----------

def run(argv=None):
    parser = argparse.ArgumentParser(description="Cast AVADA KEDAVRA with a live virtual wand")
    parser.add_argument("--camera", type=int, default=0, help="which camera to use")
    parser.add_argument("--hand", choices=HAND_MODES, default="right",
                        help="which hand holds the wand (press H in-app to switch)")
    parser.add_argument("--min-speed", type=float, default=2.6,
                        help="wrist speed for a full-power curse")
    parser.add_argument("--half-min-speed", type=float, default=1.8,
                        help="minimum wrist speed to cast a spell")
    parser.add_argument("--debug", action="store_true", help="show wand distance/speed numbers")
    args = parser.parse_args(argv)

    camera = None
    try:
        import mediapipe as mp
        with create_landmarker(download_model()) as landmarker:
            camera = cv2.VideoCapture(args.camera)
            if not camera.isOpened():
                raise RuntimeError(f"Can't open camera {args.camera}.")
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(WINDOW, 1280, 720)

            detector = DabDetector(args.min_speed, args.half_min_speed)
            hand_mode = args.hand
            casts = 0
            best = 0.0
            pops = []
            sparks = []
            rings = []
            bolts = []
            trails = {"Left": deque(maxlen=16), "Right": deque(maxlen=16)}
            cast_flash_until = 0.0
            last_ms = 0
            fps, previous = 0.0, time.perf_counter()
            print(f"Wand locked to {hand_mode.upper()} hand. Flick/slash to cast AVADA KEDAVRA! Press H to switch hand, Q to quit.")

            while True:
                ok, picture = camera.read()
                if not ok:
                    raise RuntimeError(f"Lost camera {args.camera}.")
                now = time.perf_counter()
                dt = min(max(now - previous, 1e-4), 0.1)
                height, width = picture.shape[:2]

                rgb = cv2.cvtColor(picture, cv2.COLOR_BGR2RGB)
                last_ms = max(last_ms + 1, int(now * 1000))
                result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), last_ms)

                frame = cv2.flip(picture, 1)
                wand_sides = sides_for_mode(hand_mode)
                hands = None
                visibility = None
                wands = {}

                if result.pose_landmarks:
                    body = result.pose_landmarks[0]
                    position = np.array([(p.x, p.y) for p in body])
                    visibility = np.array([p.visibility for p in body])
                    event = detector.update(position * (width, height), visibility, now, allowed_sides=wand_sides)
                    hands = np.column_stack(((1 - position[:, 0]) * (width - 1),
                                             position[:, 1] * (height - 1))).round().astype(int)
                    shoulder_width = float(np.linalg.norm(hands[SHOULDER["Left"]] - hands[SHOULDER["Right"]]))

                    draw_hands(frame, hands, visibility, wand_sides, detector.pose_side)

                    speed_boost = min(1.0, detector.speed / max(args.half_min_speed, 0.5))
                    flash_boost = 1.0 if now < cast_flash_until else 0.0
                    for side in wand_sides:
                        geom = compute_wand(hands, visibility, side, shoulder_width)
                        if geom is not None:
                            base, grip, tip, direction = geom
                            wands[side] = geom
                            trails[side].append((tip.copy(), now))
                            intensity = min(1.0, 0.25 + 0.55 * speed_boost + 0.65 * flash_boost)
                            draw_wand(frame, base, grip, tip, direction, intensity)
                            if detector.speed > 0.7 or flash_boost > 0:
                                spawn_sparks(sparks, tip, direction, 2 if flash_boost else 1, now, burst=False)
                else:
                    event = detector.update(None, None, now, allowed_sides=wand_sides)

                if event:
                    print("AVADA KEDAVRA! " + describe(event).lower())
                    casts += 1
                    best = max(best, event.speed)
                    cast_flash_until = now + 0.60
                    play_spell()

                    origin = None
                    burst_dir = np.array([0.0, -1.0])
                    if event.side in wands:
                        _, _, origin, burst_dir = wands[event.side]
                    elif hands is not None and visibility is not None and visibility[WRIST[event.side]] >= 0.45:
                        origin = hands[WRIST[event.side]].astype(float)

                    power = min(1.4, max(0.75, event.speed / max(args.min_speed, 0.5)))
                    if origin is not None:
                        spawn_sparks(sparks, origin, burst_dir, int(26 * power), now, burst=True)
                        rings.append(ShockRing(float(origin[0]), float(origin[1]), now, max_radius=170.0 * power))
                        bolts.append(make_lightning_bolt(origin, burst_dir, now, length=340.0 * power))
                    pops.append(make_pop(casts, origin, width, height, now, pops))

                if now < cast_flash_until:
                    flash_alpha = max(0.0, (cast_flash_until - now) / 0.60) * 0.22
                    tint = np.full_like(frame, CURSE_GREEN)
                    cv2.addWeighted(tint, flash_alpha, frame, 1.0, 0, dst=frame)

                sparks, rings, bolts = draw_magic_effects(frame, trails, sparks, rings, bolts, now, dt)
                pops = [pop for pop in pops if draw_pop(frame, pop, now)]

                frame_time = time.perf_counter() - previous
                previous += frame_time
                fps = 0.9 * fps + 0.1 / max(frame_time, 1e-6) if fps else 1 / max(frame_time, 1e-6)
                status = "NO TARGET" if not result.pose_landmarks else f"WAND: {hand_mode.upper()}"
                label(frame, "AVADA KEDAVRA", 20, 20)
                label(frame, f"{fps:04.1f} FPS", width - 146, 20, scale=0.48)
                label(frame, f"CASTS {casts:02d}  /  BEST {best:.1f} SHOULDERS/S",
                      20, 70, ACID_GREEN, scale=0.48)
                label(frame, "WAND SPEED", 20, height - 110, scale=0.44)
                draw_speed_meter(frame, detector.speed, args.half_min_speed, 30, height - 66)
                label(frame, f"{status}  /  H SWITCH HAND  /  Q EXIT", 290, height - 80, scale=0.44)
                if args.debug and detector.sweep_info:
                    side, distance, speed = detector.sweep_info
                    label(frame, f"WAND {side.upper()}  /  TRAVEL {distance:.2f} OF {detector.cast_travel:.2f}"
                                 f"  /  SPEED {speed:.1f} OF {detector.half_min_speed:.1f}",
                          width - 560, 70, GREY, scale=0.44)

                cv2.imshow(WINDOW, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("h"), ord("H")):
                    hand_mode = HAND_MODES[(HAND_MODES.index(hand_mode) + 1) % len(HAND_MODES)]
                    trails["Left"].clear()
                    trails["Right"].clear()
                    detector.reset()
                    print(f"Switched wand to {hand_mode.upper()} hand.")
                elif key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    return 0
    except KeyboardInterrupt:
        return 0
    except Exception as error:
        print(f"Avada Kedavra: {error}", file=sys.stderr)
        return 1
    finally:
        if camera is not None:
            camera.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(run())