"""Recognise deliberate wand flicks/slashes from the active wand hand only.

Points are MediaPipe Pose landmarks in camera pixels. Distances are measured in
shoulder widths, so it works at any distance from the camera.
"""
from dataclasses import dataclass

import numpy as np

NOSE = 0
SHOULDER = {"Left": 11, "Right": 12}
ELBOW = {"Left": 13, "Right": 14}
WRIST = {"Left": 15, "Right": 16}
OTHER_SIDE = {"Left": "Right", "Right": "Left"}


def wrist_visible(side, visibility):
    """Require solid tracking confidence so guessing/occluded wrists don't jitter."""
    if visibility is None:
        return True
    return visibility[WRIST[side]] >= 0.65


@dataclass
class Body:
    middle: np.ndarray       # point between the shoulders
    width: float             # shoulder width in pixels
    left: np.ndarray         # unit direction toward the person's left
    up: np.ndarray           # unit direction toward the person's head


def find_body(points, visibility=None):
    """Measure the shoulders for scale normalization."""
    if visibility is not None and min(visibility[SHOULDER["Left"]], visibility[SHOULDER["Right"]]) < 0.5:
        return None
    left_shoulder, right_shoulder = points[SHOULDER["Left"]], points[SHOULDER["Right"]]
    width = float(np.linalg.norm(left_shoulder - right_shoulder))
    if width < 20.0:
        return None
    middle = (left_shoulder + right_shoulder) / 2
    left = (left_shoulder - right_shoulder) / width
    up = np.array([left[1], -left[0]])
    nose_seen = visibility is None or visibility[NOSE] >= 0.3
    if nose_seen:
        if np.dot(points[NOSE] - middle, up) < 0:
            up = -up
    elif up[1] > 0:
        up = -up
    return Body(middle, width, left, up)


@dataclass
class DabEvent:
    kind: str       # "cast" (strong cast) or "flick" (quick wand flick)
    side: str       # which wand hand cast the spell
    speed: float    # flick speed, in shoulder widths per second
    time: float


@dataclass
class Sample:
    time: float
    wrists: np.ndarray      # (2, 2) smoothed wrists relative to shoulders, in shoulder widths
    visible: np.ndarray     # (2,) bool mask for [Left, Right]


def wrist_velocities(samples):
    """Per-wrist 2D velocities across two frames, zeroed when a wrist isn't visible."""
    result = []
    for i in range(1, len(samples)):
        a, b = samples[max(0, i - 2)], samples[i]
        dt = b.time - a.time
        if dt > 1e-4:
            mask = (a.visible & b.visible)[:, None]
            vel = np.where(mask, (b.wrists - a.wrists) / dt, 0.0)
            result.append(vel)
    return result


class DabDetector:
    """Tracks ONLY the allowed wand hand(s) and ignores stillness/landmark jitter."""
    history_seconds = 0.40   # movement buffer
    cast_window = 0.26       # flick/slash must happen within this time
    min_flick_time = 0.07    # ignore 1-frame spikes shorter than 70 ms
    cast_travel = 0.45       # minimum net distance traveled (shoulder widths)
    max_gap = 0.20           # tracking gap that resets smoothing/history
    cooldown = 0.75          # minimum time between spells
    wrist_alpha = 0.45       # EMA smoothing for wrists (lower = smoother)
    body_alpha = 0.25        # EMA smoothing for shoulder reference
    speed_deadzone = 0.30    # treat tiny jitter below this as zero speed

    def __init__(self, min_speed=2.6, half_min_speed=1.8):
        self.min_speed = min_speed            # peak speed needed for a valid cast
        self.half_min_speed = half_min_speed  # sustained average speed needed to cast
        self.reset()

    def reset(self):
        self.history = []
        self.speed = 0.0
        self.pose_side = None
        self.last_event = -1e9
        self.cast_start = -1e9
        self.ready = True
        self.sweep_info = None
        self._smooth_middle = None
        self._smooth_width = None
        self._smooth_wrists = None
        self._prev_vis = np.array([False, False], dtype=bool)
        self._last_time = -1e9

    def update(self, points, visibility, now, allowed_sides=("Right",)):
        body = None if points is None else find_body(np.asarray(points, float)[:, :2], visibility)
        if body is None:
            self.history, self.speed, self.pose_side, self.sweep_info = [], 0.0, None, None
            self._prev_vis[:] = False
            return None

        self.remember(points, body, visibility, now)
        allowed_idx = [0 if side == "Left" else 1 for side in allowed_sides]

        recent = wrist_velocities(self.history[-3:])
        if recent:
            raw_speeds = [float(np.linalg.norm(recent[-1][i])) for i in allowed_idx]
            cur_speed = max(raw_speeds)
            self.speed = 0.0 if cur_speed < self.speed_deadzone else cur_speed
        else:
            self.speed = 0.0

        # Re-arm once the wand slows down briefly after casting
        if not self.ready:
            if self.speed < 0.70 and now - self.last_event >= 0.35:
                self.ready = True
                self.cast_start = now

        # Highlight wand hand only while actively moving
        self.pose_side = None
        if self.history and recent and self.speed >= 0.8 * self.half_min_speed:
            best_idx = max(allowed_idx, key=lambda i: float(np.linalg.norm(recent[-1][i])))
            if self.history[-1].visible[best_idx]:
                self.pose_side = "Left" if best_idx == 0 else "Right"

        # Evaluate ONLY the wand hand(s) for a real flick/slash
        self.sweep_info = None
        samples = [s for s in self.history if now - s.time <= self.cast_window and s.time >= self.cast_start]
        if len(samples) < 4:
            return None

        min_peak = max(self.min_speed, 1.35 * self.half_min_speed)
        best_cast = None

        for side in allowed_sides:
            idx = 0 if side == "Left" else 1

            # Take only the latest contiguous run of clearly visible frames
            run = []
            for s in reversed(samples):
                if not s.visible[idx]:
                    break
                run.append(s)
            run.reverse()
            if len(run) < 4:
                continue

            positions = np.array([s.wrists[idx] for s in run])
            dists = np.linalg.norm(positions[-1] - positions, axis=1)
            origin = int(dists.argmax())
            distance = float(dists[origin])
            elapsed = run[-1].time - run[origin].time
            if elapsed < self.min_flick_time:
                continue

            avg_speed = distance / elapsed
            vels = wrist_velocities(run[origin:])
            peak_speed = max((float(np.linalg.norm(v[idx])) for v in vels), default=0.0)
            cur_side_speed = float(np.linalg.norm(recent[-1][idx])) if recent else 0.0

            if self.sweep_info is None or avg_speed > self.sweep_info[2]:
                self.sweep_info = (side, distance, avg_speed)

            if (
                self.ready
                and now - self.last_event >= self.cooldown
                and distance >= self.cast_travel
                and avg_speed >= self.half_min_speed
                and peak_speed >= min_peak
                and cur_side_speed >= 0.5 * self.half_min_speed
            ):
                if best_cast is None or peak_speed > best_cast[1]:
                    best_cast = (side, peak_speed)

        if best_cast is not None:
            side, peak_speed = best_cast
            self.last_event = now
            self.cast_start = now
            self.ready = False
            kind = "cast" if peak_speed >= self.min_speed * 1.25 else "flick"
            return DabEvent(kind, side, peak_speed, now)

        return None

    def remember(self, points, body, visibility, now):
        pts = np.asarray(points, float)
        if now - self._last_time > self.max_gap:
            self.history = []
            self._smooth_middle = None
            self._smooth_width = None
            self._smooth_wrists = None
            self._prev_vis[:] = False
        self._last_time = now

        # Smooth shoulder anchor so small torso/shoulder jitter doesn't move normalized wrists
        if self._smooth_middle is None:
            self._smooth_middle = body.middle.copy()
            self._smooth_width = body.width
        else:
            a = self.body_alpha
            self._smooth_middle = a * body.middle + (1.0 - a) * self._smooth_middle
            self._smooth_width = a * body.width + (1.0 - a) * self._smooth_width

        raw_wrists = (pts[[WRIST["Left"], WRIST["Right"]], :2] - self._smooth_middle) / self._smooth_width
        vis = np.array([wrist_visible("Left", visibility), wrist_visible("Right", visibility)], dtype=bool)

        if self._smooth_wrists is None:
            self._smooth_wrists = raw_wrists.copy()
        else:
            wa = self.wrist_alpha
            for idx in (0, 1):
                if vis[idx] and self._prev_vis[idx]:
                    self._smooth_wrists[idx] = wa * raw_wrists[idx] + (1.0 - wa) * self._smooth_wrists[idx]
                elif vis[idx]:
                    # Hand just entered frame; snap cleanly instead of creating a jump
                    self._smooth_wrists[idx] = raw_wrists[idx]

        self._prev_vis = vis.copy()
        self.history.append(Sample(now, self._smooth_wrists.copy(), vis))
        self.history = [s for s in self.history if now - s.time <= self.history_seconds]