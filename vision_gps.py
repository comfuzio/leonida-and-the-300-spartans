"""Fast local reflexes: minimap GPS-route tracking, steering law and stuck detection.

Runs every frame (15-30 FPS) with no network calls. All geometry is expressed as
fractions of the frame so it survives any capture resolution; tune
``MinimapConfig`` for your HUD layout/safe-zone setting.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

HsvRange = tuple[tuple[int, int, int], tuple[int, int, int]]

# Named route/pin colours (OpenCV HSV, H 0-179). Game profiles pick from these, so a new game is
# configured with names ("purple", "yellow") instead of raw numbers.
ROUTE_COLORS: dict[str, HsvRange] = {
    "teal": ((78, 120, 120), (95, 255, 255)),  # GTA VI waypoint route; Cyberpunk gig routes
    "purple": ((128, 70, 90), (165, 255, 255)),  # GTA V player-waypoint route
    "yellow": ((18, 110, 140), (36, 255, 255)),  # mission / quest routes (GTA V, VI, Cyberpunk)
}


def color_ranges(names) -> dict[str, HsvRange]:
    """HSV ranges for the named colours (unknown names are ignored)."""
    return {n: ROUTE_COLORS[n] for n in names if n in ROUTE_COLORS}


@dataclass
class MinimapConfig:
    # Minimap bounding box as fractions of the frame (x0, y0, x1, y1).
    # Measured on GTA VI (PS4, default HUD) from the cropped video area.
    roi: tuple[float, float, float, float] = (0.017, 0.758, 0.234, 0.970)
    # OpenCV HSV ranges (H 0-179). GTA VI draws the waypoint route teal/cyan;
    # purple/yellow kept for mission routes / other HUD themes.
    hsv_ranges: dict[str, HsvRange] = field(default_factory=lambda: color_ranges(("teal", "purple", "yellow")))
    # Only route pixels in this annulus (fractions of the minimap half-size) steer us:
    # the inner radius skips the player arrow, the outer limits look-ahead.
    inner_radius: float = 0.12
    outer_radius: float = 1.30  # GTA VI's minimap is wide and the arrow sits near the bottom
    # Player-arrow position inside the minimap (fractions of its box).
    center: tuple[float, float] = (0.495, 0.76)
    min_pixels: int = 25


@dataclass
class GpsReading:
    found: bool
    angle: float  # radians, 0 = straight ahead (minimap up), + = right
    error: float  # normalised steering error in [-1, 1]
    pixels: int
    roi_px: tuple[int, int, int, int]  # x0, y0, x1, y1 in frame pixels
    center_px: tuple[int, int]
    color: str | None = None
    mask: np.ndarray | None = None


class GpsTracker:
    def __init__(self, cfg: MinimapConfig | None = None) -> None:
        self.cfg = cfg or MinimapConfig()
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._weights: np.ndarray | None = None

    def _annulus_weights(self, h: int, w: int) -> np.ndarray:
        if self._weights is not None and self._weights.shape == (h, w):
            return self._weights
        cx, cy = self.cfg.center[0] * w, self.cfg.center[1] * h
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        r = np.hypot(xx - cx, yy - cy) / (0.5 * min(h, w))
        weights = ((r >= self.cfg.inner_radius) & (r <= self.cfg.outer_radius)).astype(np.float32)
        # Prefer nearer pixels slightly: they describe the next turn, not the one after.
        weights *= 1.0 / (0.35 + r)
        self._weights = weights
        return weights

    def analyze(self, frame: np.ndarray) -> GpsReading:
        fh, fw = frame.shape[:2]
        x0, y0, x1, y1 = self.cfg.roi
        rx0, ry0, rx1, ry1 = int(x0 * fw), int(y0 * fh), int(x1 * fw), int(y1 * fh)
        roi = frame[ry0:ry1, rx0:rx1]
        h, w = roi.shape[:2]
        cx, cy = int(self.cfg.center[0] * w), int(self.cfg.center[1] * h)
        center_px = (rx0 + cx, ry0 + cy)
        empty = GpsReading(False, 0.0, 0.0, 0, (rx0, ry0, rx1, ry1), center_px)
        if h < 8 or w < 8:
            return empty

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        weights = self._annulus_weights(h, w)
        # "name~1" ranges belong to "name" (a sampled colour whose hue wraps around red).
        masks: dict[str, np.ndarray] = {}
        for name, (lo, hi) in self.cfg.hsv_ranges.items():
            m = cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
            base = name.split("~")[0]
            masks[base] = m if base not in masks else cv2.bitwise_or(masks[base], m)
        best: tuple[int, str, np.ndarray] | None = None
        for name, m in masks.items():
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, self._kernel)
            n = int(np.count_nonzero(m & (weights > 0).astype(np.uint8) * 255))
            if best is None or n > best[0]:
                best = (n, name, m)
        if best is None:  # no colours configured
            return empty
        n, color, mask = best
        if n < self.cfg.min_pixels:
            return GpsReading(False, 0.0, 0.0, n, empty.roi_px, center_px, None, mask)

        wmask = (mask > 0).astype(np.float32) * weights
        total = float(wmask.sum())
        ys, xs = np.nonzero(wmask)
        wv = wmask[ys, xs]
        mx = float((xs * wv).sum() / total) - cx
        my = float((ys * wv).sum() / total) - cy
        angle = math.atan2(mx, -my)  # 0 = up, +right
        error = max(-1.0, min(1.0, angle / (math.pi / 2)))
        return GpsReading(True, angle, error, n, empty.roi_px, center_px, color, mask)


@dataclass
class CompassConfig:
    """Top-of-screen compass strip with the waypoint pin (GTA VI default HUD)."""

    enabled: bool = True  # False for games without a compass bar (GTA V, Cyberpunk 2077)
    roi: tuple[float, float, float, float] = (0.33, 0.0, 0.67, 0.11)  # search area, frame fractions
    center_x: float = 0.5  # player heading marker, frame fraction
    half_span: float = 0.15  # half the strip width, frame fraction -> error of +/-1
    hsv_ranges: dict[str, HsvRange] = field(default_factory=lambda: color_ranges(("teal", "yellow")))  # waypoint, mission
    min_area: float = 0.000012  # blob area as a fraction of the frame (~7 px at 1024x576)


@dataclass
class CompassReading:
    found: bool
    error: float  # -1 (target far left / behind-left) .. +1 (far right)
    marker_px: tuple[int, int] | None
    roi_px: tuple[int, int, int, int]
    center_x_px: int
    color: str | None = None


class CompassTracker:
    def __init__(self, cfg: CompassConfig | None = None) -> None:
        self.cfg = cfg or CompassConfig()

    def analyze(self, frame: np.ndarray) -> CompassReading:
        fh, fw = frame.shape[:2]
        x0, y0, x1, y1 = self.cfg.roi
        rx0, ry0, rx1, ry1 = int(x0 * fw), int(y0 * fh), int(x1 * fw), int(y1 * fh)
        cx = int(self.cfg.center_x * fw)
        empty = CompassReading(False, 0.0, None, (rx0, ry0, rx1, ry1), cx)
        roi = frame[ry0:ry1, rx0:rx1]
        if not self.cfg.enabled or roi.size == 0:
            return empty
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        min_area = self.cfg.min_area * fw * fh
        best: tuple[float, float, float, str] | None = None  # area, x, y, colour
        for name, (lo, hi) in self.cfg.hsv_ranges.items():
            m = cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
            n, _, stats, cents = cv2.connectedComponentsWithStats(m, connectivity=8)
            for i in range(1, n):
                area = float(stats[i, cv2.CC_STAT_AREA])
                if area >= min_area and (best is None or area > best[0]):
                    best = (area, float(cents[i][0]), float(cents[i][1]), name)
        if best is None:
            return empty
        _, mx, my, color = best
        mx_px, my_px = int(rx0 + mx), int(ry0 + my)
        err = max(-1.0, min(1.0, (mx_px - cx) / (self.cfg.half_span * fw)))
        return CompassReading(True, err, (mx_px, my_px), empty.roi_px, cx, color)


def steering_source(route: GpsReading, compass: CompassReading, prefer_compass: bool = False):
    """Pick what to steer by: the minimap route follows roads, the compass gives the straight
    bearing to the target. Driving prefers the route; on foot (or route lost) the compass."""
    first, second = (compass, route) if prefer_compass else (route, compass)
    if first.found:
        return first
    if second.found:
        return second
    return route


@dataclass
class ReflexOutput:
    steer: float
    throttle: float
    brake: float


class SteeringController:
    """PD steering with EMA smoothing; throttle backs off in sharp turns."""

    def __init__(self, kp: float = 1.4, kd: float = 0.25, smooth: float = 0.35,
                 cruise: float = 0.65, min_throttle: float = 0.25, search_throttle: float = 0.2) -> None:
        self.kp, self.kd, self.smooth = kp, kd, smooth
        self.cruise, self.min_throttle, self.search_throttle = cruise, min_throttle, search_throttle
        self._prev_err = 0.0
        self._prev_t = time.monotonic()
        self._steer = 0.0

    def reset(self) -> None:
        self._prev_err, self._steer = 0.0, 0.0
        self._prev_t = time.monotonic()

    def update(self, reading: GpsReading, speed_scale: float = 1.0) -> ReflexOutput:
        now = time.monotonic()
        dt = max(1e-3, now - self._prev_t)
        self._prev_t = now
        if not reading.found:
            # Lost the line: straighten out and coast slowly so the planner can re-assess.
            self._steer *= 0.8
            return ReflexOutput(self._steer, self.search_throttle * speed_scale, 0.0)
        err = reading.error
        d = (err - self._prev_err) / dt
        self._prev_err = err
        raw = max(-1.0, min(1.0, self.kp * err + self.kd * d * 0.05))
        self._steer += self.smooth * (raw - self._steer)
        a = abs(err)
        throttle = max(self.min_throttle, self.cruise * (1.0 - 0.7 * a)) * speed_scale
        brake = 0.35 if a > 0.85 else 0.0  # U-turn-ish: scrub speed
        return ReflexOutput(self._steer, min(1.0, throttle), brake)


class StuckDetector:
    """Flags 'stuck' when the scene barely changes for ``window_s`` while we push throttle."""

    def __init__(self, threshold: float = 2.2, window_s: float = 2.5) -> None:
        self.threshold = threshold
        self.window_s = window_s
        self._prev: np.ndarray | None = None
        self._hist: deque[tuple[float, float]] = deque()
        self.last_diff = 0.0

    def reset(self) -> None:
        self._prev = None
        self._hist.clear()

    def update(self, frame: np.ndarray, pushing: bool) -> bool:
        fh, fw = frame.shape[:2]
        # Centre band only: ignores HUD/minimap animation and the sky.
        band = frame[int(fh * 0.2): int(fh * 0.75), int(fw * 0.2): int(fw * 0.8)]
        small = cv2.resize(cv2.cvtColor(band, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA)
        small = small.astype(np.float32)
        now = time.monotonic()
        if self._prev is not None:
            self.last_diff = float(np.mean(np.abs(small - self._prev)))
            self._hist.append((now, self.last_diff if pushing else 1e9))
        self._prev = small
        while self._hist and now - self._hist[0][0] > self.window_s:
            self._hist.popleft()
        if not self._hist or now - self._hist[0][0] < self.window_s * 0.8:
            return False
        return max(d for _, d in self._hist) < self.threshold


def draw_overlay(frame: np.ndarray, reading: GpsReading, compass: CompassReading | None = None) -> np.ndarray:
    """Minimal annotated copy for the GUI video view: minimap box, detected route, steering
    vector, compass marker. Text and controller state are drawn by the Qt widgets."""
    out = frame.copy()
    if compass is not None:
        half =int(abs(compass.center_x_px - compass.roi_px[0]))
        col = (191, 212, 45) if compass.found else (110, 110, 110)
        cv2.line(out, (compass.center_x_px - half, compass.roi_px[3]), (compass.center_x_px + half,
                 compass.roi_px[3]), col, 1, cv2.LINE_AA)
        cv2.line(out, (compass.center_x_px, compass.roi_px[3] - 6), (compass.center_x_px, compass.roi_px[3] + 6),
                 (255, 255, 255), 2, cv2.LINE_AA)
        if compass.found and compass.marker_px:
            mx, my = compass.marker_px
            cv2.circle(out, (mx, my), 11, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.circle(out, (mx, my), 11, (100, 230, 255), 2, cv2.LINE_AA)
            cv2.arrowedLine(out, (compass.center_x_px, compass.roi_px[3]), (mx, compass.roi_px[3]),
                            (100, 230, 255), 2, cv2.LINE_AA, tipLength=0.3)
    x0, y0, x1, y1 = reading.roi_px
    accent = (191, 212, 45) if reading.found else (68, 68, 239)  # BGR teal / red
    if reading.mask is not None and reading.mask.shape[:2] == (y1 - y0, x1 - x0):
        roi = out[y0:y1, x0:x1]
        tint = roi.copy()
        tint[reading.mask > 0] = (246, 92, 255)
        cv2.addWeighted(tint, 0.55, roi, 0.45, 0, dst=roi)
    # Corner brackets instead of a full box.
    L = max(8, (x1 - x0) // 8)
    for (cx_, cy_, dx, dy) in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
        cv2.line(out, (cx_, cy_), (cx_ + dx * L, cy_), accent, 2, cv2.LINE_AA)
        cv2.line(out, (cx_, cy_), (cx_, cy_ + dy * L), accent, 2, cv2.LINE_AA)
    cx, cy = reading.center_px
    if reading.found:
        length = 0.42 * (y1 - y0) * 1.6
        ex = int(cx + length * math.sin(reading.angle))
        ey = int(cy - length * math.cos(reading.angle))
        cv2.arrowedLine(out, (cx, cy), (ex, ey), (0, 0, 0), 4, cv2.LINE_AA, tipLength=0.25)
        cv2.arrowedLine(out, (cx, cy), (ex, ey), (100, 230, 255), 2, cv2.LINE_AA, tipLength=0.25)
    cv2.circle(out, (cx, cy), 4, (0, 0, 0), -1, cv2.LINE_AA)
    cv2.circle(out, (cx, cy), 3, (255, 255, 255), -1, cv2.LINE_AA)
    return out
