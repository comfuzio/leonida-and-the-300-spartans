"""HUD calibration: per-game overrides of the minimap tracker, and colour sampling.

The built-in game profiles ship with HUD numbers (minimap box, player-arrow position, route
colours). Real setups differ: HUD scale and safe-zone settings move the minimap, colour-blind modes
and HUD themes change the route colour. The calibration dialog lets the player fix that by
pointing at the screen; what they set is stored here as ``HudOverrides`` on top of the profile.

Everything in this module is pure (numpy/OpenCV only) so it can be tested without a GUI.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from vision_gps import ROUTE_COLORS, GpsReading, GpsTracker, HsvRange, MinimapConfig

MAX_CUSTOM_COLORS = 6
# Saturation below this the sample counts as white/grey (e.g. Cyberpunk's custom-waypoint route).
ACHROMATIC_SAT = 55


@dataclass
class CustomColor:
    """A route colour sampled from the screen. ``ranges`` holds one HSV range, or two when the hue
    wraps around red (H near 0 and near 179)."""

    name: str
    ranges: list[HsvRange]
    rgb: tuple[int, int, int] = (255, 255, 255)  # swatch for the GUI

    def to_dict(self) -> dict:
        return {"name": self.name, "ranges": [[list(lo), list(hi)] for lo, hi in self.ranges], "rgb": list(self.rgb)}

    @classmethod
    def from_dict(cls, d: dict) -> "CustomColor":
        ranges = [(tuple(int(v) for v in lo), tuple(int(v) for v in hi)) for lo, hi in d.get("ranges", [])]
        rgb = tuple(int(v) for v in d.get("rgb", (255, 255, 255)))[:3]
        return cls(str(d.get("name", "custom")), ranges, rgb)  # type: ignore[arg-type]


@dataclass
class HudOverrides:
    """What the player changed for one game. ``None`` / empty fields keep the profile's value.
    (The minimap box itself lives in the Capture tab's "Minimap box" field.)"""

    center: tuple[float, float] | None = None  # player arrow inside the minimap box
    outer: float | None = None  # look-ahead radius, fractions of half the box
    colors: list[str] | None = None  # colour names to use (built-in or the profile's own); None = the profile's
    custom: list[CustomColor] = field(default_factory=list)

    @property
    def empty(self) -> bool:
        return self.center is None and self.outer is None and self.colors is None and not self.custom

    def to_json(self) -> str:
        d = asdict(self)
        d["custom"] = [c.to_dict() for c in self.custom]
        return json.dumps(d)

    @classmethod
    def from_json(cls, text: str | None) -> "HudOverrides":
        if not text:
            return cls()
        try:
            d = json.loads(text)
        except (TypeError, ValueError):
            return cls()
        if not isinstance(d, dict):
            return cls()
        center = d.get("center")
        center = (_frac(center[0]), _frac(center[1])) if isinstance(center, (list, tuple)) and len(center) == 2 else None
        outer = d.get("outer")
        outer = max(0.2, min(2.0, float(outer))) if isinstance(outer, (int, float)) else None
        colors = d.get("colors")
        colors = ([str(c)[:40] for c in colors if isinstance(c, str)][:20]
                  if isinstance(colors, list) else None)  # unknown names are ignored when used
        custom = [CustomColor.from_dict(c) for c in d.get("custom") or [] if isinstance(c, dict)]
        return cls(center, outer, colors, [c for c in custom if c.ranges][:MAX_CUSTOM_COLORS])

    def hsv_ranges(self, profile_colors: tuple[str, ...], extra=()) -> dict[str, HsvRange]:
        """Every HSV range the route tracker should try: the chosen built-in colours, the profile's
        own sampled colours (``extra``: GameProfile.extra_colors) and colours sampled here."""
        own = {e[0]: e[1] for e in extra}
        names = self.colors if self.colors is not None else [*profile_colors, *own]
        out: dict[str, HsvRange] = {}
        for n in names:
            if n in ROUTE_COLORS:
                out[n] = ROUTE_COLORS[n]
            elif n in own:
                _add(out, n, own[n])
        for c in self.custom:
            _add(out, c.name, c.ranges)
        return out

    def next_custom_name(self) -> str:
        used = {c.name for c in self.custom}
        return next(f"sampled {i}" for i in range(1, 100) if f"sampled {i}" not in used)


def _add(out: dict[str, HsvRange], name: str, ranges) -> None:
    for i, rng in enumerate(ranges):
        out[name if i == 0 else f"{name}~{i}"] = tuple(tuple(v) for v in rng)  # type: ignore[assignment]


def _frac(v) -> float:
    return max(0.0, min(1.0, float(v)))


def sample_color(frame_bgr: np.ndarray, x: int, y: int, radius: int = 4) -> tuple[list[HsvRange], tuple[int, int, int]]:
    """HSV range(s) for the colour under a click at pixel (x, y), and an RGB swatch.

    Route lines are thin, so the patch around the click also holds map background. Coloured
    routes are far more saturated than the map, so the most vivid pixels of the patch are taken
    as the line. A low-saturation sample (white/grey line) gives a brightness-based range.
    """
    h, w = frame_bgr.shape[:2]
    x, y = max(0, min(w - 1, int(x))), max(0, min(h - 1, int(y)))
    patch = frame_bgr[max(0, y - radius): y + radius + 1, max(0, x - radius): x + radius + 1]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
    bgr = patch.reshape(-1, 3).astype(np.float32)
    vivid = hsv[:, 1] * hsv[:, 2]
    keep = vivid >= np.percentile(vivid, 70)  # the line's pixels
    sel, sel_bgr = hsv[keep], bgr[keep]
    s_med, v_med = float(np.median(sel[:, 1])), float(np.median(sel[:, 2]))
    b, g, r = (int(v) for v in np.median(sel_bgr, axis=0))

    if s_med < ACHROMATIC_SAT:
        # White/grey: only the brightness tells it apart from the map; keep saturation low.
        bright = hsv[hsv[:, 2] >= np.percentile(hsv[:, 2], 70)]
        v_lo = int(max(120, np.percentile(bright[:, 2], 10) - 30))
        s_hi = int(min(90, np.percentile(bright[:, 1], 90) + 30))
        return [((0, 0, v_lo), (179, s_hi, 255))], (r, g, b)

    # Hue is circular (0-179 in OpenCV): average it on the circle.
    ang = sel[:, 0] * (2 * math.pi / 180.0)
    mean = math.atan2(float(np.sin(ang).mean()), float(np.cos(ang).mean()))
    mean_h = (mean * 180.0 / (2 * math.pi)) % 180.0
    diff = (sel[:, 0] - mean_h + 90.0) % 180.0 - 90.0
    spread = max(7.0, min(18.0, 2.5 * float(np.std(diff)) + 4.0))
    s_lo = int(max(45, np.percentile(sel[:, 1], 10) - 45))
    v_lo = int(max(60, np.percentile(sel[:, 2], 10) - 60))
    lo_h, hi_h = mean_h - spread, mean_h + spread
    if lo_h < 0:
        ranges = [((0, s_lo, v_lo), (int(hi_h), 255, 255)), ((int(180 + lo_h), s_lo, v_lo), (179, 255, 255))]
    elif hi_h > 179:
        ranges = [((int(lo_h), s_lo, v_lo), (179, 255, 255)), ((0, s_lo, v_lo), (int(hi_h - 180), 255, 255))]
    else:
        ranges = [((int(lo_h), s_lo, v_lo), (int(math.ceil(hi_h)), 255, 255))]
    return ranges, (r, g, b)


def frame_to_box(px: float, py: float, frame_size: tuple[int, int],
                 roi: tuple[float, float, float, float]) -> tuple[float, float]:
    """A frame pixel as a fraction of the minimap box (where the player arrow is set)."""
    fw, fh = frame_size
    x0, y0, x1, y1 = roi
    bx = (px / fw - x0) / max(1e-6, x1 - x0)
    by = (py / fh - y0) / max(1e-6, y1 - y0)
    return _frac(bx), _frac(by)


def normalize_box(ax: float, ay: float, bx: float, by: float, min_size: float = 0.02) -> tuple[float, float, float, float] | None:
    """Two dragged corners (frame fractions) -> an ordered box, or None when it is too small."""
    x0, x1 = sorted((_frac(ax), _frac(bx)))
    y0, y1 = sorted((_frac(ay), _frac(by)))
    if x1 - x0 < min_size or y1 - y0 < min_size:
        return None
    return round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4)


@dataclass
class CheckResult:
    reading: GpsReading
    message: str
    ok: bool


def check(frame_bgr: np.ndarray, cfg: MinimapConfig) -> CheckResult:
    """Run the route tracker once and describe the result for the calibration dialog."""
    reading = GpsTracker(cfg).analyze(frame_bgr)
    if reading.found:
        side = "ahead" if abs(reading.error) < 0.05 else (
            f"{'left' if reading.error < 0 else 'right'} {abs(reading.error):.2f}")
        name = (reading.color or "").split("~")[0]
        return CheckResult(reading, f"Route found: {name}, {reading.pixels} px, steering {side}", True)
    if reading.pixels:
        return CheckResult(reading, f"No route: only {reading.pixels} matching px (needs {cfg.min_pixels}). "
                                    "Set a waypoint, or click the route line to sample its colour.", False)
    return CheckResult(reading, "No route in the minimap box. Set a waypoint in the game, check the box covers "
                                "the minimap, or click the route line to sample its colour.", False)
