"""Two-tier control loop: fast local reflexes + slow Claude planner.

The reflex loop runs on its own thread at ``fps``; planner calls run on a single
background worker so network latency never stalls steering. Whatever happens
(exception, stop, window lost, emergency) the gamepad is zeroed in ``finally``.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from capture import encode_jpeg, make_capture
from claude_brain import BrainResult, ClaudeBrain, Decision
from controller import Controller
from ign_scraper import Guide, relevant_excerpt
from vision_gps import (CompassConfig, CompassTracker, GpsTracker, MinimapConfig, SteeringController,
                        StuckDetector, draw_overlay, steering_source)

log = logging.getLogger(__name__)

ONE_SHOT = {"interact", "open_map"}
NEUTRAL = ONE_SHOT | {"wait", "complete", "autodrive"}


@dataclass
class AgentConfig:
    objective: str = ""
    window_titles: tuple[str, ...] = ()
    source: str = "window"  # "window" or "card:<device name>"
    open_map_button: str = "BACK"
    autodrive_combo: tuple[tuple[str, float], ...] = (("DPAD_DOWN", 1.2), ("START", 0.15), ("B", 1.2))
    combo_gap_s: float = 0.6  # pause between buttons of a sequence
    video_crop: tuple[float, float, float, float] | None = None  # None = auto-detect
    fps: float = 24.0
    planner_interval_s: float = 6.0  # 4-8 s recommended
    min_planner_gap_s: float = 1.5  # floor for event-triggered calls
    jpeg_quality: int = 75
    auto_unstuck: bool = True
    lost_route_s: float = 1.5  # route gone this long while following -> ask planner (arrived?)
    minimap: MinimapConfig = field(default_factory=MinimapConfig)
    compass: CompassConfig = field(default_factory=CompassConfig)


@dataclass
class Callbacks:
    frame: Callable[[np.ndarray], None] = lambda f: None
    log: Callable[[str], None] = lambda s: None
    stats: Callable[[dict], None] = lambda d: None
    stopped: Callable[[], None] = lambda: None


class Agent:
    def __init__(self, cfg: AgentConfig, controller: Controller, brain: ClaudeBrain,
                 guide: Guide | None, cb: Callbacks, capture=None) -> None:
        """``capture``: an already-open capture (e.g. the GUI preview's) that the agent takes
        over and closes; None opens a new one. Sharing matters for capture cards, which only
        one reader can open at a time."""
        self.cfg, self.pad, self.brain, self.cb = cfg, controller, brain, cb
        self._capture = capture
        self.guide_excerpt = relevant_excerpt(guide, cfg.objective)
        self.gps = GpsTracker(cfg.minimap)
        self.compass = CompassTracker(cfg.compass)
        self.steer = SteeringController()
        self.stuck = StuckDetector()

        self._stop = threading.Event()
        self._paused = threading.Event()
        self._estop = threading.Event()
        self._thread: threading.Thread | None = None
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="planner")
        self._pending: Future[BrainResult] | None = None

        self.action = "wait"  # no input until Claude has seen the screen once
        self._stuck_ready_at = 0.0  # stuck detection is suppressed until this time
        self.decision: Decision | None = None
        self._action_until = 0.0
        self._unstuck_until = 0.0
        self._unstuck_dir = 1.0
        self._last_plan_t = 0.0
        self._route_lost_since: float | None = None
        self._sprint_tap_t = 0.0
        self.history: list[str] = []
        # Button sequences (autodrive combo): list of (button, hold), run step by step in the loop.
        self._macro: list[tuple[str, float]] = []
        self._macro_next_t = 0.0
        self._macro_held: str | None = None
        self.autodriving = False
        self._hud_gone_since: float | None = None
        self._autodrive_sent_t = 0.0
        self._autodrive_engaged = False  # minimap vanished after the sequence = game is driving
        self._autodrive_failed = False

    # ------------------------------------------------------------- lifecycle
    def start(self) -> None:
        self._stop.clear()
        self._estop.clear()
        self._paused.clear()
        self._thread = threading.Thread(target=self._run, name="ReflexLoop", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._cancel_macro()
        self.pad.release_all()
        if self._thread and self._thread is not threading.current_thread():
            self._thread.join(timeout=3.0)
        self._pool.shutdown(wait=False, cancel_futures=True)
        self.pad.release_all()

    def _cancel_macro(self) -> None:
        self._macro = []
        self._macro_held = None

    def set_paused(self, paused: bool) -> None:
        if paused:
            self._paused.set()
            self._cancel_macro()
            self.pad.release_all()
        else:
            self._estop.clear()
            self._paused.clear()

    @property
    def paused(self) -> bool:
        return self._paused.is_set()

    def emergency(self) -> None:
        """Latching emergency release: zero the pad and keep it zeroed until resumed."""
        self._estop.set()
        self._paused.set()
        self._cancel_macro()
        self.pad.release_all()

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    # ------------------------------------------------------------------ loop
    def _run(self) -> None:
        cap = None
        period = 1.0 / max(1.0, self.cfg.fps)
        fps_t, fps_n, fps = time.monotonic(), 0, 0.0
        window_missing_logged = False
        logged_window = None
        try:
            cap, self._capture = self._capture, None
            if cap is None:
                cap = make_capture(self.cfg.source, self.cfg.window_titles, crop=self.cfg.video_crop)
            self.cb.log("Reflex loop started.")
            while not self._stop.is_set():
                t0 = time.monotonic()
                self.pad.tick()

                frame = cap.grab()
                if frame is None:
                    self.pad.release_all()
                    if not window_missing_logged:
                        why = getattr(cap, "error", None) or "window missing or minimised?"
                        self.cb.log(f"WARNING: No frames from {cap.source_name} ({why}) - controls released.")
                        window_missing_logged = True
                    self._stop.wait(1.0)
                    continue
                if window_missing_logged:  # video just came back: old frames say nothing about motion
                    self._warm_up_stuck()
                if cap.crop is not None and (window_missing_logged or (cap.source_name, cap.crop) != logged_window):
                    logged_window = (cap.source_name, cap.crop)
                    crop = ", ".join(f"{v:.3f}" for v in cap.crop)
                    self.cb.log(f"Capturing '{cap.source_name}' via {cap.backend}; video area {crop}")
                    window_missing_logged = False

                reading = self.gps.analyze(frame)
                compass = self.compass.analyze(frame)
                self._collect_planner()

                if self._paused.is_set():
                    self.pad.release_all()
                    self.steer.reset()
                    self._warm_up_stuck()
                    label = "E-STOP" if self._estop.is_set() else "PAUSED"
                else:
                    pushing = self.action in ("follow_gps", "sprint") and (
                        self.pad.state.rt > 0.2 or self.pad.state.ly > 0.5)
                    is_stuck = self.stuck.update(frame, pushing) and time.monotonic() >= self._stuck_ready_at
                    self._maybe_plan(frame, reading, compass, is_stuck)
                    if self._macro or self._macro_held:
                        self._run_macro()
                    else:
                        self._apply(reading, compass, is_stuck)
                    label = "autodriving" if self.autodriving and self.action == "autodrive" else self.action
                    if time.monotonic() < self._unstuck_until:
                        label = "unstuck_reverse (auto)" if self.action != "unstuck_reverse" else label

                fps_n += 1
                if t0 - fps_t >= 1.0:
                    fps, fps_n, fps_t = fps_n / (t0 - fps_t), 0, t0
                self.cb.frame(draw_overlay(frame, reading, compass))
                u = self.brain.usage
                self.cb.stats({"fps": fps, "gps": reading.found, "gps_color": reading.color,
                               "err": reading.error, "compass": compass.found,
                               "compass_err": compass.error, "action": label, "pad": self.pad.state,
                               "stuck_diff": self.stuck.last_diff,
                               "calls": u.calls, "cost": u.cost_usd, "in": u.input_tokens,
                               "out": u.output_tokens, "cache_read": u.cache_read,
                               "planner_busy": self._pending is not None, "autodriving": self.autodriving})
                self._stop.wait(max(0.0, period - (time.monotonic() - t0)))
        except Exception as exc:
            log.exception("Reflex loop crashed")
            self.cb.log(f"ERROR in reflex loop: {exc!r} - controls released.")
        finally:
            self.pad.release_all()  # guaranteed neutral pad on every exit path
            if cap is not None:
                cap.close()
            self.cb.log("Reflex loop stopped; controller released.")
            self.cb.stopped()

    def _warm_up_stuck(self, seconds: float = 4.0) -> None:
        """Forget motion history and ignore 'stuck' for a moment (start, resume, video gaps,
        new driving action) so a car that has not started moving yet is not 'stuck'."""
        self.stuck.reset()
        self._stuck_ready_at = time.monotonic() + seconds

    # --------------------------------------------------------------- planner
    def _maybe_plan(self, frame: np.ndarray, reading, compass, is_stuck: bool) -> None:
        now = time.monotonic()
        # "Lost" only when neither the minimap route nor the compass pin is visible (arrived?).
        if reading.found or compass.found or self.action != "follow_gps":
            self._route_lost_since = None
        elif self._route_lost_since is None:
            self._route_lost_since = now
        route_lost = (self._route_lost_since is not None
                      and now - self._route_lost_since > self.cfg.lost_route_s)

        if is_stuck and self.cfg.auto_unstuck and now >= self._unstuck_until:
            self._unstuck_until = now + 1.5
            self._unstuck_dir = -1.0 if self.pad.state.lx >= 0 else 1.0
            self.stuck.reset()
            self.cb.log("Reflex: stuck detected -> auto reverse 1.5 s")

        # Autodrive hides the minimap; when the route/HUD comes back, autodrive has probably ended.
        hud_back = autodrive_failed = False
        if self.autodriving:
            if not (reading.found or compass.found):
                self._hud_gone_since = self._hud_gone_since or now
                self._autodrive_engaged = True
            elif not self._autodrive_engaged and now - self._autodrive_sent_t > 6.0:
                # The minimap never went away: the sequence did not start autodrive.
                self.autodriving = False
                self._autodrive_failed = autodrive_failed = True
                self.cb.log("Autodrive did NOT engage (minimap still visible 6 s after the sequence). "
                            "Check the Autodrive buttons/timings in the Controls tab.")
            elif self._hud_gone_since is not None and now - self._hud_gone_since > 3.0:
                hud_back, self._hud_gone_since = True, None

        if self._pending is not None:
            return
        gap = now - self._last_plan_t
        expired = now >= self._action_until and self.action not in ("follow_gps",)
        reason = None
        if gap >= self.cfg.planner_interval_s:
            reason = "interval"
        elif gap >= self.cfg.min_planner_gap_s and (is_stuck or route_lost or expired or hud_back
                                                    or autodrive_failed):
            reason = ("autodrive sequence sent but autodrive did not engage" if autodrive_failed
                      else "stuck" if is_stuck else "route lost / arrived?" if route_lost
                      else "minimap returned - autodrive ended?" if hud_back else "action finished")
        if (self.autodriving or self._macro or self._macro_held) and reason == "interval":
            reason = None  # while the game drives, only check back when the chosen hold expires
        if reason is None:
            return

        jpeg = encode_jpeg(frame, self.cfg.jpeg_quality)
        telemetry = (f"- trigger: {reason}\n- gps_route_visible: {reading.found} ({reading.color})\n"
                     f"- gps_steer_error: {reading.error:+.2f} (-1 left .. +1 right)\n"
                     f"- compass_waypoint_visible: {compass.found}; bearing {compass.error:+.2f} "
                     f"(-1 far left .. +1 far right; straight line, ignores roads)\n"
                     f"- stuck: {is_stuck}\n- current_action: {self.action}\n"
                     f"- autodrive_active: {self.autodriving}\n"
                     f"- autodrive_failed_before: {self._autodrive_failed} (if True, do not choose autodrive "
                     f"again; drive with follow_gps)\n"
                     f"- pad: {self._pad_str()}")
        self._last_plan_t = now
        self._pending = self._pool.submit(self.brain.decide, jpeg, self.cfg.objective,
                                          self.guide_excerpt, telemetry, list(self.history))

    def _collect_planner(self) -> None:
        fut = self._pending
        if fut is None or not fut.done():
            return
        self._pending = None
        try:
            res = fut.result()
        except Exception as exc:
            self.cb.log(f"Planner crashed: {exc!r}")
            return
        cost = f"${res.call_cost_usd:.4f} ({res.in_tokens} in / {res.out_tokens} out, {res.latency_s:.1f}s)"
        if res.decision is None:
            self.cb.log(f"[Claude] no decision - {res.error}  {cost}")
            return
        d = res.decision
        if self._paused.is_set() or self._stop.is_set():
            self.cb.log(f"[Claude] decision '{d.action}' discarded (paused).")
            return
        self.decision = d
        if d.action in ("follow_gps", "sprint") and self.action != d.action:
            self._warm_up_stuck()
        if d.action not in ("autodrive", "wait") and self.autodriving:
            self.autodriving = False
            self.cb.log("Autodrive considered finished.")
        self.action = d.action
        self._action_until = time.monotonic() + d.hold_seconds
        self.history.append(f"{d.action}: {d.progress_note}")
        self.history[:] = self.history[-12:]
        served = f" via {res.served_by}" if res.served_by and res.served_by != self.brain.model else ""
        self.cb.log(f"[Claude{served}] {cost}\n  OBSERVE: {d.observation}\n  REASON:  {d.reasoning}\n"
                    f"  ACTION:  {d.action} button={d.button} hold={d.hold_seconds:.1f}s speed={d.speed:.2f}"
                    + (f" stick=({d.stick_x:+.2f},{d.stick_y:+.2f}) zoom={d.zoom:+.2f}" if d.action == "map_cursor" else "")
                    + "\n"
                    f"  NOTE:    {d.progress_note}")
        if d.action == "autodrive" and self._autodrive_failed:
            self.cb.log("Autodrive already failed this run - following the GPS instead.")
            self.action = "follow_gps"
            self._warm_up_stuck()
        elif d.action == "autodrive" and not self.autodriving and not self._macro:
            self.pad.release_all()
            self._macro = list(self.cfg.autodrive_combo)
            self._macro_next_t = time.monotonic()
            self.cb.log("Autodrive: sending " + ", ".join(f"{b}:{h:g}" for b, h in self._macro))
        elif d.action in ONE_SHOT:
            btn = (self.cfg.open_map_button if d.action == "open_map"
                   else (d.button if d.button != "none" else "DPAD_RIGHT"))
            self.pad.release_all()
            self.pad.tap(btn, 0.15)
        elif d.action == "complete":
            self.cb.log("Objective reported COMPLETE - pausing agent.")
            self.set_paused(True)

    # --------------------------------------------------------------- actions
    def _apply(self, reading, compass, is_stuck: bool) -> None:
        now = time.monotonic()
        speed = self.decision.speed if self.decision else 0.8
        if now < self._unstuck_until or (self.action == "unstuck_reverse" and now < self._action_until):
            self.pad.set_axes(lx=self._unstuck_dir * 0.8, ly=0.0, rx=0.0, ry=0.0, rt=0.0, lt=0.9)
            return
        act = self.action
        if act == "unstuck_reverse":  # finished -> resume following
            self.action = act = "follow_gps"
        if act in NEUTRAL:  # autodrive: hands off, any stick input would cancel it
            self.pad.set_axes(lx=0.0, ly=0.0, rx=0.0, ry=0.0, lt=0.0, rt=0.0)
            return
        if act == "map_cursor":
            d = self.decision
            if d is not None and now < self._action_until:
                self.pad.set_axes(lx=d.stick_x, ly=d.stick_y, rx=0.0, ry=0.0,
                                  rt=max(0.0, d.zoom), lt=max(0.0, -d.zoom))
            else:
                self.pad.set_axes(lx=0.0, ly=0.0, rx=0.0, ry=0.0, lt=0.0, rt=0.0)
            return
        # Driving follows the minimap route (it knows the roads) and falls back to the compass;
        # on foot the compass bearing comes first.
        source = steering_source(reading, compass, prefer_compass=(act == "sprint"))
        out = self.steer.update(source, speed)
        if act == "follow_gps":
            self.pad.set_axes(lx=out.steer, ly=0.0, rx=0.0, ry=0.0, rt=out.throttle, lt=out.brake)
        elif act == "sprint":
            # On foot the minimap follows the camera: turn the camera toward the route, run forward.
            self.pad.set_axes(lx=0.0, ly=speed, rx=out.steer * 0.6, ry=0.0, lt=0.0, rt=0.0)
            if now - self._sprint_tap_t > 0.25:
                self._sprint_tap_t = now
                self.pad.tap("A", 0.08)

    def _run_macro(self) -> None:
        """Advance the current button sequence: hold each button, release, pause, next."""
        now = time.monotonic()
        if now < self._macro_next_t:
            return
        if self._macro_held is not None:
            self.pad.release(self._macro_held)
            self._macro_held = None
            self._macro_next_t = now + self.cfg.combo_gap_s
            if not self._macro:
                self.autodriving = True
                self._hud_gone_since = None
                self._autodrive_sent_t = now
                self._autodrive_engaged = False
                self.cb.log("Autodrive: sequence sent - the game should be driving now.")
            return
        try:
            button, hold = self._macro.pop(0)
        except IndexError:  # cancelled from another thread (pause / emergency)
            return
        self.pad.set_axes(lx=0.0, ly=0.0, rx=0.0, ry=0.0, lt=0.0, rt=0.0)
        self.pad.hold(button)
        self._macro_held = button
        self._macro_next_t = now + hold

    def _pad_str(self) -> str:
        s = self.pad.state
        return (f"LX {s.lx:+.2f} LY {s.ly:+.2f} RX {s.rx:+.2f} LT {s.lt:.2f} RT {s.rt:.2f} "
                f"buttons {sorted(s.buttons) or '-'}")
