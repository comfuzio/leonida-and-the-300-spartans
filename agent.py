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

import cv2
import numpy as np

from agent_base import AgentConfig, BLACK_S, BUSY_FROZEN_S, Callbacks, FROZEN_S, MOVING, NEUTRAL, SHOW_S, STALE_S
from behaviours import BehaviourConfig, CareRule
from cab import Cab
from capture import make_capture
from claude_brain import BrainResult, ClaudeBrain, Decision
from controller import Controller
from couple import Couple
from defence import Danger
from foot import ApproachController, TargetTracker, TrackResult, draw_target
from goal_list import GoalList
from goals import Goal
from guard import Guard
from homing import Hunt
from ign_scraper import Guide
from learned import LearnedSteps
from looming import Looming, Turning
from mapindex import Finder
from meditate import Meditate
from minimap_icons import Spot
from missions import MissionQueue, Target
from night import NightReport
from profile_popups import Watch
from progress import ProgressStore
from reflex_timing import ReflexTiming
from reflexes import GetUp, Over, Thrown
from refuel import Refuel
from reports import SessionRecorder
from savegame import Saver
from traffic import Detector, FOCAL, Traffic
from vision_gps import (
    CompassTracker, GpsTracker, MapSpeed, RouteAhead, SteeringController, StuckDetector, TurnAround, draw_overlay,
)
from wheelie import Wheelie
from workout import Workout
from agent_autodrive import AutodrivePart
from agent_goals import GoalsPart
from agent_guard import GuardPart
from agent_moves import MovesPart
from agent_plan import PlanPart
from agent_reflexes import ReflexPart
from agent_targets import TargetsPart
from agent_tasks import TasksPart

log = logging.getLogger(__name__)

# OpenCV takes a thread per processor, and they wait busily for each other. Measured on 16 processors with
# 60 pictures/s: 7.6 cores in use with all of them, 1.3 with four, and the answers come sooner.
cv2.setNumThreads(min(4, cv2.getNumberOfCPUs()))


class Agent(GuardPart, ReflexPart, PlanPart, GoalsPart, TargetsPart, MovesPart, TasksPart, AutodrivePart):
    def __init__(self, cfg: AgentConfig, controller: Controller, brain: ClaudeBrain,
                 guide: Guide | None, cb: Callbacks, capture=None, queue: MissionQueue | None = None,
                 store: ProgressStore | None = None, recorder: SessionRecorder | None = None,
                 guide_loader: Callable[[list[str]], Guide | None] | None = None, footage=None,
                 behaviour: BehaviourConfig | None = None, copilot=None,
                 learned: LearnedSteps | None = None, goal: Goal | None = None, goals: GoalList | None = None,
                 understand: Callable[[str], Goal | None] = lambda _text: None) -> None:
        """``capture``: an already-open capture (e.g. the GUI preview's) that the agent takes
        over and closes; None opens a new one. Sharing matters for capture cards, which only
        one reader can open at a time.

        ``queue``: targets to work through in order (None/empty = the single ``cfg.objective``).
        ``store``: persistent progress, used to skip what you already have and to record finds.
        ``recorder``: collects events for the session report.
        ``guide_loader``: fetches guide URLs for a target that has none loaded yet (runs on the
        planner worker, never on the reflex loop).
        ``learned``: steps that worked before, repeated without an AI call.
        ``goal``: a simple goal that fixed rules reach (goals.py); then the AI is never asked.
        ``goals``: a list of them (goal_list.py), and ``understand`` tells what its lines mean in this game."""
        self.goal, self._rules = goal, None
        self.goals, self._understand = goals, understand
        self.night: NightReport | None = None  # the report of the list
        self._seen: tuple[np.ndarray, tuple | None] | None = None  # the newest picture, and where its minimap is
        self._kept, self._numbers = "", {}  # for the report: the picture of the goal's end, what changed
        self._between: tuple[bool, str] | None = None  # how the last step of the list ended; the next one waits
        self._between_t = self._usual_t = 0.0
        self._goal_t = float("-inf")  # when the rules were asked last
        self.guard, self._park = Guard(cfg.still_s), None  # stops a goal without AI when something goes wrong
        self._told: set[str] = set()  # for the rules: "arrived", "beside", "lost way"
        self._ended: tuple[bool, str] | None = None  # how the last workout or scan went
        self._stopping = False  # brake as soon as the normal camera is back
        self._where: Future | None = None  # on foot or in a vehicle?
        self._where_t = self._place_t = self._ring_t = float("-inf")
        self._on_map = self._near = False  # the destination on the minimap
        self._ring: Spot | None = None  # ... when the map has an icon for it
        self.cfg, self.pad, self.brain, self.cb = cfg, controller, brain, cb
        self._capture = capture
        self.guide = guide
        self.queue = queue if queue is not None and len(queue) else None
        self.store = store
        self.recorder = recorder
        self.guide_loader = guide_loader
        self.footage = footage  # FootageRecorder: saves every planner call for the Lab
        self.behaviour = behaviour or BehaviourConfig()
        self.copilot = copilot  # Copilot: the player's own controller can take over at any time
        self.learned = learned
        self._helped = False  # the player drove during this goal: the notes do not tell how it was done
        self._episode = None  # the current attempt, for ``learned``
        self.saved_calls = 0  # AI calls that were not needed (estimate)
        self._saved_t = 0.0
        self._ai_fails, self._ai_next_t = 0, float("-inf")  # failed calls in a row; no new one before
        self._cost_from = 0.0  # spent when the limit last began to count
        self._over_budget = False  # paused because of it
        self._read_shape: tuple | None = None  # size of the picture that the route was read from
        self._no_pad = False  # the driver of the virtual controller fails
        self._auto_reverse_t = float("-inf")
        self._asked_screen: np.ndarray | None = None  # what the AI saw last
        self._said = True  # talk: the button was pressed
        self._l2_t = 0.0  # talk: since when L2 is held
        self._wait_gap = 0.0  # > 0: the AI said "wait"; ask again after this long, or when the screen changes
        self._wait_look_t = 0.0
        self._player_drove = False
        self._care: CareRule | None = None  # active detour (sleep / eat / gym)
        self._care_saved: tuple | None = None  # objective, guide excerpt, notes, attempt to resume
        self._care_last: dict[str, float] = {}  # rule key -> when it last ran (monotonic)
        self._care_clock = time.monotonic()  # timers count from the start of the run
        self._care_not_here = 0
        self._macro_kind = "autodrive"  # what the running button sequence is for: autodrive | switch
        self.target: Target | None = None
        self._seen_toasts: set[str] = set()
        self._guide_tried: set[int] = set()
        self._not_here = 0
        self._map_moves = 0  # see MAP_LIMIT
        self._pending_jpeg: bytes | None = None
        self._pending_frame: np.ndarray | None = None  # the frame the planner is looking at
        # On-foot approach: the AI points at the item, the tracker follows it locally.
        self._approach: TargetTracker | None = None
        self._approach_start: tuple[np.ndarray, float, float] | None = None
        self._approach_track: TrackResult | None = None
        self._approach_ctl = ApproachController()
        self._foot_event: str | None = None  # ask the planner now (target reached / lost)
        self.guide_excerpt = self._reference(guide, cfg.objective)
        self.gps = GpsTracker(cfg.minimap)
        self.compass = CompassTracker(cfg.compass)
        self.steer = SteeringController(dead_zone=cfg.stick_dead_zone)
        self.turn_round = TurnAround()
        self._close_told = float("-inf")  # when the AI was told that the destination is right here
        self.look = SteeringController(kd=0.25, dead_zone=0.0)  # turns the camera on foot
        self.stuck = StuckDetector()

        self._stop = threading.Event()
        self._paused = threading.Event()
        self._estop = threading.Event()
        self._thread: threading.Thread | None = None
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="planner")
        self._look_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="traffic")
        self._pending: Future[BrainResult] | None = None

        self.action = "wait"  # no input until Claude has seen the screen once
        self._stuck_ready_at = 0.0  # stuck detection is suppressed until this time
        self.decision: Decision | None = None
        self._action_until = self._action_start = 0.0
        self._unstuck_until = 0.0
        self._unstuck_dir = 1.0
        self._last_plan_t = 0.0
        self._route_lost_since: float | None = None
        self._sprint_tap_t = 0.0
        self._run_clicks = 0  # clicks of the left stick in this run
        self._run_t = 0.0  # when it last ran
        self.history: list[str] = []
        # Button sequences (autodrive combo) as a ``press_plan``, run step by step in the loop.
        self._macro: list[tuple[str, str, float]] = []
        self._macro_next_t = 0.0
        self._macro_held: list[str] = []
        self.autodriving = False
        self._hud_gone_since: float | None = None
        self._autodrive_sent_t = 0.0
        self._autodrive_engaged = False  # minimap vanished after the sequence = game is driving
        self._autodrive_failed = False
        self._autodrive_want: float | None = None  # since when the AI has been waiting for autodrive to start
        self._autodrive_fails = 0
        self._autodrive_next_t = 0.0  # no new attempt by itself before this time
        self._autodrive_event: str | None = None  # told to the AI once the normal camera is back
        self._bars = False  # the cinematic camera's black bars are on screen ...
        self._cinema = False  # ... because Leonida switched it on
        self._bars_t = 0.0  # when they were last seen
        self._brake_t: float | None = None  # braking since: nobody drives until the AI has looked
        self._foot_brake, self._slowed = 0.0, False
        self._map_speed = MapSpeed()
        self._leave_tries, self._leave_next_t = 0, 0.0
        self._prompt_since: float | None = None
        self._still_since: float | None = None
        self._rolling_since: float | None = None
        self._route_since: float | None = None
        self._route_t = 0.0
        self.danger = Danger()  # somebody grabs the character, the police
        self._mash_t, self._punches = 0.0, 0
        self.thrown, self.get_up, self.over = Thrown(), GetUp(), Over()  # quick reactions (reflexes.py)
        self._popups = Watch()
        self._fell, self._rider_t = False, None  # thrown off a moment ago; the picture that was looked at for it
        self._lost_t = self._back_t = None  # "Wasted" or "Busted" was seen then, and the minimap is there again since
        self.ride: Wheelie | None = None  # on the back wheel: nothing else is looked at meanwhile
        self._faster_t = float("inf")  # when R2 asks the game's autodrive for more speed
        self.scan: Hunt | None = None  # scanning a place with the phone
        self._ride_n = 0
        self.task: Couple | Workout | Meditate | Finder | Cab | Refuel | Saver | None = None  # a small state machine that has the pad for a moment
        self._task_key = ""  # the button it keeps down
        self._trouble_t = self._over_t = float("-inf")  # police, a fight, "Wasted": nothing is saved for a while; last looked for that
        self._map_since: float | None = None  # the minimap is seen again since
        self._offer_t = float("-inf")  # a Square sign was an offer until then
        self.traffic = Traffic()  # the vehicle in front
        self._sees_badly = False
        self._eyes: Detector | None = None
        self._looming = Looming()
        self._turning = Turning(FOCAL)
        self._heading: float | None = None  # where the camera looked in the picture of the road
        self._dodging = False
        self._looking: Future | None = None  # its answer about the last picture
        self._look_t = 0.0
        self._ahead = RouteAhead()
        self._compass_turn = False
        self._reflexes = ""  # the last line about how quick they are
        self._black_t: float | None = None  # since when the picture is black
        self._new_t: float | None = None  # when the last new one came
        self._came: float | None = None  # ``frame_t`` of the last picture, and when the loop saw it for the first time
        self._came_t = float("inf")
        self._blind: str | None = None  # "black" or "still": why nothing can be seen
        self._road_speed, self._speed_t = MapSpeed(), 0.0  # for the delay
        self._moving: tuple[float, float] = (float("-inf"), 0.0)  # when measured, minimap half-sizes per second
        self._growing: Future | None = None  # looming.py works on a picture, less often
        self._grow_t = 0.0
        self._wake: Callable[[], None] | None = None  # ends the loop's waiting for a picture
        self._braking = False
        self.timing = ReflexTiming()  # how long a picture takes to become a pad command
        self._frame_t: float | None = None  # when the current picture arrived
        self._look_frame_t: float | None = None  # ... and the one the car recognition works on
        self._road_t: float | None = None  # ... and the one it has just answered about

    # ------------------------------------------------------------- lifecycle
    def start(self) -> None:
        self._stop.clear()
        self._estop.clear()
        self._paused.clear()
        if self.queue is not None and self.target is None and not self._activate_next():
            self.cb.log("Every target in the queue is already done - nothing to do.")
            if self._capture is not None:
                self._capture.close()
                self._capture = None
            self.cb.stopped()
            return
        self._thread = threading.Thread(target=self._run, name="ReflexLoop", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._cancel_macro()
        self.pad.release_all()
        if self._thread and self._thread is not threading.current_thread():
            self._thread.join(timeout=3.0)
        if not self.running:  # else the loop hangs in a driver, and closes them itself when it ends
            self._close_pools()
        self.pad.release_all()

    def _close_pools(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
        self._look_pool.shutdown(wait=False, cancel_futures=True)

    def _cancel_macro(self) -> None:
        self._macro = []
        self._macro_held = []
        self.ride = None
        self.scan = None
        if self.task is not None:
            self.task = None
            self.action, self._action_until = "wait", 0.0  # not started again by itself

    def set_paused(self, paused: bool) -> None:
        self._park = None
        if paused:
            self._paused.set()
            self._cancel_macro()
            self.pad.release_all()
        else:
            if self._over_budget:  # Resume: the same amount again
                self._over_budget, self._cost_from = False, self._spent()
            self._estop.clear()
            self._paused.clear()

    @property
    def paused(self) -> bool:
        return self._paused.is_set()

    def emergency(self) -> None:
        """Latching emergency release: zero the pad and keep it zeroed until resumed."""
        self._estop.set()
        self._paused.set()
        self._park = None
        self._cancel_macro()
        self.pad.release_all()

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    # ------------------------------------------------------------------ loop
    def _run(self) -> None:
        cap = None
        period = 1.0 / max(1.0, min(self.cfg.fps, self.cfg.max_fps))
        fps_t, fps_n, fps = time.monotonic(), 0, 0.0
        window_missing_logged = False
        logged_window = None
        shown_t = 0.0
        in_background = False
        gone_t: float | None = None  # no picture since
        try:
            cap, self._capture = self._capture, None
            if cap is None:
                cap = make_capture(self.cfg.source, self.cfg.window_titles, crop=self.cfg.video_crop,
                                   game=self.cfg.game_window, fps=self.cfg.max_fps)
            elif hasattr(cap, "set_fps"):  # the preview took fewer
                cap.set_fps(self.cfg.max_fps)
            self._wake = getattr(cap, "wake", None)
            self.cb.log("Reflex loop started.")
            while not self._stop.is_set():
                t0 = time.monotonic()
                self.pad.tick()

                frame = cap.grab()
                if frame is None:
                    self.pad.release_all()
                    gone_t = t0 if gone_t is None else gone_t
                    if not window_missing_logged:
                        why = getattr(cap, "error", None) or "window missing or minimised?"
                        self.cb.log(f"WARNING: No frames from {cap.source_name} ({why}) - controls released.")
                        window_missing_logged = True
                    self._frame_t = None
                    self._drop_task()
                    self._cancel_macro()  # its next button would come at a wrong moment
                    self._watch_over(None, None, t0)
                    self._park_on(None, False, False)
                    self._stop.wait(1.0)
                    continue
                arrived, taken = getattr(cap, "frame_t", None), time.monotonic()
                # The same picture is not read twice; timers, button sequences and the pad go on without it.
                fresh, self._frame_t = arrived is None or arrived != self._frame_t, arrived
                if arrived is None or arrived != self._came:
                    self._came, self._came_t = arrived, t0
                if window_missing_logged:  # video just came back: old frames say nothing about motion
                    self._warm_up_stuck()
                if gone_t is not None:
                    if t0 - gone_t > STALE_S:
                        self._pending = None
                    gone_t = None
                if cap.crop is not None and (window_missing_logged or (cap.source_name, cap.crop) != logged_window):
                    logged_window = (cap.source_name, cap.crop)
                    crop = ", ".join(f"{v:.3f}" for v in cap.crop)
                    self.cb.log(f"Capturing '{cap.source_name}' via {cap.backend}; video area {crop}")
                    window_missing_logged = False

                if self.ride is None:  # else every millisecond counts, and the route does not matter
                    reading = self.gps.analyze(frame) if fresh else self.gps.again(reading)
                    compass = (self.compass.analyze(frame) if fresh and self._needs_compass(reading)
                               else self.compass.again(compass))
                    self._read_shape = frame.shape
                    if fresh and self.cfg.count_profile:
                        self._count_popups(frame, t0)
                    if self.goals is not None:
                        self._seen = frame, reading.roi_px if self.gps.shown else None
                    self._collect_planner()
                # A PC game in the background may ignore the pad: do not steer blindly or pay for plans.
                behind = self.cfg.game_window and not self.pad.dry_run and not getattr(cap, "in_front", True)
                if behind != in_background:
                    in_background = behind
                    self.cb.log(f"'{cap.source_name}' is not in front: controls released, no AI calls. "
                                "Click the game to go on." if behind else "The game is in front again.")

                self._watch_pad()
                self._menu_gone()
                blind = self._watch_picture(frame, fresh, t0, cap.source_name)
                quick = False  # wake up for every new picture
                players = self.copilot is not None and self.copilot.player_has_control
                if self.goal is not None and players and not self._paused.is_set():
                    self._park = None
                    self._stop_safely("you took the controller", park=False)
                self._watch_over(frame, blind, t0)
                if players:
                    # The player is driving through the co-pilot (it writes the pad); the AI only watches.
                    if not self._player_drove:  # a plan asked for before the takeover is out of date
                        self._pending = None
                        self.autodriving = False
                        self._helped = True
                        if self._episode is not None:
                            self._episode.spoiled = True
                    self._player_drove = True
                    self._cancel_macro()
                    self.steer.reset()
                    self.turn_round.reset()
                    self.look.reset()
                    self._warm_up_stuck()
                    label = "YOU (co-pilot)"
                elif self._paused.is_set():
                    self.pad.release_all()
                    self._pending = None  # an answer for the moment before
                    if self.action not in ("follow_gps", "autodrive"):  # half a talk or tap is not taken up again
                        self.action, self._action_until = "wait", 0.0
                    if self._episode is not None:  # the player may use the game in the meantime
                        self._episode.spoiled = True
                    self._wait_gap = 0.0
                    self.steer.reset()
                    self.turn_round.reset()
                    self.look.reset()
                    self._warm_up_stuck()
                    label = "E-STOP" if self._estop.is_set() else "PAUSED"
                elif self._park is not None:
                    self._park_on(frame, fresh, blind is None and not self._no_pad and not behind)
                    self._warm_up_stuck()
                    label = "pausing the game"
                elif self._no_pad:  # and no AI calls for buttons that nobody presses
                    self.pad.release_all()
                    self._cancel_macro()
                    self._pending = None
                    self.action, self._action_until, self.autodriving = "wait", 0.0, False
                    self._wait_gap = 0.0
                    self.steer.reset()
                    self.turn_round.reset()
                    self.look.reset()
                    self._warm_up_stuck()
                    label = "NO CONTROLLER"
                elif behind:
                    self.pad.release_all()
                    self._cancel_macro()
                    self._pending = None
                    self.action, self._action_until, self.autodriving = "wait", 0.0, False
                    self._wait_gap = 0.0
                    self.steer.reset()
                    self.turn_round.reset()
                    self.look.reset()
                    self._warm_up_stuck()
                    label = "GAME NOT IN FRONT"
                elif blind == "black":
                    self.pad.release_all()
                    self._drop_task()
                    self._cancel_macro()
                    self.steer.reset()
                    self.turn_round.reset()
                    self._warm_up_stuck()
                    label = "NO PICTURE"
                elif (self.ride or self.scan or self.task) and t0 - self._came_t > getattr(self.task, "still_s", BUSY_FROZEN_S):
                    self._stop_blind(cap.source_name)
                    label = "NO NEW PICTURE"
                elif self._too_late(t0):
                    label = "wait"
                elif self.ride is not None:
                    self._ride_on(frame)
                    self._frame_t = None  # the route was not read meanwhile: read it as soon as the ride is over
                    label = "wheelie"
                elif self.scan is not None:
                    quick = True
                    self._scan_on(frame)
                    label = "scan"
                elif self.task is not None:
                    quick = True
                    self._task_on(frame, fresh, reading, compass)
                    label = self.action
                else:
                    if self._player_drove:  # control just came back: look again before acting
                        self._player_drove = False
                        self.action, self._action_until, self._wait_gap = "wait", 0.0, 0.0
                        self._foot_event = ("the player had the controller and just handed it back - look "
                                            "again: they may have moved, set a new waypoint or changed the route")
                    pushing = self.action in MOVING and (
                        self.pad.state.rt > 0.2 or self.pad.state.ly > 0.2)
                    # In a dry run nothing moves the character, so "stuck" would only be noise.
                    is_stuck = (not self.pad.dry_run and self.stuck.update(
                                    frame, pushing, reading.roi_px if self.gps.shown else None,
                                    reading.center_px)
                                and time.monotonic() >= self._stuck_ready_at)
                    self._watch_autodrive(frame, reading, compass)
                    self._watch_danger(frame)
                    lost = self._watch_reflexes(frame, fresh)
                    if self.goal is not None:
                        if blind is None:
                            compass = self._bearing(frame, reading, compass)
                            self._follow_rules(frame, reading, compass, is_stuck)
                    elif not self.danger.held and blind is None and not lost:
                        self._maybe_plan(frame, reading, compass, is_stuck)
                    if self.danger.held:
                        self._break_free()
                    elif (self._macro or self._macro_held) and blind is None:
                        self._run_macro(reading)
                    elif blind == "still":
                        self._cancel_macro()
                        self.pad.release_all()
                        self.steer.reset()
                        self._warm_up_stuck()
                    else:
                        self._apply(reading, compass, is_stuck, frame)
                    self._measure(taken, fresh)
                    quick = self.action not in NEUTRAL or self.danger.held
                    self._check_care_timers()
                    label = "autodriving" if self.autodriving and self.action == "autodrive" else self.action
                    if self.danger.held:
                        label = "breaking free"
                    if time.monotonic() < self._unstuck_until:
                        label = "unstuck_reverse (auto)" if self.action != "unstuck_reverse" else label

                if not players and (self._paused.is_set() or self._stop.is_set()):
                    # Paused or stopped from another thread during this round: it may have pressed something since.
                    self._cancel_macro()
                    self.pad.release_all()

                fps_n += 1
                if t0 - fps_t >= 1.0:
                    fps, fps_n, fps_t = fps_n / (t0 - fps_t), 0, t0
                if self.ride is not None:
                    self._ride_n += 1
                    if self._ride_n % 8:  # the preview can wait
                        self._stop.wait(0.004)
                        continue
                if t0 - shown_t >= 0.95 * SHOW_S:
                    shown_t = t0
                    self._show(frame, reading, compass, fps, label)
                rest = max(0.0, period - (time.monotonic() - t0))
                if self.ride is not None:
                    self._stop.wait(0.004)
                elif not quick or getattr(cap, "wait_new", self._no_event)(rest) is None:
                    self._stop.wait(rest)
        except Exception as exc:
            log.exception("Reflex loop crashed")
            self.cb.log(f"ERROR in reflex loop: {exc!r} - controls released.")
        finally:
            self._cancel_macro()
            self.pad.release_all()  # guaranteed neutral pad on every exit path
            self._close_pools()  # after a crash nobody calls stop()
            try:
                if cap is not None:
                    cap.close()
            except Exception:
                log.exception("The capture could not be closed")
            if self.recorder is not None:
                self.recorder.calls = self.brain.usage.calls
                self.recorder.saved_calls = self.saved_calls
                self.recorder.cost_usd += self.brain.usage.cost_usd
            self.cb.log("Reflex loop stopped; controller released.")
            self.cb.stopped()

    def _watch_pad(self) -> None:
        lost = getattr(self.pad, "lost", False)
        if lost != self._no_pad:
            self._no_pad = lost
            self.cb.log("WARNING: The virtual controller does not answer - no AI calls until it does. If it stays "
                        "like this, press Stop and Start to plug in a new one." if lost else
                        "The virtual controller is back.")
            self._foot_event = None if lost else ("the controller was gone for a while and nobody was driving - look "
                                                  "again")

    def _watch_picture(self, frame: np.ndarray, fresh: bool, now: float, name: str) -> str | None:
        """-> "black" or "still" when the picture says nothing about the game any more, else None."""
        if fresh:
            black = int(frame[::16, ::16].max()) <= 16
            self._black_t = None if not black else self._black_t if self._black_t is not None else now
        if fresh or self._new_t is None or self.action not in MOVING and self._blind != "still":
            self._new_t = now  # a window sends nothing while nothing moves in it, such as in a menu
        blind = ("black" if self._black_t is not None and now - self._black_t > BLACK_S
                 else "still" if now - self._new_t > FROZEN_S else None)
        if blind != self._blind:
            self._blind = blind
            self.cb.log({"black": f"WARNING: The picture from '{name}' is black - controls released. A loading screen "
                                  "passes by itself. Otherwise: is the console on, and HDCP off (PS5: Settings, "
                                  "System, HDMI)?",
                         "still": f"WARNING: No new picture from '{name}' for {FROZEN_S:.0f} s while moving - controls "
                                  "released until one comes.",
                         None: "The picture is back."}[blind])
        return blind

    @staticmethod
    def _no_event(_timeout: float) -> None:
        """For a capture that cannot tell when a new picture comes: keep the even rhythm."""

    def _needs_compass(self, reading) -> bool:
        """While it drives along the route on the minimap, every second picture is enough for the compass."""
        self._compass_turn = not self._compass_turn
        return self._compass_turn or not reading.found or self.action != "follow_gps" or self.turn_round.active

    def _show(self, frame: np.ndarray, reading, compass, fps: float, label: str) -> None:
        """The picture and the numbers for the window."""
        if self.cb.watched():
            # Of another size when the window is resized during a wheelie, where the route is not read.
            fits = self._read_shape in (None, frame.shape)
            shown = draw_overlay(frame, reading, compass) if fits else frame.copy()
            if self.action == "approach":
                draw_target(shown, self._approach_track)
            self.cb.frame(shown)
        u = self.brain.usage
        self.cb.stats({"fps": fps, "gps": reading.found, "gps_color": reading.color,
                       "err": reading.error, "compass": compass.found,
                       "compass_err": compass.error, "action": label, "pad": self.pad.state,
                       "stuck_diff": self.stuck.last_diff,
                       "calls": u.calls, "saved": self.saved_calls, "cost": u.cost_usd, "in": u.input_tokens,
                       "currency": getattr(self.brain, "currency", "$"),
                       "out": u.output_tokens, "cache_read": u.cache_read,
                       "planner_busy": self._pending is not None, "autodriving": self.autodriving,
                       "reflexes": self._reflexes,
                       "delay": self.timing.latest.get("pad", (None,))[0]})

    def _measure(self, taken: float, fresh: bool) -> None:
        """The pad has just been set: note how long that took since the picture arrived."""
        if self._frame_t is not None and fresh:  # a picture used twice was answered the first time
            now = time.monotonic()
            self.timing.add("age", taken - self._frame_t)
            self.timing.add("work", now - taken)
            self.timing.add("pad", now - self._frame_t)
        if self._road_t is not None:
            self.timing.add("road", time.monotonic() - self._road_t)
            self._road_t = None
        line = self.timing.report()
        if line:
            self._reflexes = line
            log.info(line)

    def _warm_up_stuck(self, seconds: float = 4.0) -> None:
        """Forget motion history and ignore 'stuck' for a moment (start, resume, video gaps,
        new driving action) so a car that has not started moving yet is not 'stuck'."""
        self.stuck.reset()
        self._stuck_ready_at = time.monotonic() + seconds

    def _pad_str(self) -> str:
        s = self.pad.state
        return (f"LX {s.lx:+.2f} LY {s.ly:+.2f} RX {s.rx:+.2f} LT {s.lt:.2f} RT {s.rt:.2f} "
                f"buttons {sorted(s.buttons) or '-'}")
