"""Two-tier control loop: fast local reflexes + slow Claude planner.

The reflex loop runs on its own thread at ``fps``; planner calls run on a single
background worker so network latency never stalls steering. Whatever happens
(exception, stop, window lost, emergency) the gamepad is zeroed in ``finally``.
"""

from __future__ import annotations

import logging
import math
import re
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np

from capture import MAX_FPS, encode_jpeg, make_capture
from claude_brain import BrainResult, ClaudeBrain, Decision
from controller import Controller
from explore import MAX_CLUES, Aim, AirWatch, clean_code, code_steps, pick_clues, read_air
from foot import MIN_WALK, ApproachController, TargetTracker, TrackResult, draw_target
from ign_scraper import Guide, combine_guides, relevant_excerpt
from looming import EVERY_S, Looming, Turning
from learned import LearnedSteps, fingerprint, same_screen
from behaviours import CARE_FOR_NEED, BehaviourConfig, CareRule
from cab import Cab, View
from mapindex import Finder, look as map_open
from minimap_icons import HIGH, Spot, destination_ring
from missions import MissionQueue, Target
from places import place_notes
from progress import ProgressStore, normalize
from reflex_timing import ReflexTiming
from reports import SessionRecorder
from goals import Goal, Rules, Seen, others, posture
from homing import Hunt
from autodrive import (BRAKE_AFTER_S, BRAKE_S, CAMERA_WAIT_S, CHECK_S, GONE_S, HANDBRAKE,
                       LEAVE_COMBO, MAX_FAILS, PROMPT_S, RETRY_S, ROLL_GAS, ROUTE_S, SETTLE_S, SLOW, STILL_S,
                       WANT_S, cinematic, combo_text, press_plan, prompt_shown)
from couple import ACTIONS as COUPLE_ACTIONS, Couple
from defence import MASH_S, Danger
from traffic import ASK_S, FOCAL, LOOK_S, LOOK_STANDING_S, Detector, Traffic
from wheelie import Wheelie
from workout import ACTIONS as WORKOUT_ACTIONS, Workout
from vision_gps import (CompassConfig, CompassReading, CompassTracker, GpsTracker, MapSpeed, MinimapConfig, SteeringController,
                        ReflexOutput, RouteAhead, StuckDetector, TurnAround, destination_close, destination_on_minimap, draw_overlay, steering_source)

log = logging.getLogger(__name__)

# OpenCV takes a thread per processor, and they wait busily for each other. Measured on 16 processors with
# 60 pictures/s: 7.6 cores in use with all of them, 1.3 with four, and the answers come sooner.
cv2.setNumThreads(min(4, cv2.getNumberOfCPUs()))

MEMORY = "own memory"  # ``served_by`` of a step repeated from the learned ones
ONE_SHOT = {"interact", "open_map"}
NEUTRAL = ONE_SHOT | {"wait", "complete", "autodrive", "enter_code", "wheelie", "scan", *COUPLE_ACTIONS, *WORKOUT_ACTIONS}
LOOK_DEAD = 0.4  # GTA VI barely turns the camera below this (measured: 0.4 for 0.4 s moves the view by 7 px)


def look_stick(v: float) -> float:
    """Camera stick for a wanted turn of -1..1, so that small turns are visible too."""
    return 0.0 if abs(v) < 0.05 else math.copysign(LOOK_DEAD + (1 - LOOK_DEAD) * min(1.0, abs(v)), v)


AIMED = {"map_cursor", "look", "interact", "talk", "open_map", "reps"}  # judged by their result on the next picture
AIMING = {"study", "defend"}  # keep an animal in the middle of the view, then act
SURFACE_S = 8.0  # swim up for this long, then let the AI look (and go on swimming up until it has)
CLIMB_MAX_S = 30.0  # no answer from the AI for so long: stop pressing for a while
LONG_PRESS = 1.2  # an interact of at least this many seconds holds the button instead of tapping it
# Talking: L2 opens a small list of what to say or do, the button is pressed once the list is there.
TALK_PRESS, TALK_S = 1.0, 2.2
# One gym repetition: triggers down, then up. Faster ones stop counting once the character gets tired.
# Letting go at once is fine with GTA VI's assist setting; without it the weight must be lowered gradually.
REP_DOWN, REP_UP = 1.8, 1.4
MOVING = {"follow_gps", "sprint", "walk", "approach"}  # actions that push the character forward


@dataclass
class AgentConfig:
    objective: str = ""
    window_titles: tuple[str, ...] = ()
    source: str = "window"  # "window" or "card:<device name>"
    game_window: bool = False  # the window is a PC game itself, not a viewer of a console
    open_map_button: str = "BACK"
    autodrive_combo: tuple[tuple[str, float], ...] = (("DPAD_DOWN", 0.7), ("+START", 0.15), ("B", 1.5))
    combo_gap_s: float = 0.6  # pause between buttons of a sequence
    video_crop: tuple[float, float, float, float] | None = None  # None = auto-detect
    fps: float = 24.0  # rounds per second while no new picture comes, and where nothing tells of one
    max_fps: float = MAX_FPS  # pictures per second at most
    planner_interval_s: float = 6.0  # 4-8 s recommended
    min_planner_gap_s: float = 1.5  # floor for event-triggered calls
    # After a press or a push, wait this long before taking the next picture: the stream is late and
    # menus animate, so an earlier picture still shows the screen from before the action.
    settle_s: float = 0.8
    jpeg_quality: int = 75
    dive_button: str = ""  # see GameProfile
    surface_button: str = ""
    study_button: str = ""
    air_bar: tuple[float, float, float, float] | None = None
    auto_unstuck: bool = True
    lost_route_s: float = 1.5  # route gone this long while following -> ask planner (arrived?)
    minimap: MinimapConfig = field(default_factory=MinimapConfig)
    compass: CompassConfig = field(default_factory=CompassConfig)
    stick_dead_zone: float = 0.15  # how much of the left stick's travel the game ignores in a vehicle
    game: str = ""  # guide name of the game ("GTA VI"): which place list fits
    # Fewer AI calls: the interval call is skipped while the route is followed without trouble, a first
    # "stuck" is only answered with a reverse, and an unchanged screen is not asked about again and again.
    save_calls: bool = True
    cruise_check_s: float = 30.0  # even then, look at least this often
    max_cost: float = 0.0  # pause when the run has cost this much, in the AI provider's currency; 0 = no limit
    repeat_learned: bool = True  # use and add to what Leonida learned; the player's own notes always count
    platform: str = ""  # menus look different per platform: learned steps are kept apart
    autodrive_available: bool = True  # False for games that cannot drive themselves (GTA V, Cyberpunk 2077)
    autodrive_faster: int = 0  # R2 presses once the game drives: a faster autodrive
    autodrive_bars: bool = False  # the game's autodrive shows black bars: every step of it can be checked
    struggle_button: str = ""  # breaks free when somebody grabs the character; "" = not known for this game
    run_button: str = "A"  # how to run on foot: tapped all the time, or "L3" (clicked once or twice)
    wheelie: bool = False  # Leonida knows how to ride on the back wheel in this game (wheelie.py)
    scan: bool = False  # ... and how to scan a place with the phone (scan.py)
    couple: bool = False  # ... and the partner menu, kisses and holding hands (couple.py)
    workout: bool = False  # ... and to lift until the game's counter is full (workout.py)
    stream_delay_s: float = 0.0  # from the game to this PC and back: steer and brake for where the vehicle is then
    keep_distance: bool = False  # brake for vehicles and people in front (traffic.py)
    autodrive_long: bool = True  # hand long trips to the game's autodrive without asking the AI


@dataclass
class Callbacks:
    frame: Callable[[np.ndarray], None] = lambda f: None
    watched: Callable[[], bool] = lambda: True  # False: nobody can see the window, so no pictures are drawn
    log: Callable[[str], None] = lambda s: None
    stats: Callable[[dict], None] = lambda d: None
    stopped: Callable[[], None] = lambda: None
    queue_changed: Callable[[], None] = lambda: None


OFFER_S = 1.5  # after L2 is let go, the picture may still show the partner's Square sign
BLACK_S = 1.5  # black for longer than a cut or a door: nothing can be seen, so nothing is pressed
FROZEN_S = 2.0  # driving or walking, and not one new picture: the capture hangs
BUSY_FROZEN_S = 1.0  # the same during a wheelie, a scan, a workout or something with the partner
PROMPT_OLD_S = 0.5  # a prompt that was seen longer ago may be gone
STALE_S = 5.0  # no picture for this long: an answer about the last one is out of date
FAIL_WAIT_S = 60.0  # the longest pause after AI calls that failed one after the other
SHOW_S = 1 / 15  # the window gets a picture and the numbers this often
NOT_HERE_CONFIRMATIONS = 2
# Map moves in a row (opening it, pushing the cursor) without pressing anything or leaving the map.
MAP_WARN = 6  # tell the AI to settle for a place
MAP_LIMIT, MAP_LIMIT_KNOWN = 12, 24  # then give up on the target; more when it is known where it is

_PROVIDER_LABELS = {"claude": "Claude", "openai": "OpenAI", "gemini": "Gemini", "hetzner": "Hetzner",
                    "ollama": "Ollama", "lmstudio": "LM Studio", "custom": "AI"}


def provider_label(brain) -> str:
    """Log label for whoever answers: [Claude], [OpenAI], [Ollama]... (idea from PR #7)."""
    return _PROVIDER_LABELS.get(getattr(brain, "provider", "claude"), "AI")  # consecutive "not_here" reports before a target is given up


class Agent:
    def __init__(self, cfg: AgentConfig, controller: Controller, brain: ClaudeBrain,
                 guide: Guide | None, cb: Callbacks, capture=None, queue: MissionQueue | None = None,
                 store: ProgressStore | None = None, recorder: SessionRecorder | None = None,
                 guide_loader: Callable[[list[str]], Guide | None] | None = None, footage=None,
                 behaviour: BehaviourConfig | None = None, copilot=None,
                 learned: LearnedSteps | None = None, goal: Goal | None = None) -> None:
        """``capture``: an already-open capture (e.g. the GUI preview's) that the agent takes
        over and closes; None opens a new one. Sharing matters for capture cards, which only
        one reader can open at a time.

        ``queue``: targets to work through in order (None/empty = the single ``cfg.objective``).
        ``store``: persistent progress, used to skip what you already have and to record finds.
        ``recorder``: collects events for the session report.
        ``guide_loader``: fetches guide URLs for a target that has none loaded yet (runs on the
        planner worker, never on the reflex loop).
        ``learned``: steps that worked before, repeated without an AI call.
        ``goal``: a simple goal that fixed rules reach (goals.py); then the AI is never asked."""
        self.goal, self._rules = goal, None
        self._goal_t = float("-inf")  # when the rules were asked last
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
        self._macro_kind = "autodrive"  # what the running button sequence is for, see _press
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
        self.aim = Aim()
        self.air = AirWatch()
        self._air_look_t = 0.0
        self._surfacing: float | None = None  # since when Leonida swims up by itself
        self._climb_after = float("-inf")  # it does not start to swim up before this time
        self._climb_asked: float | None = None  # when the AI was asked for a way out, during this climb
        self._guess_used = False  # no meter in this dive, and the AI has taken over from the way up: its decision
        self._clues: list[str] = []  # read in the game since the start, for this target and the next ones
        self._carry: list[str] = []  # clues of earlier sessions that go on to the next target
        self._studied: set[str] | None = None  # animals; None: not loaded yet
        self._no_scene = 0  # answers in a row without ``scene``
        self._codes: dict[str, int] = {}  # code -> times typed for the current objective
        self._typing: str | None = None  # the code that is being typed
        self._half_typed: str | None = None  # a code that was interrupted: some digits may be on the display
        self._held_button: str | None = None  # held down by the current action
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
        self.ride: Wheelie | None = None  # on the back wheel: nothing else is looked at meanwhile
        self._faster_t = float("inf")  # when R2 asks the game's autodrive for more speed
        self.scan: Hunt | None = None  # scanning a place with the phone
        self._ride_n = 0
        self.task: Couple | Workout | Finder | Cab | None = None  # a small state machine that has the pad for a moment
        self._task_key = ""  # the button it keeps down
        self._offer_t = float("-inf")  # a Square sign was an offer until then
        self.traffic = Traffic()  # the vehicle in front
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

    def _reference(self, guide: Guide | None, objective: str) -> str:
        """What the AI gets to read for an objective: the guide's part about it, and the places it names."""
        return "\n\n".join(t for t in (self._own_notes(objective), relevant_excerpt(guide, objective),
                                       place_notes(objective, self.cfg.game)) if t)

    def _own_notes(self, objective: str) -> str:
        if self.learned is None:
            return ""
        name = self.target.name if self.target is not None and self._care is None else ""  # says more than the text
        return self.learned.notes_for(self.cfg.game, f"{name} {objective}", mine_only=not self.cfg.repeat_learned)

    def _write_down(self, goal: str, status: str) -> None:
        """Keep how a goal went, in the AI's own words, for the next time."""
        if self.learned is None or not self.cfg.repeat_learned or self.pad.dry_run or status not in ("collected", "not_found") or self._helped:
            return
        told = [h.partition(": ")[2] for h in self.history[-4:]]
        if self.learned.write_down(self.cfg.game, goal, " | ".join(dict.fromkeys(t for t in told if t)),
                                   status == "collected"):
            self.cb.log("Wrote a note about this goal for next time.")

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
        if self._typing is not None:
            self._half_typed, self._typing = self._typing, None
        self._macro = []
        self._macro_held = []
        self.ride = None
        self.scan = None
        if self.task is not None:
            self.task = None
            self.action, self._action_until = "wait", 0.0  # not started again by itself

    def set_paused(self, paused: bool) -> None:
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
                    self._collect_planner()
                # A PC game in the background may ignore the pad: do not steer blindly or pay for plans.
                behind = self.cfg.game_window and not self.pad.dry_run and not getattr(cap, "in_front", True)
                if behind != in_background:
                    in_background = behind
                    self.cb.log(f"'{cap.source_name}' is not in front: controls released, no AI calls. "
                                "Click the game to go on." if behind else "The game is in front again.")

                self._watch_pad()
                blind = self._watch_picture(frame, fresh, t0, cap.source_name)
                quick = False  # wake up for every new picture
                players = self.copilot is not None and self.copilot.player_has_control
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
                    self._doubt_air()
                    self.steer.reset()
                    self.turn_round.reset()
                    self.look.reset()
                    self._warm_up_stuck()
                    label = "YOU (co-pilot)"
                elif self._paused.is_set():
                    self.pad.release_all()
                    self._doubt_air()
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
                elif self._no_pad:  # and no AI calls for buttons that nobody presses
                    self.pad.release_all()
                    self._cancel_macro()
                    self._doubt_air()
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
                    self._doubt_air()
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
                    self._doubt_air()  # black for so long: a new scene, or a new start on dry land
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
                    if self.goal is not None:
                        if blind is None:
                            compass = self._bearing(frame, reading, compass)
                            self._follow_rules(frame, reading, compass, is_stuck)
                    elif not self.danger.held and blind is None:
                        self._maybe_plan(frame, reading, compass, is_stuck)
                    if self.danger.held:
                        self._break_free()
                    elif (self._macro or self._macro_held) and blind is None and not (
                            self._macro_kind == "code" and self._watch_air(frame, time.monotonic())):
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
            if self.action in {"approach"} | AIMING:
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

    # --------------------------------------------------------------- planner
    def _maybe_plan(self, frame: np.ndarray, reading, compass, is_stuck: bool) -> None:
        now = time.monotonic()
        # "Lost" only when neither the minimap route nor the compass pin is visible (arrived?).
        if reading.found or compass.found or self.turn_round.active or self.action != "follow_gps":
            self._route_lost_since = None
        elif self._route_lost_since is None:
            self._route_lost_since = now
        route_lost = (self._route_lost_since is not None
                      and now - self._route_lost_since > self.cfg.lost_route_s)

        if is_stuck and self.cfg.auto_unstuck and now >= self._unstuck_until and self.action == "follow_gps":
            # Reversing is for vehicles; on foot a stuck character just asks the planner (below).
            self._reverse(now)
            if self.cfg.save_calls and (now - self._auto_reverse_t > 20.0
                                        or 0 < self.turn_round.reverses <= TurnAround.REVERSES):
                is_stuck = False  # a reverse usually does it; the AI is asked when it happens again
                self.saved_calls += 1
            self._auto_reverse_t = now

        # Autodrive hides the minimap; when the route/HUD comes back, autodrive has probably ended.
        hud_back = autodrive_failed = False
        if self.autodriving and not self._reads_bars:  # with black bars: _watch_autodrive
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
                # Not an "interval" call, which is skipped while the game drives: this one must get through.
                self._last_plan_t = max(self._last_plan_t, now - self.cfg.min_planner_gap_s - 0.01)

        if self._pending is not None or now < self._ai_next_t:
            return
        if self._surfacing is not None and self._climb_asked is None and self.air.sees_bar(now):
            return  # on the way up, and the meter tells when it is over
        gap = now - self._last_plan_t
        settled = now >= self._action_until + self.cfg.settle_s
        expired = settled and self.action not in ("follow_gps",)
        reason = None
        happened = is_stuck or route_lost or hud_back or autodrive_failed or self._foot_event
        if gap >= self.cfg.planner_interval_s and not happened:
            reason = "interval"
        elif gap >= self.cfg.min_planner_gap_s and (happened or expired):
            reason = ("autodrive sequence sent but autodrive did not engage" if autodrive_failed
                      else self._foot_event if self._foot_event
                      else "stuck" if is_stuck else "route lost / arrived?" if route_lost
                      else "minimap returned - autodrive ended?" if hud_back else "action finished")
        busy = self.autodriving or self._macro or self._macro_held or (
            self.action in {"approach"} | AIMING and (self._approach is not None or self._approach_start is not None))
        if self._autodrive_event is not None:
            return  # the normal camera comes back first
        if busy and (reason == "interval" or (reason == "action finished" and self.action not in {"approach"} | AIMING)):
            # While the game drives or the approach runs, check back when it ends.
            reason = "still autodriving?" if self.autodriving and gap >= CHECK_S else None
        if reason == "interval" and not settled and self.action in AIMED:
            reason = None  # a picture taken mid-push shows a position that is already wrong
        if reason is None:
            return
        event = reason not in ("interval", "action finished")
        if not event and (is_stuck or route_lost):  # after a long gap the AI should still read what happened
            event, reason = True, "stuck" if is_stuck else "route lost / arrived?"
        if self.cfg.save_calls and not self.pad.dry_run and not event and self._not_needed(frame, now, gap):
            if now - self._saved_t >= self.cfg.planner_interval_s:
                self._saved_t = now
                self.saved_calls += 1
            return
        self._saved_t = now
        self._last_plan_t = now
        if self._recall(frame):
            self._foot_event = None
            return
        spent = self._spent() - self._cost_from
        if self.cfg.max_cost > 0 and spent >= self.cfg.max_cost:
            self._over_budget = True
            self.cb.log(f"Paused: this run has cost {getattr(self.brain, 'currency', '$')}{spent:.2f} (estimate), the limit "
                        "in the AI tab is reached. Resume allows the same amount again.")
            self.set_paused(True)
            return
        self._foot_event = None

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
        if self.cfg.struggle_button:
            telemetry += f"\n- police: {self.danger.wanted}"
        if self.cfg.wheelie:
            telemetry += "\n- wheelie_available: True"
        if self.cfg.scan:
            telemetry += "\n- scan_available: True"
        if self.cfg.couple:
            telemetry += "\n- partner_available: True"
        if self.cfg.workout:
            telemetry += "\n- workout_available: True"
        if self.pad.dry_run:
            telemetry += ("\n- dry_run: True (no input reaches the game; the screen will not react to your "
                          "actions - that is expected, not a failed press)")
        if self.action == "approach" and self._approach_track is not None:
            t = self._approach_track
            telemetry += (f"\n- approach_target: {'tracked' if t.found else 'not visible'} at x {t.x:.2f}, "
                          f"y {t.y:.2f} of the frame")
        if self.behaviour.current_character:
            telemetry += f"\n- playing_as: {self.behaviour.current_character}"
        if self._care is not None:
            telemetry += (f"\n- detour: {self._care.label} - when the game shows it is done, report "
                          "target_status collected_now; the paused objective resumes after it")
        elif self.target is not None and self.queue is not None:
            idx = self.queue.targets.index(self.target) + 1
            telemetry += (f"\n- target: {idx}/{len(self.queue)} '{self.target.name}' ({self.target.kind})"
                          + (f"\n- target_location: {self.target.location_hint}" if self.target.location_hint else "")
                          + (f"\n- target_done_signal: {self.target.completion_signal}"
                             if self.target.completion_signal else "")
                          + (f"\n- target_character: {self.target.character}" if self.target.character else "")
                          + (f"\n- not_here_reports: {self._not_here}/{NOT_HERE_CONFIRMATIONS}"
                             if self._not_here else ""))
        telemetry += self._world_telemetry(now)
        if self._map_moves >= MAP_WARN:
            telemetry += (f"\n- map_search: {self._map_moves} map moves in a row without a destination. Stop scanning: "
                          "set the destination on the nearest place or area that the guide, notes or places name, "
                          "or report target_status not_here if none of them says where it is")
        self._pending_jpeg = jpeg
        self._pending_frame = frame.copy()
        self._pending = self._pool.submit(self._decide, jpeg, self.cfg.objective, telemetry, list(self.history))

    def _reverse(self, now: float) -> None:
        self._unstuck_until = now + 1.5
        if self.turn_round.active:
            self.turn_round.reverses += 1
        self._unstuck_dir = -1.0 if self.pad.state.lx >= 0 else 1.0
        self.stuck.reset()
        self.cb.log("Reflex: stuck detected -> auto reverse 1.5 s")

    # ------------------------------------------------------------- goals without AI (goals.py)
    def _too_late(self, now: float) -> bool:
        """End a map, a cab ride, a workout or a scan that takes longer than the rules allow."""
        if self._rules is None or self.scan is None and self.task is None:
            return False
        self._goal_t = now
        why = self._rules.late(now)
        if why:
            self._cancel_macro()
            self.pad.release_all()
            self._ended = False, why
        return bool(why)

    def _follow_rules(self, frame: np.ndarray, reading, compass, is_stuck: bool) -> None:
        """What ``_maybe_plan`` is for the AI: decide what comes next, here by fixed rules and in every round."""
        now = time.monotonic()
        again, self._goal_t = now - self._goal_t > 1.0, now
        if self._rules is None or self._rules.done:  # done: Resume tries it again
            self._rules, again = Rules(self.goal, now, self.pad.dry_run), False
            self._told.clear()
            self._ended, self._stopping = None, False
            self.cb.log(f"Goal without AI: {self.goal.text}.")
        rules = self._rules
        driven = bool(self.autodriving or self._macro or self._macro_held or self._cinema or self._autodrive_event)
        if self._stopping and not driven:
            self._stopping = False
            self._brake_t, self._foot_brake, self._slowed = now, 0.0, False
            self._map_speed.reset()
        looked = self._look_where(frame, reading, now) if rules.looking else None
        cab = View(frame) if rules.looking and not driven else None
        do = rules.update(Seen(looked=looked, blind="blind" in self._told, minimap=self.gps.shown,
                               on_the_map=(rules.looking and self.goal.find is not None and now - self._came_t < Finder.still_s
                                           and map_open(frame) is not None),
                               route=reading.found, pin=compass.found,
                               **self._destination(frame, reading, now),
                               beside="beside" in self._told, arrived="arrived" in self._told,
                               lost_way="lost way" in self._told, busy=driven,
                               passenger=cab is not None and cab.driver, phone=cab is not None and cab.phone != "",
                               braking=self._stopping or self._brake_t is not None,
                               stuck=is_stuck and self.action in ("follow_gps", "walk") and now >= self._unstuck_until,
                               held=self.danger.held, police=self.danger.wanted, again=again, ended=self._ended), now)
        self._told -= {"beside", "lost way"}
        for line in rules.log:
            self.cb.log(line)
        rules.log.clear()
        if do in ("drive", "walk"):
            action = "follow_gps" if do == "drive" else "walk"
            if self.action != action:
                self.action, self.decision, self._action_until = action, None, 0.0
                self._told.discard("arrived")
                self._warm_up_stuck()
            elif is_stuck and do == "drive" and now >= self._unstuck_until:
                self._reverse(now)
        elif do in ("work", "scan", "map", "cab"):
            self.pad.release_all()
            self._ended, self.action = None, do
            if do == "scan":
                self.scan = Hunt(now, self.pad.rumble)
            elif do == "map":
                self._task_key = ""
                self.task = Finder(self.goal.find, now, self.cfg.open_map_button, others(self.goal.find))
            elif do == "cab":
                self._task_key = ""
                self.task = Cab(now)
            else:
                self._task_key = ""
                self.task = Workout(self.goal.exercise, now)
        elif do in ("wait", "brake", "look"):
            if self.action != "wait":
                self.steer.reset()
            self.action, self._action_until, self.autodriving = "wait", 0.0, False
            self._stopping |= do == "brake"
        if rules.done:
            self._goal_over(rules.ok, rules.why)

    def _look_where(self, frame: np.ndarray, reading, now: float) -> str | None:
        """Ask the car recognition whether the character is on foot or in a vehicle; a new answer, or None."""
        boxes = self._look_around(frame, reading, now)
        return None if boxes is None else posture(boxes)

    def _look_around(self, frame: np.ndarray, reading, now: float) -> list | None:
        """The people and vehicles in the picture, from the car recognition; None: no new answer."""
        done = None
        if self._where is not None and self._where.done():
            done, self._where = self._where, None
        if self._where is None and now - self._where_t >= 0.2:
            self._where_t = now
            self._where = self._look_pool.submit(self._see_boxes, frame.copy(), reading.roi_px if self.gps.shown else None)
        if done is None:
            return None
        try:
            return done.result()
        except Exception as exc:  # noqa: BLE001 - then it is not clear, and the rules stop
            log.warning("The car recognition failed: %r", exc)
            self._told.add("blind")
            return None

    def _see_boxes(self, frame: np.ndarray, hide) -> list:
        if self._eyes is None:
            self._eyes = Detector()
        return self._eyes(frame, hide)

    def _destination(self, frame: np.ndarray, reading, now: float) -> dict[str, bool]:
        if not self.gps.shown:
            self._on_map = self._near = False
        elif now - self._place_t >= 0.2:
            self._place_t = now
            self._on_map, self._near = destination_on_minimap(frame, reading), destination_close(frame, reading)
        ring = self._ring
        return {"on_map": self._on_map or ring is not None and ring.inside,
                "near": self._near or ring is not None and ring.inside and math.hypot(ring.dx, ring.dy) < 0.065 * HIGH}

    def _bearing(self, frame: np.ndarray, reading, compass) -> CompassReading:
        """A place with an icon of its own has a ring instead of the drop. On foot no route leads there, so when the
        compass does not have it, the ring on the minimap says where it is."""
        now = time.monotonic()
        drives = self._rules is not None and self._rules.vehicle and not self._rules.looking
        if not self.gps.shown or drives or self.goal.kind not in ("marker", "place"):
            self._ring = None
        elif now - self._ring_t >= 0.2:
            self._ring_t, self._ring = now, destination_ring(frame, reading)
        if self._ring is None or compass.found:
            return compass
        error = max(-1.0, min(1.0, math.degrees(self._ring.side) / 83))  # as on the bar
        return CompassReading(True, error, None, compass.roi_px, compass.center_x_px, "teal")

    def _goal_over(self, ok: bool, why: str) -> None:
        self.cb.log(f"{'DONE' if ok else 'STOPPED'}: {self.goal.text}: {why}. No AI was asked."
                    + ("" if ok or self.pad.dry_run else " Resume tries it again."))
        if self.recorder is not None and not self.pad.dry_run:
            self.recorder.add("collected" if ok else "not_found", self.goal.text, why)
        self._told.clear()
        self.set_paused(True)

    @property
    def _asks(self) -> str:
        return "asking the AI" if self.goal is None else "looking what to do"

    def _spent(self) -> float:
        """What this run has cost so far, with the guides that were read by the AI."""
        return self.brain.usage.cost_usd + (self.recorder.cost_usd if self.recorder is not None else 0.0)

    def _ai_failed(self) -> None:
        """No network, a wrong key, no credit: ask less and less often instead of every other second."""
        self._ai_fails += 1
        self._ai_next_t = time.monotonic() + min(FAIL_WAIT_S, 2.0 ** min(self._ai_fails, 10))

    def _not_needed(self, frame: np.ndarray, now: float, gap: float) -> bool:
        """Nothing happened since the last answer that the AI would have to look at."""
        if self.danger.wanted:
            return False
        if self.action == "follow_gps":
            return gap < self.cfg.cruise_check_s  # a route that is really gone is an event; a flicker is not
        if self.action == "wait" and not self.air.underwater and now < self._action_until:
            return True  # the AI said how long, for example during a cab ride where every picture is different
        if self.action == "wait" and not self.air.underwater and self._asked_screen is not None and gap < self._wait_gap:
            if now - self._wait_look_t < 0.5:
                return True
            self._wait_look_t = now
            return same_screen(self._asked_screen, fingerprint(frame))
        return False

    def _recall(self, frame: np.ndarray) -> bool:
        """Repeat a step that worked on this very screen before, instead of asking the AI."""
        if self.learned is None or not self.cfg.repeat_learned or self.pad.dry_run or self._surfacing is not None:
            return False
        if self._episode is None:
            self._episode = self.learned.begin(f"{self.cfg.game}|{self.cfg.platform}", self.cfg.objective)
        d = self.learned.recall(self._episode, fingerprint(frame))
        if d is None:
            return False
        self.saved_calls += 1
        self._pending_jpeg, self._pending_frame = None, None
        self._pending = Future()
        self._pending.set_result(BrainResult(d, 0.0, 0.0, 0, 0, MEMORY))
        return True

    def _end_episode(self, done: bool) -> None:
        ep, self._episode = self._episode, None
        if ep is None or self.learned is None:
            return
        new = self.learned.finish(ep, done)
        if new:
            self.cb.log(f"Learned {new} step(s) for next time.")

    def _decide(self, jpeg: bytes, objective: str, telemetry: str, history: list[str]) -> BrainResult:
        """Planner worker: load the current target's guide first if it is missing, then ask Claude."""
        t = self.target
        if (t is not None and t.guide is None and t.guide_urls and self.guide_loader is not None
                and id(t) not in self._guide_tried):
            self._guide_tried.add(id(t))  # one attempt per target: fetches can cost Claude calls
            try:
                t.guide = self.guide_loader(t.guide_urls)
            except Exception as exc:  # noqa: BLE001 - run on screen + objective only
                self.cb.log(f"Guide for '{t.name}' could not be loaded: {exc}")
            if t.guide is None:
                self.cb.log(f"No guide for '{t.name}' - working from the screen and the objective.")
            if t is self.target:
                self.guide_excerpt = self._reference(t.guide or self.guide, objective)
                if t.guide is not None:
                    self.cb.log(f"Guide loaded for '{t.name}': {t.guide.title}")
                    if self.recorder is not None:
                        self.recorder.add_guide(t.guide.title, t.guide.url)
            if t.guide is not None and self.queue is not None:
                for other in self.queue.targets:  # same page: do not fetch it again for every target
                    if other.guide is None and other.guide_urls == t.guide_urls:
                        other.guide = t.guide
        excerpt = self.guide_excerpt
        if self._stop.is_set():  # while the guide was loading: nobody needs the answer any more
            return BrainResult(None, 0.0, 0.0, 0, 0, "", "stopped")
        result = self.brain.decide(jpeg, objective, excerpt, telemetry, history)
        if self.footage is not None:
            try:
                self.footage.record(jpeg, objective, excerpt, telemetry, history, result,
                                    target=t.name if t is not None else "")
            except OSError as exc:
                self.cb.log(f"Footage recording stopped: {exc}")
                self.footage = None
        return result

    # ---------------------------------------------------------------- targets
    def _activate_next(self) -> bool:
        """Move to the next pending target (skipping recorded ones). False when none is left."""
        if self.queue is None:
            return False
        target, skipped = self.queue.advance(self.store)
        for t in skipped:
            self.cb.log(f"Skipping '{t.name}': already collected ({t.note}).")
            if self.recorder is not None:
                self.recorder.add("already_collected", t.name, t.note)
        self.target = target
        self._episode, self._wait_gap, self._helped = None, 0.0, False
        self._map_moves = 0
        self._codes = {}
        self._not_here = 0
        self.cb.queue_changed()
        if target is None:
            return False
        self.cfg.objective = target.objective
        if self._keeps_facts:  # the note may be one target and the safe the next, perhaps in another session
            for clue in pick_clues(self._carry + self._clues):
                self.learned.add_fact(self.cfg.game, "clue", target.name, clue)
        self._carry = []
        self.guide_excerpt = self._reference(target.guide or self.guide, target.objective)
        if target.guide is not None and self.recorder is not None:
            self.recorder.add_guide(target.guide.title, target.guide.url)
        self.history.clear()
        self.action = "wait"
        self._action_until = 0.0
        self.autodriving = False
        self._autodrive_failed = False
        self._cancel_macro()
        self._half_typed = None  # another target, another lock
        self.pad.release_all()
        done, total = sum(t.finished for t in self.queue.targets), len(self.queue)
        self.cb.log(f"TARGET {done + 1}/{total}: {target.name}\n  {target.objective}")
        self._ensure_character(target.character)
        return True

    # ------------------------------------------------------- care and characters
    def _check_care_timers(self) -> None:
        """Timed detours (``every_min`` > 0): start one when its interval has passed."""
        if self._care is not None or self._paused.is_set() or self.goal is not None:  # a detour needs the AI
            return
        now = time.monotonic()
        for rule in self.behaviour.enabled_care():
            if rule.every_min > 0 and now - self._care_last.get(rule.key, self._care_clock) >= rule.every_min * 60:
                self._start_care(rule, f"every {rule.every_min:g} min", None)
                return

    def _start_care(self, rule: CareRule, reason: str, jpeg: bytes | None) -> bool:
        """Pause the current objective for a detour (sleep / eat / gym); it resumes afterwards."""
        if self._care is not None:
            return False
        last = self._care_last.get(rule.key)
        if last is not None and time.monotonic() - last < self.behaviour.care_cooldown_min * 60:
            return False
        self._care = rule
        self._care_not_here = 0
        self._care_saved = (self.cfg.objective, self.guide_excerpt, list(self.history), self._episode)
        self._episode = None
        paused = self.target.name if self.target is not None else self.cfg.objective
        self.cfg.objective = rule.objective
        self.guide_excerpt = self._own_notes(rule.objective)
        self._helped = False
        self.history.clear()
        self._reset_motion()
        self.cb.log(f"DETOUR: {rule.label} ({reason}) - pausing '{paused}'")
        if self.recorder is not None:
            self.recorder.add("care", rule.label, reason, jpeg)
        return True

    def _finish_care(self, outcome: str) -> None:
        rule, self._care = self._care, None
        if rule is None:
            return
        self._care_last[rule.key] = time.monotonic()
        self._end_episode(outcome == "done")
        if outcome == "done":
            self._write_down(rule.objective, "collected")
        self._helped = True  # the detour is in between: too little is known about the rest
        if self._care_saved is not None:
            self.cfg.objective, self.guide_excerpt, self.history, self._episode = self._care_saved
            self._care_saved = None
        self._reset_motion()
        self.cb.log(f"Detour '{rule.label}' {outcome} - resuming: {self.cfg.objective}")

    def _reset_motion(self) -> None:
        self._map_moves = 0
        self._wait_gap = 0.0
        self.action = "wait"
        self._action_until = 0.0
        self.autodriving = False
        self._autodrive_want = self._autodrive_event = None
        self._cancel_macro()
        self.pad.release_all()

    def _ensure_character(self, name: str) -> None:
        """Switch to the character a guide step needs, with the sequence set in the Behaviour tab."""
        b = self.behaviour
        if not name or not b.auto_switch or name.strip().lower() == b.current_character.strip().lower():
            return
        ch = b.character(name)
        if ch is None or not ch.switch_combo:
            self.cb.log(f"This step needs {name}, but no switch sequence is set for them - switch yourself "
                        "or add it in the Behaviour tab.")
            return
        from profiles import parse_combo
        try:
            steps = parse_combo(ch.switch_combo)
        except ValueError as exc:
            self.cb.log(f"Switch sequence for {ch.name} is invalid: {exc}")
            return
        self._reset_motion()
        self._macro = press_plan(steps, self.cfg.combo_gap_s)
        self._macro_kind = "switch"
        self._macro_next_t = time.monotonic()
        self.cb.log(f"Switching character: {b.current_character or '?'} -> {ch.name} ("
                    + combo_text(steps) + ")")
        b.current_character = ch.name
        if self.recorder is not None:
            self.recorder.add("switch", ch.name, f"for '{self.target.name}'" if self.target else "")

    def _finish_target(self, status: str, note: str, jpeg: bytes | None) -> None:
        """Close the current target (or the single objective) and move on / pause."""
        self._end_episode(status == "collected")
        name = self.target.name if self.target is not None else self.cfg.objective
        self._write_down(name, status)
        self._carry = pick_clues([t for _, t in self.learned.facts(self.cfg.game, "clue", name)], MAX_CLUES // 2) \
            if self._keeps_facts else []
        if self._keeps_facts and status in ("collected", "already_collected"):
            self.learned.forget_facts(self.cfg.game, "clue", name)  # done; in another playthrough they may differ
        kind = self.target.kind if self.target is not None else "collectible"
        if self.store is not None:
            how = {"collected": "agent", "already_collected": "already"}.get(status, "agent")
            self.store.mark(name, status=status, how=how, kind=kind, note=note,
                            uid=self.target.uid if self.target is not None else "")
        self._seen_toasts.add(normalize(name))
        if self.recorder is not None:
            self.recorder.add(status, name, note, jpeg)
        label = {"collected": "COLLECTED", "already_collected": "ALREADY COLLECTED - moving on",
                 "not_found": "NOT FOUND - giving up on it"}.get(status, status)
        self.cb.log(f"{label}: {name}" + (f" ({note})" if note else ""))
        if self.queue is None:
            self.cb.log("Objective finished - pausing agent.")
            self.set_paused(True)
            return
        self.queue.finish_active(status, note)
        if not self._activate_next():
            self.cb.log("All targets in the queue are finished - pausing agent.")
            self.set_paused(True)

    def _record_sightings(self, d: Decision, jpeg: bytes | None) -> bool:
        """Log pickups/trophies read from on-screen toasts. Returns True if the current target was
        among the pickups."""
        current = normalize(self.target.name) if self.target is not None else None
        hit_current = False
        for name in d.pickups_seen:
            key = normalize(name)
            if not key or key in self._seen_toasts:
                continue  # the same toast stays on screen for several frames
            if current is not None and key == current:
                hit_current = True
                continue
            self._seen_toasts.add(key)
            is_new = True
            queued = self.queue.match_pending(name) if self.queue is not None else None
            if self.store is not None:
                _, is_new = self.store.mark(name, "collected", how="incidental", uid=queued.uid if queued else "")
            if queued is not None:
                queued.status, queued.note = "collected", "picked up on the way"
                self.cb.queue_changed()
            if is_new:
                self.cb.log(f"Picked up on the way: {name}" + (" (it was queued - will skip it)" if queued else ""))
                if self.recorder is not None:
                    self.recorder.add("incidental", name, "noticed while doing something else", jpeg)
        for name in d.trophies_seen:
            key = "trophy " + normalize(name)
            if not normalize(name) or key in self._seen_toasts:
                continue
            self._seen_toasts.add(key)
            is_new = True
            if self.store is not None:
                _, is_new = self.store.mark(name, "unlocked", how="agent", kind="trophy")
            if is_new:
                self.cb.log(f"TROPHY / ACHIEVEMENT: {name}")
                if self.recorder is not None:
                    self.recorder.add("trophy", name, "", jpeg)
        return hit_current

    def _collect_planner(self) -> None:
        if self._blind is not None:
            self._pending = None  # nobody knows what its button would do now
        fut = self._pending
        if fut is None or not fut.done():
            return
        self._pending = None
        jpeg, self._pending_jpeg = self._pending_jpeg, None
        seen, self._pending_frame = self._pending_frame, None
        try:
            res = fut.result()
        except Exception as exc:
            self.cb.log(f"Planner crashed: {exc!r}")
            self._ai_failed()
            return
        cur = getattr(self.brain, "currency", "$")
        cost = f"{cur}{res.call_cost_usd:.4f} ({res.in_tokens} in / {res.out_tokens} out, {res.latency_s:.1f}s)"
        who = provider_label(self.brain)
        if res.decision is None:
            self.cb.log(f"[{who}] no decision - {res.error}  {cost}")
            self._ai_failed()
            return
        self._ai_fails = 0
        d = res.decision
        remembered = res.served_by == MEMORY
        if self._paused.is_set() or self._stop.is_set():
            self.cb.log(f"[{who}] decision '{d.action}' discarded (paused).")
            return
        if self._macro or self._macro_held:
            if self._macro_kind != "autodrive":
                self.cb.log(f"[{who}] decision '{d.action}' discarded (a button sequence is running).")
                return
            if d.action not in ("wait", "autodrive"):  # else the rest of it would be pressed later
                self._cancel_macro()
                self.pad.release_all()
        if not remembered and seen is not None:
            screen = fingerprint(seen)
            again = d.action == "wait" and self._wait_gap > 0 and self._asked_screen is not None \
                and same_screen(self._asked_screen, screen)
            self._wait_gap = 0.0 if d.action != "wait" else min(self.cfg.cruise_check_s, 2 * self._wait_gap) \
                if again else self.cfg.planner_interval_s
            self._asked_screen = screen
            if self._episode is not None and self._surfacing is None:  # else it is not carried out
                self.learned.observe(self._episode, screen, d)
        self.decision = d
        if d.action == "fight":
            why = ("fighting back is switched off" if not self.behaviour.fight_back
                   else "not against the police" if self.danger.wanted
                   else "" if "hostile_npc" in d.hazards_seen else "nobody is attacking")
            if why:
                self.cb.log(f"No fight: {why}. Getting away instead.")
                d.action = "sprint"
            d.hold_seconds = min(d.hold_seconds, 4.0)
        if d.action == "wheelie":
            why = ("not known for this game" if not self.cfg.wheelie else "this is a dry run" if self.pad.dry_run
                   else "not with the police around" if self.danger.wanted
                   else "somebody or something is in the way" if d.hazards_seen else "")
            if why:
                self.cb.log(f"No wheelie: {why}.")
                d.action = "wait"
        if d.action == "scan":
            why = ("not known for this game" if not self.cfg.scan else "this is a dry run" if self.pad.dry_run
                   else "not with the police around" if self.danger.wanted
                   else "somebody is a danger here" if "hostile_npc" in d.hazards_seen else "")
            if why:
                self.cb.log(f"No scan: {why}.")
                d.action = "wait"
        if d.action in COUPLE_ACTIONS:
            why = ("not known for this game" if not self.cfg.couple else "this is a dry run" if self.pad.dry_run
                   else "not with the police around" if self.danger.wanted
                   else "somebody is a danger here" if "hostile_npc" in d.hazards_seen
                   else "something is in the way" if d.action == "partner_hands" and d.hazards_seen else "")
            if why:
                self.cb.log(f"No {d.action}: {why}.")
                d.action = "wait"
        if d.action in WORKOUT_ACTIONS:
            why = ("not known for this game" if not self.cfg.workout else "this is a dry run" if self.pad.dry_run
                   else "not with the police around" if self.danger.wanted else "")
            if why:
                self.cb.log(f"No {d.action}: {why}.")
                d.action = "wait"
        if d.action in MOVING and self.action != d.action:
            self._warm_up_stuck()
        self._approach = self._approach_track = self._approach_start = None
        self._hold_only(None)
        self.aim.reset()
        self._see_scene(d)
        self._air_first(d)
        if d.action in AIMING and not self._may_aim(d, seen):
            d.action = "wait"
        if d.action in {"approach"} | AIMING:
            if seen is None:
                d.action = "walk"
            else:  # start from the very frame the AI pointed in; it is matched to the live picture
                self._approach_start = (seen, d.target_x, d.target_y)
        if d.action not in ("autodrive", "wait") and self.autodriving:
            self.autodriving = False
            self.cb.log("Autodrive considered finished.")
        before, self.action = self.action, d.action
        if d.action != "autodrive":
            self._autodrive_want = None
        self._action_start = time.monotonic()
        if d.action == "talk":
            d.hold_seconds, self._said = TALK_S, d.button == "none"
        self._action_until = self._action_start + d.hold_seconds
        self.history.append(f"{d.action}: {d.progress_note}")
        self.history[:] = self.history[-12:]
        served = f" via {res.served_by}" if res.served_by and res.served_by != self.brain.model else ""
        head = "[Own memory] free: this worked here before" if remembered else f"[{who}{served}] {cost}"
        self.cb.log(f"{head}\n  OBSERVE: {d.observation}\n  REASON:  {d.reasoning}\n"
                    f"  ACTION:  {d.action} button={d.button} hold={d.hold_seconds:.1f}s speed={d.speed:.2f}"
                    + (f" stick=({d.stick_x:+.2f},{d.stick_y:+.2f}) zoom={d.zoom:+.2f}" if d.action == "map_cursor" else "")
                    + (f" stick=({d.stick_x:+.2f},{d.stick_y:+.2f})" if d.action in ("look", "walk") else "")
                    + (f" target=({d.target_x:.2f},{d.target_y:.2f})" if d.action in {"approach"} | AIMING else "")
                    + "\n"
                    f"  NOTE:    {d.progress_note}"
                    + (f"\n  TARGET:  {d.target_status}" if d.target_status != "working" else ""))
        hit_current = self._record_sightings(d, jpeg)
        if self._care is not None:  # on a detour: its own completion rules, the guide waits
            if d.target_status in ("collected_now", "already_collected") or d.action == "complete":
                self._finish_care("done")
                return
            if d.target_status == "not_here":
                self._care_not_here += 1
                if self._care_not_here >= NOT_HERE_CONFIRMATIONS:
                    self._finish_care("given up (nowhere suitable found)")
                    return
        else:
            for need in d.needs_seen:
                rule = self.behaviour.care.get(CARE_FOR_NEED.get(need, ""))
                if rule is not None and rule.enabled and self._start_care(rule, f"the game shows: {need}", jpeg):
                    return
        if self._care is None and (hit_current or d.target_status == "collected_now" or d.action == "complete"):
            self._finish_target("collected", "", jpeg)
            return
        if self._care is None and d.target_status == "already_collected":
            self._finish_target("already_collected", d.observation[:200], jpeg)
            return
        if self._care is None and d.target_status == "not_here":
            self._not_here += 1
            if self._not_here >= NOT_HERE_CONFIRMATIONS:
                self._finish_target("not_found", d.observation[:200], jpeg)
                return
        else:
            self._not_here = 0
        if not remembered and self._map_search_over(d, jpeg):
            return
        if d.action == "autodrive" and not self.cfg.autodrive_available:
            self.cb.log("This game has no autodrive - following the GPS instead.")
            self.action = "follow_gps"
            self._warm_up_stuck()
        elif d.action == "autodrive" and self.danger.wanted:
            self.cb.log("The game's autodrive is too calm for a police chase - driving itself.")
            self.action = "follow_gps"
            self._warm_up_stuck()
        elif d.action == "autodrive" and self._autodrive_failed:
            self.cb.log("Autodrive already failed this run - following the GPS instead.")
            self.action = "follow_gps"
            self._warm_up_stuck()
        elif d.action == "autodrive" and not self.autodriving and not self._macro:
            if self.pad.dry_run:
                self._start_autodrive()
            else:  # the game only takes over a vehicle that already moves
                self.action = "follow_gps"
                if before != "follow_gps":
                    self._warm_up_stuck()
                if self._autodrive_want is None:
                    self._autodrive_want = time.monotonic()
                    self.cb.log("Autodrive: getting the vehicle rolling first.")
        elif d.action == "enter_code":
            self._enter_code(d)
        elif d.action == "wheelie":
            self.pad.release_all()
            self.ride, self._ride_n = Wheelie(time.monotonic()), 0
            self.cb.log("Wheelie: rolling off, then up on the back wheel. No AI calls until it is over.")
        elif d.action == "scan":
            self.pad.release_all()
            self.scan = Hunt(time.monotonic(), self.pad.rumble)
            self.cb.log("Scan: opening the phone's scan camera. No AI calls until it is over.")
        elif d.action in COUPLE_ACTIONS:
            self.pad.release_all()
            self.look.reset()
            self._task_key = ""
            self.task = Couple(d.action, time.monotonic(), d.hold_seconds, (d.stick_x, d.stick_y))
        elif d.action in WORKOUT_ACTIONS or (d.action == "reps" and self.cfg.workout):
            self.pad.release_all()
            self._task_key = ""
            self.task = Workout(d.action, time.monotonic(), d.hold_seconds)
        elif d.action in ONE_SHOT:
            btn = (self.cfg.open_map_button if d.action == "open_map"
                   else (d.button if d.button != "none" else "DPAD_RIGHT"))
            self.pad.release_all()
            held = d.action == "interact" and d.hold_seconds >= LONG_PRESS
            seconds = min(2.0, d.hold_seconds) if held else 0.15
            if self._cinema:
                self._press((*LEAVE_COMBO, (btn, seconds)), "leave")
            else:
                self.pad.tap(btn, seconds)

    def _map_search_over(self, d: Decision, jpeg: bytes | None) -> bool:
        """Count map moves; True when the search went on for too long and the objective was dropped."""
        if d.action not in ("map_cursor", "open_map"):
            if d.action not in ("wait", "look"):  # neither presses anything nor leaves the map
                self._map_moves = 0
            return False
        self._map_moves += 1
        known = (self._care is None and self.target is not None and self.target.location_hint) \
            or place_notes(self.cfg.objective, self.cfg.game)
        if self._map_moves < (MAP_LIMIT_KNOWN if known else MAP_LIMIT):
            return False
        why = f"{self._map_moves} map moves without finding a destination"
        self._map_moves = 0
        self.pad.release_all()
        if self.pad.dry_run:  # says nothing about the target: the map cannot move
            self.cb.log(f"Paused to save AI calls: {why}. In a dry run the map does not react.")
            self.set_paused(True)
        elif self._care is not None:
            self._finish_care(f"given up ({why})")
        else:
            self.cb.log("Tip: add where it is to the objective, or as a note in the AI tab (Notes…).")
            self._finish_target("not_found", why, jpeg)
        return True

    # --------------------------------------------------------------- actions
    def _apply(self, reading, compass, is_stuck: bool, frame: np.ndarray | None = None) -> None:
        now = time.monotonic()
        speed = self.decision.speed if self.decision else 0.8
        if now < self._unstuck_until or (self.action == "unstuck_reverse" and now < self._action_until):
            self.pad.set_axes(lx=self._unstuck_dir * 0.8, ly=0.0, rx=0.0, ry=0.0, rt=0.0, lt=0.9)
            return
        if self._watch_air(frame, now):
            return
        act = self.action
        if act == "swim":
            d, going = self.decision, now < self._action_until
            self._hold_only(d.button if going and d.button != "none" else None)
            self.pad.set_axes(lx=d.stick_x if going else 0.0, ly=d.stick_y if going else 0.0,
                              rx=0.0, ry=0.0, lt=0.0, rt=0.0)
            return
        if act in AIMING:
            self._apply_aim(frame, now)
            return
        if act == "unstuck_reverse":  # finished -> resume following
            self.action = act = "follow_gps"
        if act in NEUTRAL and self._brake_t is not None:  # autodrive ended on the way: stop, along the route
            lx = self.steer.update(reading.for_vehicle(), 0.5).steer if reading.found else 0.0
            self.pad.set_axes(lx=lx, ly=0.0, rx=0.0, ry=0.0, lt=self._foot_brake, rt=0.0)
            return
        if act in NEUTRAL:  # autodrive: hands off, any stick input would cancel it; only R2 asks for more speed
            t = now - self._faster_t
            faster = (act == "autodrive" and self.autodriving and 0 <= t < 0.6 * self.cfg.autodrive_faster
                      and t % 0.6 < 0.2)
            self.pad.set_axes(lx=0.0, ly=0.0, rx=0.0, ry=0.0, lt=0.0, rt=float(faster))
            return
        if act == "map_cursor":
            d = self.decision
            if d is not None and now < self._action_until:
                self.pad.set_axes(lx=d.stick_x, ly=d.stick_y, rx=0.0, ry=0.0,
                                  rt=max(0.0, d.zoom), lt=max(0.0, -d.zoom))
            else:
                self.pad.set_axes(lx=0.0, ly=0.0, rx=0.0, ry=0.0, lt=0.0, rt=0.0)
            return
        if act == "talk":
            if self.pad.state.lt < 0.5:
                self._l2_t = now
            self.pad.set_axes(lx=0.0, ly=0.0, rx=0.0, ry=0.0, lt=float(now < self._action_until), rt=0.0)
            # Not later: after a pause L2 is up, and the button would do something else.
            if not self._said and TALK_PRESS <= now - self._l2_t and now < self._action_until:
                self._said = True
                self.pad.tap(self.decision.button, 0.12)
            return
        if act == "reps":
            down = now < self._action_until and (now - self._action_start) % (REP_DOWN + REP_UP) < REP_DOWN
            self.pad.set_axes(lx=0.0, ly=0.0, rx=0.0, ry=0.0, lt=float(down), rt=float(down))
            return
        if act == "look":  # turn the camera in place to search the surroundings
            d = self.decision
            if d is not None and now < self._action_until:
                self.pad.set_axes(lx=0.0, ly=0.0, rx=look_stick(d.stick_x), ry=0.6 * look_stick(d.stick_y), lt=0.0, rt=0.0)
            else:
                self.pad.set_axes(lx=0.0, ly=0.0, rx=0.0, ry=0.0, lt=0.0, rt=0.0)
            return
        if act == "fight":
            if now < self._action_until:  # lock on, punch, and dodge once in a while
                self.pad.set_axes(lx=0.0, ly=0.3, rx=0.0, ry=0.0, lt=1.0, rt=0.0)
                if now - self._mash_t > 0.35:
                    self._mash_t = now
                    self._punches = (self._punches + 1) % 5
                    self.pad.tap("X" if self._punches else "A", 0.08)
            else:
                self.pad.set_axes(lx=0.0, ly=0.0, rx=0.0, ry=0.0, lt=0.0, rt=0.0)
            return
        if act == "approach":
            self._apply_approach(frame, speed, now)
            return
        # Driving follows the minimap route (it knows the roads) and falls back to the compass;
        # on foot the compass bearing comes first.
        # In a vehicle the error counts from its nose, not from the camera that lags behind it.
        route = (self._ahead.see(reading, self._driven_since(frame, reading, now), now).for_vehicle()
                 if act == "follow_gps" else reading)
        if act != "follow_gps":
            self.turn_round.reset()
            self.traffic.reset()
        else:
            self._watch_traffic(frame, reading, now)
            if now < self._unstuck_until:  # it stood behind something for too long
                return
            out = self._turn_round(reading, compass, frame, now)
            if out is not None:
                self.pad.set_axes(lx=out.steer, ly=0.0, rx=0.0, ry=0.0, rt=out.throttle * (speed > 0), lt=out.brake)
                return
        source = steering_source(route, compass, prefer_compass=(act == "sprint"))
        out = (self.steer if act == "follow_gps" else self.look).update(source, speed)
        if act == "follow_gps":
            gas, brake = self.traffic.limit(out.throttle, out.brake, now)
            if (gas, brake) != (out.throttle, out.brake) and brake > out.brake and not self._braking:
                near = self.traffic.ahead
                self.cb.log(f"Braking: {near.box.kind} about {near.gap:.0f} m ahead." if near is not None else
                            "Braking: something in front comes closer fast.")
            self._braking = brake > out.brake
            side = self.traffic.dodge(now)
            if side and brake == 0.0:
                if not self._dodging:
                    self.cb.log(f"Steering round the {self.traffic.ahead.box.kind} on the {'left' if side < 0 else 'right'}.")
                self._dodging = True
                self.pad.set_axes(lx=0.7 * side, ly=0.0, rx=0.0, ry=0.0, rt=0.35, lt=0.0)
                return
            self._dodging = False
            if gas == 0.0 and out.throttle > 0:
                self._warm_up_stuck()  # it stands on purpose
            self.pad.set_axes(lx=out.steer, ly=0.0, rx=0.0, ry=0.0, rt=gas, lt=brake)
        elif act == "sprint":
            # On foot the minimap follows the camera: turn the camera toward the route, run forward.
            self.pad.set_axes(lx=0.0, ly=speed, rx=out.steer * 0.6, ry=0.0, lt=0.0, rt=0.0)
            self._press_run(now)
        elif act == "walk":
            d = self.decision
            if d is not None and math.hypot(d.stick_x, d.stick_y) > 0.2:  # a direction instead of the pin
                going = now < self._action_until
                self.pad.set_axes(lx=d.stick_x if going else 0.0, ly=d.stick_y if going else 0.0,
                                  rx=0.0, ry=0.0, lt=0.0, rt=0.0)
                return
            # The last stretch: no sprint button, a gentler stick and camera so it does not overshoot.
            self.pad.set_axes(lx=0.0, ly=max(MIN_WALK, 0.7 * speed), rx=out.steer * 0.4, ry=0.0, lt=0.0, rt=0.0)

    # ------------------------------------------- buildings, water and animals
    def _hold_only(self, button: str | None) -> None:
        """Hold this button down for the current action, and let go of the one before."""
        if self._held_button is not None and self._held_button != button:
            self.pad.release(self._held_button)
        self._held_button = button
        if button is not None and button not in self.pad.state.buttons:
            self.pad.hold(button)

    @property
    def studied(self) -> set[str]:
        """Animals that need no studying any more (lower case)."""
        if self._studied is None:
            keep = self.learned is not None and self.cfg.repeat_learned
            self._studied = {a for a, _ in self.learned.facts(self.cfg.game, "studied")} if keep else set()
        return self._studied

    def _goal(self) -> str:
        return self.target.name if self.target is not None and self._care is None else self.cfg.objective

    @property
    def _keeps_facts(self) -> bool:
        """In a dry run the picture may be somebody else's game: nothing from it is kept."""
        return self.learned is not None and self.cfg.repeat_learned and not self.pad.dry_run

    def _old_clues(self) -> list[str]:
        """Read for this goal in earlier sessions."""
        if self.learned is None or not self.cfg.repeat_learned:
            return []
        return [t for _, t in self.learned.facts(self.cfg.game, "clue", self._goal()) if t not in self._clues]

    def _see_scene(self, d: Decision) -> None:
        """Keep what the AI read: air, clues and studied animals."""
        s = d.scene
        self._no_scene = self._no_scene + 1 if s is None else 0
        # Without a scene the AI has said nothing about water: on land that is normal, in a dive it was forgotten.
        ashore = d.action != "swim" and (self._no_scene >= 2 or not self.air.sure)
        if not self.air.sees_bar(time.monotonic()) and (s is not None or ashore):
            self.air.report(s is not None and s.underwater, s.air if s is not None else -1.0, self._last_plan_t)
        if d.action == "swim" and d.button != "none" and d.button == self.cfg.dive_button:
            self.air.dive(time.monotonic())
        if s is None:
            return
        keep = self._keeps_facts
        if s.clue and s.clue not in self._clues and s.clue not in self._old_clues():
            self._clues.append(s.clue)
            self.cb.log(f"Clue: {s.clue}")
            if keep:
                self.learned.add_fact(self.cfg.game, "clue", self._goal(), s.clue)
        for name in s.studied:
            if name.lower() not in self.studied:
                self.studied.add(name.lower())
                self.cb.log(f"Studied: {name} ({len(self.studied)} so far)")
                if keep:
                    self.learned.add_fact(self.cfg.game, "studied", name)

    def _world_telemetry(self, now: float) -> str:
        out = ""
        left = self.air.left(now)
        if self._surfacing is not None:
            out += "\n- swimming_up: True (Leonida does it by itself because the air runs low)"
        if left is not None and not self.air.measured and (self._guess_used or self._surfacing is not None):
            out += "\n- air_left_estimate: unknown, no meter was seen in this dive - go up unless scuba gear is worn"
        elif left is not None:
            out += f"\n- air_left_estimate: {left:.0%}" + (" - LOW, go up now" if self.air.low(now) else "")
        clues = pick_clues(self._clues)
        if clues:
            out += "\n- clues_read_in_the_game: " + " | ".join(clues)
        old = pick_clues(self._old_clues(), MAX_CLUES // 2)
        if old:
            out += "\n- clues_from_earlier_sessions (may be from another playthrough): " + " | ".join(old)
        if self._half_typed is not None:
            out += f"\n- code_interrupted: {self._half_typed} was not typed to the end - if digits are still on " \
                   "the display, clear them first"
        if self.studied and re.search(r"anim|stud|wildlife|species|zoo", self.cfg.objective, re.I):
            out += "\n- animals_already_studied: " + ", ".join(sorted(self.studied))
        return out

    def _may_aim(self, d: Decision, seen: np.ndarray | None) -> bool:
        """``study`` and ``defend`` hold the aim trigger, so they need a good reason."""
        if d.action == "defend":
            why = "" if "animal" in d.hazards_seen else "defend is only for an attacking animal (list it in hazards_seen)"
        elif not self.cfg.study_button:
            why = "there is nothing to study in this game"
        else:
            name = d.scene.animal.lower() if d.scene is not None else ""
            why = f"'{name}' is already studied - look for another animal" if name and name in self.studied else ""
        if not why and seen is None:
            why = "no picture to aim with"
        if why:
            self.cb.log(f"Not done: {why}.")
            self._foot_event = f"{d.action} was not done: {why}"
        return not why

    def _enter_code(self, d: Decision) -> None:
        code = clean_code(d.scene.code) if d.scene is not None else ""
        steps = code_steps(code, d.scene.key.strip()) if code else None
        if steps is None:
            why = "scene.code must be digits only" if not code else \
                "scene.key must name the highlighted key; if none is highlighted, follow the prompts with interact"
        elif self._codes.get(code, 0) >= 2:
            why = f"{code} was typed twice already: it is wrong here, look for a clue or report not_here"
        else:
            self._press([(b, 0.12) for b in steps], "code")
            self._typing, self._half_typed = code, None
            self._action_until = self._macro_next_t + 60.0  # the end of the sequence asks the AI again
            self.cb.log(f"Keypad: typing {code}")
            return
        self.cb.log(f"Keypad: nothing typed - {why}.")
        self._foot_event = f"enter_code was not done: {why}"

    def _doubt_air(self) -> None:
        """The player has the game: what was known about the dive may be out of date."""
        self.air.doubt()
        self._surfacing = self._climb_asked = None

    def _watch_air(self, frame: np.ndarray | None, now: float) -> bool:
        """Read the meter twice a second. True while Leonida swims up by itself."""
        if frame is not None and self.cfg.air_bar and now - self._air_look_t >= 0.5:
            self._air_look_t = now
            self.air.see_bar(read_air(frame, self.cfg.air_bar), now)
        return self._swim_up(now)

    def _air_first(self, d: Decision) -> None:
        """Under water, air comes before what the AI wants to do."""
        if not self.air.underwater:
            if self._surfacing is not None:
                self._end_climb(time.monotonic() + 2.0)
            return
        now = time.monotonic()
        if d.action in ("scan", "wheelie") or (d.action == "open_map" and self.air.low(now)):
            self.cb.log(f"No {d.action}: under water.")
            d.action = "wait"
        if self._surfacing is None:
            return
        if self._climb_asked is not None and self._last_plan_t >= self._climb_asked:
            if d.action == "wait":  # nothing is in the way: go on up, and ask again later
                self._surfacing, self._climb_asked = now, None
                return
            # The AI has seen that the way up is blocked or long: its turn, for as long as its action takes.
            self._guess_used = not self.air.measured  # perhaps scuba gear: from here on the AI decides
            self._end_climb(now + min(d.hold_seconds, SURFACE_S))
        elif d.action != "complete":
            d.action = "wait"

    def _end_climb(self, again: float) -> None:
        """Let go; no new climb before ``again``."""
        self._surfacing = self._climb_asked = None
        self._climb_after = again
        self._hold_only(None)

    def _swim_up(self, now: float) -> bool:
        """Air runs low: swim up at once instead of waiting for the AI. True while doing so."""
        if not self.air.underwater:
            self._guess_used = False
        if self._surfacing is None:
            if not self.air.low(now) or now < self._climb_after:
                return False
            if self._guess_used and not self.air.measured:
                return False
            if not self.cfg.surface_button:  # not known for this game: at least ask in time
                self._guess_used = not self.air.measured  # once is enough without a meter
                self._climb_after = now + SURFACE_S
                self._foot_event = "air is running low - go up now, with the prompt the game shows"
                return False
            self._surfacing, self._climb_asked = now, None
            self._approach = self._approach_start = None
            self._pending = None  # an answer for the moment before
            self._cancel_macro()
            self.pad.release_all()
            self.action, self._action_until = "wait", now
            self.cb.log("Air is running low: swimming up.")
        if self.air.underwater and now - self._surfacing < CLIMB_MAX_S:
            if self._climb_asked is None and now - self._surfacing >= SURFACE_S:
                self._climb_asked = now
                self._foot_event = ("swimming up for air, but still under water - if something is above, find the way "
                                    "out and up; wait = Leonida goes on up")
            self._hold_only(self.cfg.surface_button)
            self.pad.set_axes(lx=0.0, ly=0.0, rx=0.0, ry=0.0, lt=0.0, rt=0.0)
            return True
        self._end_climb(now + (SURFACE_S if self.air.underwater else 2.0))
        self._pending = None  # it was asked on the way up
        self.action, self._action_until = "wait", now
        return False

    def _apply_aim(self, frame: np.ndarray | None, now: float) -> None:
        """Hold the aim/focus trigger, keep the animal centred, then study it or fire."""
        if self._approach_start is not None and frame is not None:
            seen, x, y = self._approach_start
            self._approach_start = None
            if seen.shape != frame.shape:
                import cv2
                seen = cv2.resize(seen, (frame.shape[1], frame.shape[0]))
            self._approach = TargetTracker(seen, x, y, search=0.35, max_misses=12)
        tracker = self._approach
        over = now >= self._action_until
        if tracker is None or frame is None or over or tracker.lost:
            if tracker is not None and (over or tracker.lost):
                self._foot_event = f"{self.action}: " + (
                    "time is over - check whether it worked" if over else "lost sight of the animal - look for it again")
                self._approach = None
            self._hold_only(None)
            self.pad.set_axes(lx=0.0, ly=0.0, rx=0.0, ry=0.0, lt=0.0, rt=0.0)
            return
        track = self._approach_track = tracker.update(frame)
        tracker.search = 0.22
        right, up, ready = self.aim.update(track)
        fire = self.action == "defend" and ready and now % 0.6 < 0.2  # single shots
        self._hold_only(self.cfg.study_button if self.action == "study" and ready else None)
        self.pad.set_axes(lx=0.0, ly=0.0, rx=look_stick(right), ry=look_stick(up), lt=1.0, rt=float(fire))

    def _press_run(self, now: float) -> None:
        """Press what makes the character run; the stick is already pushed forward."""
        if self.cfg.run_button != "L3":
            if now - self._sprint_tap_t > 0.25:
                self._sprint_tap_t = now
                self.pad.tap(self.cfg.run_button, 0.08)
            return
        if now - self._run_t > 0.5:  # a new run: the character stood or walked in between
            self._run_clicks, self._sprint_tap_t = 0, now
        self._run_t = now
        # One click is a steady run. The second is full speed, which uses up stamina: only to get away.
        clicks = 2 if self.danger.wanted else 1
        if self._run_clicks < clicks and now - self._sprint_tap_t > 0.3:
            self._run_clicks += 1
            self._sprint_tap_t = now
            self.pad.tap("L3", 0.13)

    def _watch_traffic(self, frame: np.ndarray | None, reading, now: float) -> None:
        """Let the model look at the road up to 20 times a second, beside the reflex loop. The loop is woken up
        when the answer is there."""
        if not self.cfg.keep_distance or self.pad.dry_run or frame is None:
            return
        if self._looking is not None and self._looking.done():
            done, self._looking = self._looking, None
            self._road_t = self._look_frame_t
            try:
                self.traffic.see(done.result(), self.pad.state.lx, self._look_t, self._heading)
                if self._growing is not None and self._growing.done():
                    growth, self._growing = self._growing.result(), None
                    # In a bend the house or tree straight ahead grows as well, but the way leads past it.
                    self.traffic.grows(growth if abs(self.pad.state.lx) < 0.6 else 0.0, self._grow_t)
            except Exception as exc:
                self.cfg.keep_distance = False
                self.traffic.reset()
                self.cb.log(f"Keeping distance is off, the car recognition failed: {exc!r}")
                return
        # The same picture again only once in a while: when the video stops, the car in front is still there.
        new = self._frame_t is None or self._frame_t != self._look_frame_t
        pause = 0.4 if not new else LOOK_STANDING_S if self.traffic.standing else LOOK_S
        if self._looking is None and now - self._look_t >= pause:
            self._look_t, self._look_frame_t = now, self._frame_t
            picture, own = frame.copy(), self.traffic.own
            self._looking = self._look_pool.submit(self._look_ahead, picture,
                                                   reading.roi_px if self.gps.shown else None, self._frame_t or now)
            if self._wake is not None:
                self._looking.add_done_callback(lambda _f, wake=self._wake: wake())
            if self._growing is None and now - self._grow_t >= EVERY_S and own is not None:
                self._grow_t = now
                self._growing = self._look_pool.submit(self._looming.see, picture, own.cx, own.y0,
                                                       self._frame_t or now)
        what = self.traffic.event(now)
        if what == "ask":
            self._foot_event = (f"standing behind a {self.traffic.ahead.box.kind} for {ASK_S:.0f} s: at a red light or "
                                "in a queue keep follow_gps; if it is parked or broken down, use unstuck_reverse "
                                "and then drive round it")
        elif what == "go":
            self.cb.log("The way has been blocked for a long time: backing up and trying to get past.")
            self._unstuck_until = now + 1.5
            self._unstuck_dir = -1.0 if self.pad.state.lx >= 0 else 1.0

    @property
    def delay(self) -> float:
        """Seconds from the game's picture to the vehicle's reaction, as far as it is known."""
        return self.cfg.stream_delay_s + self.timing.latest.get("pad", (0.0,))[0] if self.cfg.stream_delay_s else 0.0

    def _driven_since(self, frame: np.ndarray | None, reading, now: float) -> float:
        """How far the vehicle gets during the delay, in half-sizes of the minimap."""
        delay = self.traffic.delay = self.delay
        if not delay or frame is None or not self.gps.shown:
            return 0.0
        if now - self._speed_t >= 0.1:
            if now - self._speed_t > 1.0:
                self._road_speed.reset()
            self._speed_t = now
            speed = self._road_speed.update(now, frame, reading.roi_px, reading.center_px)
            if speed is not None:
                x0, y0, x1, y1 = reading.roi_px
                self._moving = now, speed * (y1 - y0) / MapSpeed.SIZE[1] / (0.5 * min(x1 - x0, y1 - y0))
        at, speed = self._moving
        return speed * delay if now - at < 1.0 else 0.0  # unknown in a sharp turn: the last one holds for a moment

    def _look_ahead(self, frame: np.ndarray, hide, at: float = 0.0) -> list:
        self._heading = self._turning.see(frame, at)
        if self._eyes is None:
            self._eyes = Detector()
        return self._eyes(frame, hide)

    def _turn_round(self, reading, compass, frame: np.ndarray | None, now: float):
        """Turn the vehicle when the route lies behind it; None = drive as usual."""
        # Without a minimap a missing route says nothing.
        if not reading.found and not self.gps.shown and not self.turn_round.active:
            self.turn_round.reset()
            return None
        if not reading.found and now - self._close_told < 8.0:
            return ReflexOutput(0.0, 0.0, 0.0)  # roll out and wait for the AI's answer
        was = self.turn_round.active
        out = self.turn_round.update(reading.for_vehicle().error if reading.found else None, compass, now)
        if out is not None and not was:
            if now - self._close_told > 60.0 and frame is not None and destination_close(frame, reading):
                self.turn_round.reset()
                self._close_told = now
                self._foot_event = ("the route has ended and the destination is close by, beside or behind the "
                                    "vehicle: stop and walk there, or drive on with follow_gps")
                self._told.add("beside")
                self.cb.log(f"The destination is close by, beside or behind the vehicle: {self._asks}.")
                return ReflexOutput(0.0, 0.0, 0.0)
            self.steer.reset()
            self.cb.log(f"The route lies behind: turning round to the {'right' if out.steer > 0 else 'left'}.")
        elif was and out is None:
            self.steer.reset()
            if self.turn_round.gave_up:
                self._foot_event = "could not turn the vehicle round towards the destination - find another way"
                self._told.add("lost way")
                self.cb.log(f"Turning round took too long: {self._asks}.")
            else:
                self.cb.log("Turned round.")
        return out

    def _apply_approach(self, frame: np.ndarray | None, speed: float, now: float) -> None:
        """Walk to the spot the AI pointed at, keeping it centred with the camera."""
        neutral = dict(lx=0.0, ly=0.0, rx=0.0, ry=0.0, lt=0.0, rt=0.0)
        if frame is None:
            self.pad.set_axes(**neutral)
            return
        if self._approach_start is not None:
            seen, x, y = self._approach_start
            self._approach_start = None
            if seen.shape[:2] != frame.shape[:2]:
                seen = cv2.resize(seen, (frame.shape[1], frame.shape[0]))
            # wide first search: the camera kept moving while the AI was thinking
            self._approach = TargetTracker(seen, x, y, search=0.35)
        tracker = self._approach
        if tracker is None:  # finished (reached or lost): hold still until the planner answers
            self.pad.set_axes(**neutral)
            return
        track = self._approach_track = tracker.update(frame)
        tracker.search = 0.22
        out = self._approach_ctl.update(track, speed)
        if out.arrived:
            self._approach = None
            self.pad.set_axes(**neutral)
            self._foot_event = ("approach: target reached (low in the view, at the character's feet) - look "
                                "for the pickup prompt and interact")
            self.cb.log("On foot: reached the target - asking the AI for the prompt.")
            return
        if tracker.lost:
            self._approach = None
            self.pad.set_axes(**neutral)
            self._foot_event = "approach: lost sight of the target - point at it again, or look around"
            self.cb.log("On foot: lost sight of the target - asking the AI again.")
            return
        if now >= self._action_until:
            self._approach = None
            self.pad.set_axes(**neutral)
            return  # hold time over: the planner is asked because the action finished
        self.pad.set_axes(lx=out.lx, ly=out.ly, rx=out.rx, ry=out.ry, lt=0.0, rt=0.0)

    def _press(self, steps, kind: str) -> None:
        """Start a button sequence; the loop runs it. ``kind``: autodrive | leave | switch | code."""
        if self._typing is not None:  # this one takes its place
            self._half_typed, self._typing = self._typing, None
        self.pad.release_all()
        self._pending = None  # an answer for the moment before would cut the sequence in half
        self._macro = press_plan(steps, self.cfg.combo_gap_s)
        self._macro_held = []
        self._macro_kind = kind
        self._macro_next_t = time.monotonic()

    def _run_macro(self, reading=None) -> None:
        """Advance the current button sequence: press, wait, release, pause, next."""
        now = time.monotonic()
        if self._macro_kind == "autodrive":  # the vehicle has to keep moving until the game takes over
            on_route = reading is not None and reading.found and not self._bars
            lx = self.steer.update(reading.for_vehicle(), 0.5).steer if on_route else 0.0
            self.pad.set_axes(lx=lx, ly=0.0, rx=0.0, ry=0.0, lt=0.0, rt=ROLL_GAS)
        else:
            self.pad.set_axes(lx=0.0, ly=0.0, rx=0.0, ry=0.0, lt=0.0, rt=0.0)
        if now < self._macro_next_t:
            return
        try:
            op, button, wait = self._macro[0]
            if (self._macro_kind == "autodrive" and self._reads_bars and self._cinema and op == "hold"
                    and not self._macro_held and not self._bars):
                # Without the cinematic camera this button does something else: in GTA VI's vehicle menu
                # Circle removes the destination.
                if now - self._macro_next_t > CAMERA_WAIT_S:
                    self._cancel_macro()
                    self.pad.release_all()
                    self._cinema = False
                    self._autodrive_not_started("the cinematic camera did not come up")
                    self.action, self._action_until = "wait", 0.0
                    self._foot_event = ("autodrive did not start: its camera did not come up - a menu may be open "
                                        "now; close it, then drive on with follow_gps")
                return
            self._macro.pop(0)
        except IndexError:  # cancelled from another thread (pause / emergency)
            return
        if op == "hold":
            self.pad.hold(button)
            self._macro_held.append(button)
        else:
            self.pad.release(button)
            if button in self._macro_held:
                self._macro_held.remove(button)
            self._cinema = self._cinema or (self._macro_kind == "autodrive" and self._reads_bars)
        self._macro_next_t = now + wait
        if self._macro:
            return
        kind, self._macro_kind = self._macro_kind, "autodrive"
        self.pad.set_axes(lx=0.0, ly=0.0, rx=0.0, ry=0.0, lt=0.0, rt=0.0)
        if kind == "switch":
            self.cb.log("Character switch sent.")
        elif kind == "code":
            code, self._typing = self._typing, None
            if code is not None:
                self._codes[code] = self._codes.get(code, 0) + 1
            self._foot_event = "code typed: check the display, then confirm it"
        elif kind == "autodrive":
            self.autodriving = True
            self._hud_gone_since = self._prompt_since = self._still_since = None
            self._autodrive_sent_t = self._bars_t = now
            self._autodrive_engaged = False
            self.cb.log("Autodrive: sequence sent - the game should be driving now.")

    # ------------------------------------------------------------- trouble with people
    def _watch_danger(self, frame: np.ndarray) -> None:
        """Somebody grabs the character, or the police are after them: no time to ask the AI first."""
        if not self.cfg.struggle_button or self.pad.dry_run:
            return
        in_vehicle = self.action in ("follow_gps", "autodrive", "unstuck_reverse") or self.autodriving
        now = time.monotonic()
        event = self.danger.update(now, frame, in_vehicle or self.action == "fight", offer=now < self._offer_t)
        if event == "held":
            self.cb.log(f"Somebody is grabbing the character - pressing {self.cfg.struggle_button} to break free.")
            self._cancel_macro()
            self.pad.release_all()
            self._pending = None  # an answer for the moment before
            self.autodriving = False
            self._unstuck_until = 0.0
            self.action, self._action_until = "wait", 0.0
            self.steer.reset()
            self.turn_round.reset()
        elif event == "free":
            self.pad.release_all()
            self._warm_up_stuck()
            self._foot_event = ("somebody grabbed the character and has let go or been shaken off - you may be on foot "
                                "now: get away")
        elif event == "police":
            self.cb.log("The police are after the character.")
            self._foot_event = "the police are after you (wanted level) - get out of their sight"
            if self.action == "fight":  # never against them
                self.pad.release_all()
                self.action, self._action_until = "wait", 0.0
        elif event == "calm":
            self.cb.log("The police are no longer after the character.")
            self._foot_event = "the police bar is gone - check that the stars are gone too, then go on"

    def _break_free(self) -> None:
        self.pad.set_axes(lx=0.0, ly=0.0, rx=0.0, ry=0.0, lt=0.0, rt=0.0)
        now = time.monotonic()
        if now - self._came_t > PROMPT_OLD_S:
            return  # is the prompt still there? Without it, this button is a punch
        if now - self._mash_t >= MASH_S:
            self._mash_t = now
            self.pad.tap(self.cfg.struggle_button, 0.05)

    # ------------------------------------------------------------- on the back wheel
    def _ride_on(self, frame: np.ndarray) -> None:
        """One step of the wheelie; when it is over, the AI looks at what came of it."""
        ride = self.ride
        if ride is None:  # the emergency key was pressed just now
            return

        def destination() -> float | None:
            pin = self.compass.analyze(frame)
            return pin.error if pin.found else None

        p = ride.update(frame, time.monotonic(), destination)
        self.pad.set_axes(lx=p.lx, ly=p.ly, rx=0.0, ry=0.0, rt=p.gas, lt=p.brake)
        if self.ride is not ride:  # let go of everything again
            self.pad.release_all()
        elif ride.done:
            self.ride = None
            self.steer.reset()
            self._warm_up_stuck()
            self.action, self._action_until = "wait", 0.0
            self.cb.log(f"Wheelie over after about {ride.seconds:.0f} s: {ride.why}.")
            self._foot_event = (f"the wheelie is over after about {ride.seconds:.0f} s ({ride.why}). The character may lie "
                                "beside the bike. Check in the game whether it counted before you report anything")

    # ------------------------------------------------------------- the phone's scan camera
    def _scan_on(self, frame: np.ndarray) -> None:
        """One step of scanning a place; when it is over, the AI goes on."""
        self._watch_danger(frame)  # somebody grabbing the character ends the scan
        scan = self.scan
        if scan is None:  # stopped just now
            return
        p = scan.update(frame, time.monotonic())
        self.pad.set_axes(lx=0.0, ly=p.ly, rx=p.rx, ry=p.ry, lt=0.0, rt=0.0)
        if p.press:
            self.pad.tap(p.press, p.hold)
        while scan.log:
            self.cb.log(scan.log.pop(0))
        if self.scan is not scan:
            self.pad.release_all()
        elif scan.done:
            self.scan, self._ended = None, (scan.ok, scan.why)
            self.look.reset()
            self._warm_up_stuck()
            self.action, self._action_until = "wait", 0.0
            self.cb.log(f"Scan {'done' if scan.ok else 'failed'}: {scan.why}.")
            self._foot_event = f"the scan {'worked' if scan.ok else 'did not work'}: {scan.why}"

    # ------------------------------------------------------------- what couple.py and workout.py do
    def _drop_task(self) -> None:
        """The picture is gone: whatever was held has been let go, and nothing goes on from here."""
        task = self.task  # another thread may take it away
        if task is not None:
            self.cb.log(f"{task.name}: stopped, the picture is gone.")
            self._foot_event = f"{self.action} was stopped because the picture was gone - look again"
            self.task = None
            self.action, self._action_until = "wait", 0.0

    def _stop_blind(self, name: str) -> None:
        """No new picture during a wheelie, a scan, a workout or something with the partner."""
        what = "wheelie" if self.ride else "scan" if self.scan else self.action
        self.cb.log(f"WARNING: No new picture from '{name}' - {what} stopped, controls released.")
        self._cancel_macro()
        self.pad.release_all()
        self.steer.reset()
        self.look.reset()
        self._warm_up_stuck()
        self.action, self._action_until = "wait", 0.0
        self._foot_event = f"{what} was stopped because the picture stood still - look again"

    def _task_on(self, frame: np.ndarray, fresh: bool, reading, compass) -> None:
        """One step of it; when it is over, everything is let go and the AI goes on."""
        task = self.task
        if task is None:  # stopped just now
            return
        now = time.monotonic()
        if isinstance(task, Cab):
            boxes = self._look_around(frame, reading, now) if task.looks else None
            if boxes is not None:
                task.see(boxes, posture(boxes))
            p = task.update(frame, now, fresh, reading if self.gps.shown else None)
        else:
            p = task.update(frame, now, fresh)
        if getattr(task, "offer", False):
            self._offer_t = now + OFFER_S
        self._watch_danger(frame)  # somebody grabbing the character ends it
        if self.danger.wanted and self.task is task:
            self._cancel_macro()
        if self.task is not task:
            self.pad.release_all()
            return
        rx = 0.4 * self.look.update(steering_source(reading, compass, prefer_compass=True), 0.5).steer if p.follow else p.rx
        self.pad.set_axes(lx=p.lx, ly=p.ly, rx=rx, ry=0.0, lt=p.lt, rt=p.rt)
        if p.keep != self._task_key:
            if self._task_key:
                self.pad.release(self._task_key)
            if p.keep:
                self.pad.hold(p.keep)
            self._task_key = p.keep
        if p.press:
            self.pad.tap(p.press, p.hold)
        while task.log:
            self.cb.log(task.log.pop(0))
        if self.task is not task:  # stopped from another thread meanwhile
            self.pad.release_all()
        elif task.done:
            self.task, self._ended = None, (task.ok, task.why)
            self.pad.release_all()
            self.look.reset()
            self._warm_up_stuck()
            what, self.action, self._action_until = self.action, "wait", 0.0
            self.cb.log(f"{task.name}: {what} {'done' if task.ok else 'not done'}: {task.why}.")
            if what == "partner_switch" and task.ok:
                others = [c.name for c in self.behaviour.characters if c.name != self.behaviour.current_character]
                if len(others) == 1 and len(self.behaviour.characters) == 2:
                    self.behaviour.current_character = others[0]
            self._foot_event = f"{what} {'is over' if task.ok else 'stopped'}: {task.why}"

    # ------------------------------------------------------------- autodrive
    @property
    def _reads_bars(self) -> bool:
        """The picture shows how far autodrive is. In a dry run no press reaches the game."""
        return self.cfg.autodrive_bars and not self.pad.dry_run

    def _start_autodrive(self) -> None:
        self._autodrive_want = None
        self._rolling_since = self._route_since = None
        self._leave_tries, self._leave_next_t = 0, 0.0
        self.action = "autodrive"
        self._press(self.cfg.autodrive_combo, "autodrive")
        self.cb.log("Autodrive: sending " + combo_text(self.cfg.autodrive_combo))

    def _autodrive_not_started(self, why: str) -> None:
        now = time.monotonic()
        self.autodriving = False
        self._autodrive_want = None
        self._autodrive_fails += 1
        self._autodrive_next_t = now + RETRY_S
        self._autodrive_failed = self._autodrive_fails >= MAX_FAILS
        self.cb.log(f"Autodrive did not start: {why}. "
                    + ("Leonida drives itself for the rest of this run." if self._autodrive_failed
                       else "Leonida drives on itself and tries again later."))
        self.history.append(f"autodrive: did not start ({why})")
        self.action = "follow_gps"
        self._warm_up_stuck()

    def _autodrive_over(self, event: str) -> None:
        self.autodriving = False
        self._autodrive_next_t = time.monotonic() + RETRY_S / 2
        self._autodrive_event = event
        self.action, self._action_until = "wait", 0.0
        self.cb.log(f"Autodrive: {event}.")

    def _watch_autodrive(self, frame: np.ndarray, reading, compass) -> None:
        """Start the game's autodrive when the vehicle rolls on a long route, and notice when it ends."""
        if not self.cfg.autodrive_available:
            return
        now = time.monotonic()
        self._bars = self._reads_bars and cinematic(frame)
        if self._bars:
            self._bars_t = now
        self._watch_brake(frame, reading, now)
        if self._macro or self._macro_held:
            return
        if self._cinema:
            self._watch_camera(frame, now)
        elif not self.autodriving:
            self._consider_autodrive(frame, reading, compass, now)

    def _watch_brake(self, frame: np.ndarray, reading, now: float) -> None:
        """When the cinematic camera ends on the way, the game lets go of a vehicle that is still rolling."""
        if self._brake_t is None:
            if (self._cinema and self.autodriving and not self._bars and now - self._bars_t > BRAKE_AFTER_S
                    and not self._macro and not self._macro_held):
                self._brake_t, self._foot_brake, self._slowed = now, 0.0, False
                self._map_speed.reset()
                self.steer.reset()
                self.cb.log("Autodrive: the normal camera is back on the way - braking.")
        elif self._bars or self._macro or now - self._brake_t > BRAKE_S or not (
                self.autodriving or self.action == "wait"):
            self._brake_t = None
            self.pad.release(HANDBRAKE)
        elif reading.found or self.gps.shown:  # not in the map or a menu
            speed = self._map_speed.update(now, frame, reading.roi_px, reading.center_px)
            if speed is not None and speed <= SLOW:
                self._slowed = True
            if not self._slowed and (self._foot_brake or speed is not None):
                self._foot_brake = 0.8
                self.pad.release(HANDBRAKE)
            else:
                self._foot_brake = 0.0
                self.pad.hold(HANDBRAKE)

    def _watch_camera(self, frame: np.ndarray, now: float) -> None:
        if now - self._bars_t > GONE_S:  # the normal camera is back
            self._cinema = False
            if self.autodriving:
                self._autodrive_over("the normal camera is back before the game reported the arrival - look why")
            self._foot_event, self._autodrive_event = self._autodrive_event or self._foot_event, None
            return
        if not self._bars:
            return
        if not self.autodriving:  # it stays on after the arrival and hides the compass
            if now < self._leave_next_t:
                return
            if self._leave_tries >= 3:
                self.cb.log(f"The cinematic camera stays on: {self._asks}.")
                self._cinema = False
                self._foot_event = ((self._autodrive_event or "autodrive has ended")
                                    + "; the cinematic camera is still on (holding D-pad down should end it)")
                self._autodrive_event = None
                return
            self._leave_tries, self._leave_next_t = self._leave_tries + 1, now + 4.0
            self._press(LEAVE_COMBO, "leave")
            return
        prompt = prompt_shown(frame)
        self._prompt_since = (self._prompt_since or now) if prompt else None
        since_start = now - self._autodrive_sent_t
        if not prompt and since_start > 1.0 and not self._autodrive_engaged:
            self._autodrive_engaged, self._autodrive_fails = True, 0
            self.cb.log("Autodrive: the game is driving.")
            self._faster_t = now + 0.5
        if self._prompt_since is not None and since_start > SETTLE_S and now - self._prompt_since > PROMPT_S:
            if self._autodrive_engaged:
                self._told.add("arrived")
                self._autodrive_over("the game has stopped driving, probably because the destination is reached")
            else:
                self._autodrive_not_started("the game did not take over the vehicle")
            return
        moves = self.stuck.last_diff >= self.stuck.threshold
        self._still_since = None if moves else (self._still_since or now)
        if self._still_since is not None and now - self._still_since > STILL_S:
            self._still_since = None
            self._foot_event = "autodrive is on, but the vehicle has not moved for a minute"

    def _consider_autodrive(self, frame: np.ndarray, reading, compass, now: float) -> None:
        if self.action != "follow_gps" or self.pad.dry_run or self.danger.wanted:
            self._rolling_since = self._route_since = None
            return
        want = self._autodrive_want
        if want is not None and now - want > WANT_S:
            self._autodrive_not_started("the vehicle did not get rolling on a visible route")
            return
        rolls = (self.stuck.moving and self.pad.state.rt > 0.2 and self.pad.state.lt < 0.05
                 and not self.turn_round.active and now >= self._unstuck_until)
        self._rolling_since = (self._rolling_since or now) if rolls else None
        # Yellow routes belong to missions: chases, escorts and shoot-outs are not for the game to drive.
        if reading.found and reading.color != "yellow":
            self._route_since, self._route_t = self._route_since or now, now
        elif now - self._route_t > 0.7:
            self._route_since = None
        if self._rolling_since is None or now - self._rolling_since < 1.0:
            return
        # The buttons take about three seconds, without looking ahead.
        calm = reading.found and abs(reading.for_vehicle().error) < 0.3 and reading.turn_at > 0.8
        if want is not None:
            if calm or (now - want > WANT_S / 2 and (reading.found or compass.found)):
                self._start_autodrive()
            return
        if (self.cfg.autodrive_long and calm and not self._autodrive_failed and now >= self._autodrive_next_t
                and self._route_since is not None and now - self._route_since > ROUTE_S
                and not (self.decision is not None and self.decision.hazards_seen)
                and not destination_on_minimap(frame, reading)):
            self.cb.log("Long trip: handing over to the game's autodrive.")
            self._start_autodrive()

    def _pad_str(self) -> str:
        s = self.pad.state
        return (f"LX {s.lx:+.2f} LY {s.ly:+.2f} RX {s.rx:+.2f} LT {s.lt:.2f} RT {s.rt:.2f} "
                f"buttons {sorted(s.buttons) or '-'}")
