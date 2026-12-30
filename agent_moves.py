"""The agent's fast actions: following the route, traffic, turning round, walking to something. agent.py puts the parts together."""

from __future__ import annotations

import math
import time

import cv2
import numpy as np

from agent_base import NEUTRAL, REP_DOWN, REP_UP, TALK_PRESS, look_stick
from foot import MIN_WALK, TargetTracker
from looming import EVERY_S
from traffic import ASK_S, Detector, LOOK_S, LOOK_STANDING_S
from vision_gps import MapSpeed, ReflexOutput, destination_close, steering_source


class MovesPart:
    def _reverse(self, now: float) -> None:
        self._unstuck_until = now + 1.5
        if self.turn_round.active:
            self.turn_round.reverses += 1
        self._unstuck_dir = -1.0 if self.pad.state.lx >= 0 else 1.0
        self.stuck.reset()
        self.cb.log("Reflex: stuck detected -> auto reverse 1.5 s")

    # --------------------------------------------------------------- actions
    def _apply(self, reading, compass, is_stuck: bool, frame: np.ndarray | None = None) -> None:
        now = time.monotonic()
        speed = self.decision.speed if self.decision else 0.8
        if now < self._unstuck_until or (self.action == "unstuck_reverse" and now < self._action_until):
            self.pad.set_axes(lx=self._unstuck_dir * 0.8, ly=0.0, rx=0.0, ry=0.0, rt=0.0, lt=0.9)
            return
        act = self.action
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
                self._see_rider(done.result())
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
            if new:
                h, w = frame.shape[:2]
                self.traffic.sight.picture(now)
                self.traffic.sight.light(float(np.median(frame[int(0.25 * h):int(0.7 * h):8, int(0.35 * w):int(0.65 * w):8])))
            if (self.traffic.poor > 0.5) != self._sees_badly and not 0.3 < self.traffic.poor < 0.6:
                self._sees_badly = not self._sees_badly
                self.cb.log("The road is hard to see: driving more slowly and braking earlier." if self._sees_badly
                            else "The road is easy to see again.")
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
            self._foot_event = (f"standing behind a {self.traffic.blocker} for {ASK_S:.0f} s: at a red light or "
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
