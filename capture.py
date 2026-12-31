"""Video capture: a viewer/game window or the capture card, plus the global F12 hotkey.

Platform specifics live in ``capture_win`` (Win32, Windows Graphics Capture) and ``capture_x11``
(Linux/X11); this module picks one and holds the shared logic (video-area detection, card reader).
"""

from __future__ import annotations

import logging
import math
import os
import sys
import threading
import time
from collections.abc import Iterable
from dataclasses import dataclass

import cv2
import mss
import numpy as np

from newest import Newest

if sys.platform == "win32":
    import capture_win as _plat
else:
    import capture_x11 as _plat

log = logging.getLogger(__name__)

DEFAULT_WINDOW_TITLES = _plat.DEFAULT_WINDOW_TITLES
KEY_STORE_NAME = _plat.KEY_STORE_NAME
GlobalHotkey = _plat.GlobalHotkey
MAX_WIDTH = 1024
MAX_FPS = 60  # pictures per second at most; streams from a console do not show more


# --------------------------------------------------------------------- windows
@dataclass(frozen=True)
class WindowInfo:
    hwnd: int  # Win32 HWND or X11 window id
    title: str


def list_windows() -> list[WindowInfo]:
    return [WindowInfo(h, t) for h, t in _plat.list_windows()]


def find_window(title_substrings: Iterable[str]) -> WindowInfo | None:
    """First visible window whose title contains one of the substrings (in priority order)."""
    wins = list_windows()
    for sub in title_substrings:
        sub_l = sub.strip().lower()
        if not sub_l:
            continue
        for w in wins:
            if sub_l in w.title.lower():
                return w
    return None


# Programs whose window titles often name a game without being it: a video, a guide, a chat, a folder.
NOT_GAMES = frozenset({
    "chrome", "msedge", "firefox", "opera", "opera_gx", "brave", "vivaldi", "arc", "zen", "librewolf",
    "chromium", "google-chrome", "claude", "chatgpt", "discord", "slack", "telegram", "whatsapp",
    "teams", "ms-teams", "outlook", "olk", "thunderbird", "steam", "steamwebhelper", "epicgameslauncher",
    "explorer", "notepad", "code", "obs64", "obs", "vlc", "windowsterminal", "powershell", "pwsh", "cmd"})


def find_game_window(titles: Iterable[str]) -> WindowInfo | None:
    """The window of a game running on this PC. "GTA VI" is also in the title of videos, chats and
    folders, so those programs and Leonida itself only count when their whole title was asked for.
    An exact title beats one that starts with the text, which beats one that merely contains it."""
    wins = [(w, w.title.strip().lower()) for w in list_windows()]
    best: tuple[int, int] | None = None
    found = None
    for order, sub in enumerate(t.strip().lower() for t in titles):
        if not sub:
            continue
        for w, title in wins:
            if sub not in title:
                continue
            rank = (0 if title == sub else 1 if title.startswith(sub) else 2, order)
            if best is not None and rank >= best:
                continue
            if rank[0] > 0:
                pid, program = _plat.window_process(w.hwnd)
                if pid == os.getpid() or program in NOT_GAMES:
                    continue
            best, found = rank, w
    return found


client_rect_on_screen = _plat.client_rect_on_screen

# Apps that read the virtual controller and send it to the console. The capture viewer (Elgato) only
# shows video, so it is never the window that has to be in front.
INPUT_CLIENT_TITLES = ("Asobi", "PS Remote Play", "chiaki-ng", "Chiaki", "Steam Link")


def focus_window(title_substrings: Iterable[str], game: bool = False) -> str | None:
    """Bring the first matching window to the front; returns its title, or None if none was found or
    the system refused. Remote Play clients and Steam Input often ignore a controller while their
    window is in the background. ``game``: look for a PC game (find_game_window)."""
    w = (find_game_window if game else find_window)(title_substrings)
    if w is None:
        return None
    try:
        return w.title if _plat.focus_window(w.hwnd) else None
    except Exception:  # noqa: BLE001
        log.debug("Could not focus %r", w.title, exc_info=True)
        return None

# --------------------------------------------------------------------- capture
DETAIL = (0.455, 0.472, 0.545, 0.560)  # below the middle: the distance to a chosen place on the map (mapindex.py)


CORNER = (0.0, 0.74, 0.26, 1.0)  # the minimap with its icons (minimap_icons.py)


PHONE = (0.33, 0.38, 0.62, 0.86)  # what RydeMe on the character's phone says about the price (cab.py)


class Shot(np.ndarray):
    """A picture that was made smaller. ``detail`` is its DETAIL as sharp as it came: small digits are lost otherwise.
    ``corner`` is the same for CORNER, see ``sharp_corner``, and ``phone`` for PHONE. Copies and parts of the picture do not have them."""

    detail: np.ndarray | None = None
    corner: np.ndarray | None = None
    phone: np.ndarray | None = None


def resize_max_width(frame: np.ndarray, max_width: int = MAX_WIDTH) -> np.ndarray:
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame
    scale = max_width / w
    small = cv2.resize(frame, (max_width, round(h * scale)), interpolation=cv2.INTER_AREA).view(Shot)
    small.detail = part(middle_16_9(frame), *DETAIL).copy()
    small.corner = part(frame, *CORNER).copy()
    small.phone = part(middle_16_9(frame), *PHONE).copy()
    return small


def sharp_corner(frame: np.ndarray) -> np.ndarray:
    """The corner with the minimap, as sharp as there is."""
    corner = getattr(frame, "corner", None)
    return part(frame, *CORNER) if corner is None else corner


def part(frame: np.ndarray, x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    """A part of the picture, given as fractions."""
    h, w = frame.shape[:2]
    return frame[round(y0 * h):round(y1 * h), round(x0 * w):round(x1 * w)]


WIDE = 1.85  # wider than this for its height: an ultrawide PC game, not 16:9 with a few rows cut off


def width_16_9(frame: np.ndarray) -> int:
    """How wide the picture would be in 16:9. Everything was measured there. Nobody has seen GTA VI at 21:9 yet;
    as in other games, the picture is expected to show more at the sides, with everything as large as before."""
    h, w = frame.shape[:2]
    return round(h * 16 / 9) if w > WIDE * h else w


def middle_16_9(frame: np.ndarray) -> np.ndarray:
    """The part of an ultrawide picture that 16:9 would show; any other picture as it is."""
    w = width_16_9(frame)
    x0 = (frame.shape[1] - w) // 2
    return frame[:, x0:x0 + w] if x0 else frame


Rect = tuple[float, float, float, float]  # x0, y0, x1, y1 as fractions of the window


def detect_video_rect(frame_bgr: np.ndarray, aspect: float = 16 / 9) -> Rect | None:
    """Find the game video inside a viewer window (e.g. Elgato Studio's preview pane).

    Viewer chrome is a flat colour: columns that mostly differ from it bound the video
    horizontally; the vertical position is the best-scoring ``aspect`` box, so a dark
    band at the top/bottom of the game image does not shrink it.
    """
    g = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.int16)
    h, w = g.shape
    edge = max(2, w // 100)
    bg = int(np.median(np.concatenate([g[:, :edge].ravel(), g[:, -edge:].ravel()])))
    away = np.abs(g - bg)
    diff = away > 12
    full_screen = abs(w / h - aspect) < 0.03 * aspect
    cols = np.nonzero(diff.mean(0) > 0.35)[0]
    if cols.size == 0:
        return None
    x0, x1 = int(cols[0]), int(cols[-1]) + 1
    vw = x1 - x0
    if vw >= 0.94 * w:
        # Video fills the window (viewer in fullscreen). Dark game edges can fool the
        # border test, so take the whole window, letterboxed to the aspect if needed.
        vh = min(h, round(w / aspect))
        top = (h - vh) // 2
        return 0.0, top / h, 1.0, (top + vh) / h
    vh = min(h, round(vw / aspect))
    if vw < 0.4 * w:
        return None
    row_score = diff[:, x0:x1].mean(1)
    csum = np.concatenate([[0.0], np.cumsum(row_score)])
    window = csum[vh:] - csum[: h - vh + 1]
    y0 = int(np.argmax(window))
    # Only viewer chrome is perfectly flat. A night scene is nearly as dark at its edges but never
    # flat, and the HUD is there too: cutting it off would take the minimap away.
    beside = np.hstack([away[y0:y0 + vh, :max(0, x0 - 2)], away[y0:y0 + vh, x1 + 2:]])
    if beside.size and float((beside <= 3).mean()) < 0.97:
        return (0.0, 0.0, 1.0, 1.0) if full_screen else None
    return x0 / w, y0 / h, x1 / w, (y0 + vh) / h


def crop_frac(frame: np.ndarray, rect: Rect | None) -> np.ndarray:
    if rect is None:
        return frame
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = rect
    return frame[int(y0 * h): int(y1 * h), int(x0 * w): int(x1 * w)]


def encode_jpeg(frame_bgr: np.ndarray, quality: int = 75) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()


class BlackWatch:
    """Says when a picture has stayed black for longer than a loading screen."""

    def __init__(self, after_s: float = 8.0) -> None:
        self.after_s = after_s
        self._since: float | None = None

    def black(self, frame: np.ndarray, now: float) -> bool:
        if int(frame[::8, ::8].max()) > 16:
            self._since = None
            return False
        if self._since is None:
            self._since = now
        return now - self._since >= self.after_s


class WindowCapture:
    """Grabs a target window's pixels without touching the capture device.

    Windows Graphics Capture, or on Linux the X11 window's own picture: the window may be behind others.
    As the fallback it copies the visible screen area with mss (the window must be uncovered).
    """

    def __init__(self, title_substrings: Iterable[str], max_width: int = MAX_WIDTH,
                 crop: Rect | None = None, auto_crop: bool = True, game: bool = False,
                 fps: float = MAX_FPS) -> None:
        """``crop``: fixed video area (fractions of the window). With ``auto_crop`` and no
        fixed crop, the video area is detected from the first frame. ``game``: the window is a PC
        game, so the picture is its whole client area, whatever its shape (16:10, ultrawide)."""
        self.game = game
        self.fps = self.max_fps = fps
        self.title_substrings = tuple(title_substrings)
        self.max_width = max_width
        self.window: WindowInfo | None = None
        self.backend = "none"
        self.fixed_crop = crop
        self.auto_crop = auto_crop and crop is None and not game
        self.crop: Rect | None = crop
        self.crop_detected = crop is not None
        self._detect_failures = 0
        self._wgc = None  # background window stream (Windows Graphics Capture), if available
        self._sct = None
        self.frame_t = 0.0  # when the picture that ``grab`` gave out last arrived (time.monotonic)
        self.error: str | None = None  # why there is no picture, if that is known
        self._shot_size: tuple[int, int] | None = None

    @property
    def source_name(self) -> str:
        return self.window.title if self.window else ", ".join(self.title_substrings)

    def _open(self) -> bool:
        self.close()
        self.window = (find_game_window if self.game else find_window)(self.title_substrings)
        if self.window is None:
            return False
        self.crop = self.fixed_crop  # re-detect after the window changed
        self.crop_detected = self.fixed_crop is not None
        self._detect_failures, self._shot_size = 0, None
        try:
            self._wgc = _plat.open_stream(self.window.hwnd, self.max_width, crop_frac, resize_max_width, self.max_fps)
            if self._wgc is not None:
                self._fit_client()
                self._wgc.crop, self._wgc.newest.fps = self.crop, self.fps
                self._wgc.auto_crop = self.auto_crop
                self.backend = self._wgc.name
        except Exception as exc:
            self._wgc = None
            log.warning("Window stream failed (%s); using screen copy", exc)
        if self._wgc is None:
            if self.game and self.fixed_crop is None:
                self.crop = (0.0, 0.0, 1.0, 1.0)  # screen copies hold the client area only
            self._sct = mss.MSS()
            self.backend = "screen copy (keep the window uncovered)"
        log.info("Capturing window %r via %s", self.window.title, self.backend)
        return True

    def _fit_client(self) -> None:
        """PC game: leave out the title bar and border, also after the window was resized."""
        if self.game and self.fixed_crop is None:
            self.crop = _plat.client_crop(self.window.hwnd) or (0.0, 0.0, 1.0, 1.0)

    @property
    def in_front(self) -> bool:
        """False when another window has the focus, so a PC game may ignore the controller."""
        front = _plat.foreground_window()
        return self.window is None or front is None or front == self.window.hwnd

    def grab(self) -> np.ndarray | None:
        """Latest BGR frame resized to ``max_width``; None if the window is gone/minimised."""
        if (self.window is None or not _plat.window_alive(self.window.hwnd)
                or (self._wgc is not None and self._wgc.closed)):
            if not self._open():
                return None
        if _plat.window_minimised(self.window.hwnd):
            return None
        if self._wgc is not None:
            if self.game:
                self._fit_client()
                self._wgc.crop = self.crop
            sizes = self._wgc.resized
            frame = self._wgc.latest()
            self.frame_t = self._wgc.frame_t
            if frame is not None and self.auto_crop and self._wgc.crop is None:
                if self.crop is not None:  # the window got another size: look for the video area again
                    self.crop, self._detect_failures = None, 0
                self._apply_detected(frame)
                if self._wgc.resized != sizes:  # it changed again while this one was measured
                    self._wgc.crop = None
                # Later frames arrive cropped at full resolution; this one is cropped post-resize.
                frame = resize_max_width(np.ascontiguousarray(crop_frac(frame, self.crop)), self.max_width)
            return frame
        rect = client_rect_on_screen(self.window.hwnd)
        if rect is None:
            return None
        left, top, width, height = rect
        if self.auto_crop and self._shot_size not in (None, (width, height)):
            self.crop, self._detect_failures = None, 0  # another size: look for the video area again
        self._shot_size = width, height
        self.frame_t = time.monotonic()
        try:
            shot = self._sct.grab({"left": left, "top": top, "width": width, "height": height})
        except Exception as exc:  # e.g. the screen is locked, or the window lies outside every screen
            self.error = f"the screen cannot be copied: {exc}"
            return None
        self.error = None
        frame = np.asarray(shot, dtype=np.uint8)[:, :, :3]  # BGRA -> BGR (view)
        if self.auto_crop and self.crop is None:
            self._apply_detected(frame)
        return resize_max_width(np.ascontiguousarray(crop_frac(frame, self.crop)), self.max_width)

    def set_fps(self, fps: float) -> None:
        """Fewer pictures than the capture was opened for (the preview), or all of them again."""
        self.fps = fps
        if self._wgc is not None:
            self._wgc.newest.fps = fps

    def wait_new(self, timeout: float) -> bool | None:
        """Sleeps until there is a newer picture than the last ``grab``. False: none came in time. None: a
        screen copy, which is made on request, so nothing tells when the screen has changed."""
        return self._wgc.newest.wait(self.frame_t, timeout) if self._wgc is not None else None

    def wake(self) -> None:
        """End a ``wait_new`` early."""
        stream = self._wgc
        if stream is not None:
            stream.newest.wake()

    DETECT_ATTEMPTS = 60  # ~2-3 s of frames before settling for the full window

    def _apply_detected(self, frame: np.ndarray) -> None:
        # A blank/black frame (viewer still starting, loading screen) can't be measured: retry.
        rect = detect_video_rect(frame) if float(frame.mean()) > 6.0 else None
        if rect is None:
            self._detect_failures += 1
            if self._detect_failures < self.DETECT_ATTEMPTS:
                return
        self.crop = rect or (0.0, 0.0, 1.0, 1.0)
        self.crop_detected = rect is not None
        if self._wgc is not None:
            self._wgc.crop = self.crop
        log.info("Video area %s: %s", "detected" if rect else "not found, using full window",
                 ", ".join(f"{v:.3f}" for v in self.crop))

    def close(self) -> None:
        if self._wgc is not None:
            self._wgc.stop()
            self._wgc = None
        if self._sct is not None:
            try:
                self._sct.close()
            except Exception:
                pass  # nothing is copied with it any more
            self._sct = None


# ------------------------------------------------------------- capture card
def list_capture_devices() -> list[str]:
    """Names of video capture devices (Media Foundation on Windows, V4L2 on Linux). Opens nothing."""
    try:
        from cv2_enumerate_cameras import enumerate_cameras

        return [c.name for c in enumerate_cameras(_plat.CARD_BACKEND)]
    except Exception as exc:  # pragma: no cover
        log.warning("Could not list capture devices: %s", exc)
        return []


class CardCapture:
    """Reads the capture card directly (no Elgato Studio / viewer needed - and nothing
    can pop up over the picture). Only one program can use the card at a time, so the
    viewer app must be closed. Opened at 1080p, which is plenty for vision and light
    on USB bandwidth."""

    def __init__(self, device_name: str, max_width: int = MAX_WIDTH, width: int = 1920,
                 height: int = 1080, fps: int = 60, max_fps: float = MAX_FPS) -> None:
        self.device_name = device_name
        self.max_width = max_width
        self.size = (width, height, fps)
        self.backend = f"capture card ({_plat.CARD_BACKEND_NAME})"
        self.crop: Rect | None = (0.0, 0.0, 1.0, 1.0)  # the card delivers only the game picture
        self.crop_detected = True
        self.error: str | None = None
        self._newest = Newest(max_fps)
        self.frame_t = 0.0  # see WindowCapture
        self._stop = threading.Event()
        self._cap = None
        self._thread: threading.Thread | None = None

    @property
    def source_name(self) -> str:
        return self.device_name

    def _open(self) -> bool:
        from cv2_enumerate_cameras import enumerate_cameras

        dev = next((c for c in enumerate_cameras(_plat.CARD_BACKEND) if c.name == self.device_name), None)
        if dev is None:
            self.error = f"Capture device '{self.device_name}' not found"
            return False
        w, h, fps = self.size
        for _ in range(5):  # the previous user (preview) may still be releasing it
            if self._stop.is_set():
                return False
            params = [cv2.CAP_PROP_FRAME_WIDTH, w, cv2.CAP_PROP_FRAME_HEIGHT, h, cv2.CAP_PROP_FPS, fps]
            if _plat.CARD_BACKEND == cv2.CAP_V4L2:  # UVC cards need MJPG for 1080p60 over USB
                params = [cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"), *params]
            cap = cv2.VideoCapture(dev.index, dev.backend, params)
            if cap.isOpened():
                ok, _ = cap.read()
                if ok and not self._stop.is_set():  # else nobody would release it any more
                    self._cap = cap
                    self.error = None
                    return True
            cap.release()
            self._stop.wait(0.4)
        self.error = (f"Could not open '{self.device_name}'. Close Elgato Studio (or any app using the card) "
                      "- only one program can read it at a time.")
        return False

    GONE = "Capture card stopped delivering frames (unplugged or taken by another app?)"
    STALE_S = 1.0  # a card sends 60 pictures a second, also of a scene that stands still
    REOPEN_S = 3.0  # without a picture for so long, it is opened again

    def _reader(self) -> None:
        last = -math.inf  # open it now
        while not self._stop.is_set():
            ok, frame = self._cap.read() if self._cap is not None else (False, None)
            if not ok:
                if self._cap is not None:  # else ``_open`` has said why
                    self.error = self.GONE
                if last > -math.inf:
                    self._stop.wait(0.5)
                if time.monotonic() - last >= self.REOPEN_S and not self._stop.is_set():
                    if self._cap is not None:
                        self._cap.release()
                        self._cap = None
                    try:
                        if self._open():
                            log.info("The capture card '%s' is back.", self.device_name)
                    except Exception as exc:  # noqa: BLE001 - try again later: without this thread it never comes back
                        self.error = f"Could not open '{self.device_name}': {exc}"
                    last = time.monotonic()
                continue
            self.error = None
            arrived = last = time.monotonic()
            if self._newest.due(arrived):
                self._newest.put(resize_max_width(frame, self.max_width), arrived)

    def grab(self) -> np.ndarray | None:
        if self._thread is None:
            # Also opened there: a card that is missing or taken keeps ``_open`` busy for seconds, and the window would hang.
            if self._stop.is_set():
                return None  # closed
            self.error = "the card is being opened"
            self._thread = threading.Thread(target=self._reader, name="CardCapture", daemon=True)
            self._thread.start()
        frame, self.frame_t = self._newest.get()
        if frame is not None and time.monotonic() - self.frame_t > self.STALE_S:
            self.error = self.error or self.GONE  # the reader may hang in the driver
            return None  # the last picture says nothing about now
        return frame

    def set_fps(self, fps: float) -> None:
        """See WindowCapture."""
        self._newest.fps = fps

    def wait_new(self, timeout: float) -> bool | None:
        """See WindowCapture."""
        return self._newest.wait(self.frame_t, timeout) if self._thread is not None else None

    def wake(self) -> None:
        """See WindowCapture."""
        self._newest.wake()

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None


CARD_PREFIX = "card:"


def make_capture(source: str, window_titles: Iterable[str], crop: Rect | None = None, game: bool = False,
                 fps: float = MAX_FPS):
    """source = 'window' (viewer / game window) or 'card:<device name>'. ``game``: the window is a PC
    game itself, not a viewer. ``fps``: at most so many pictures per second."""
    if source.startswith(CARD_PREFIX):
        return CardCapture(source[len(CARD_PREFIX):], max_fps=fps)
    return WindowCapture(window_titles, crop=crop, game=game, fps=fps)
