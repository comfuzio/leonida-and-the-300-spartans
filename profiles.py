"""Independent platform and game profiles.

Platform profiles describe how Leonida receives video and presents controller buttons (console via
Remote Play and a capture card/viewer, or a native PC game window). Game profiles describe what is
specific to the game: its window title, map button, autodrive sequence and what Claude should know
about its HUD. Keeping them apart means a second game only needs a new GameProfile.

Both platforms use only the screen and a virtual controller - no game files, memory reading or
injection - so a legit PC release works the same way as the console.
(Design from comfuzio/leonida-and-the-300-spartans#4, rebuilt on the multi-OS code.)
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

from autodrive import GTA_VI_COMBO

from capture import DEFAULT_WINDOW_TITLES


@dataclass(frozen=True)
class PlatformProfile:
    key: str
    name: str
    viewer_window_titles: tuple[str, ...]  # windows that show the console's picture (empty: capture the game)
    captures_game_window: bool  # True: the game's own window is the video source
    button_legend: str  # explained to the AI so it can read on-screen prompts
    pad_type: str  # default virtual pad (controller.PAD_TYPES); the user can override it
    note: str
    stream_delay_ms: int = 100  # from the game to this PC; the user can change it


def _same_box(a, b) -> bool:
    return all(abs(x - y) < 0.006 for x, y in zip(a, b))


@dataclass(frozen=True)
class GameProfile:
    key: str
    name: str
    window_titles: tuple[str, ...]  # native game window matches (PC platform)
    open_map: str  # button that opens the full map
    autodrive_combo: str  # button sequence that starts the game's autodrive to the waypoint
    prompt_context: str  # what the AI should know about this game's HUD
    travel_notes: str = ""  # how to get around in this game, for the AI (built-in games only)
    guide_name: str = ""  # how guide sites name the game ("GTA VI"); defaults to ``name``
    # HUD geometry for the local trackers (fractions of the video; tune the minimap box in the Capture tab)
    minimap_roi: tuple[float, float, float, float] = (0.017, 0.758, 0.234, 0.970)
    minimap_center: tuple[float, float] = (0.495, 0.76)  # player arrow inside the minimap box
    # Other (box, arrow) pairs the game can use, e.g. GTA VI's smaller dynamic minimap
    minimap_alternatives: tuple[tuple[tuple[float, float, float, float], tuple[float, float]], ...] = ()
    # Buildings, water and animals (explore.py). "" = not known: the AI then goes by the prompts on screen.
    explore_notes: str = ""
    dive_button: str = ""
    surface_button: str = ""  # held to swim up when the air runs low
    air_bar: tuple[float, float, float, float] | None = None  # the oxygen meter without its icon, see read_air
    study_button: str = ""  # with the focus trigger LT held; "" = nothing to study in this game
    stick_dead_zone: float = 0.15  # how much of the left stick's travel the game ignores in a vehicle
    minimap_outer: float = 1.30  # how far from the arrow route pixels count (fractions of half the box)
    route_colors: tuple[str, ...] = ("teal", "purple", "yellow")  # names from vision_gps.ROUTE_COLORS
    has_compass: bool = True  # compass bar with a waypoint pin at the top of the screen
    has_autodrive: bool = True  # the game can drive itself to the waypoint
    autodrive_faster: int = 0  # presses of R2 for its fastest speed once it drives
    autodrive_bars: bool = False  # its autodrive runs in a cinematic camera with black bars (autodrive.py)
    struggle_button: str = ""  # pressed quickly to break free when somebody grabs the character (defence.py)
    run_button: str = "A"  # tapped to run on foot; "L3" = one click of the left stick starts it, two full speed
    wheelie: bool = False  # riding a motorbike on the back wheel was worked out for this game (wheelie.py)
    scan: bool = False  # scanning places with the phone was worked out for this game (scan.py)
    couple: bool = False  # the partner menu of Jason and Lucia: buttons tried by hand, signs never read in the game (couple.py)
    workout: bool = False  # the exercises: buttons and pace tried by hand, the counter never read in the game (workout.py)
    calibrated: bool = True  # False: HUD numbers are estimates until checked on real footage
    platforms: tuple[str, ...] = ("playstation", "pc")  # where the game runs
    # Sampled route colours saved with a user profile: ((name, ((lo, hi), ...), (r, g, b)), ...)
    extra_colors: tuple = ()
    custom: bool = False  # made in the app or imported from a file (custom_games.py)

    @property
    def search_name(self) -> str:
        return self.guide_name or self.name

    def vision(self, roi: tuple[float, float, float, float] | None = None, hud=None):
        """(MinimapConfig, CompassConfig) for this game; ``roi`` overrides the minimap box and ``hud``
        (calibration.HudOverrides) what the player calibrated: arrow position, look-ahead, colours."""
        from calibration import HudOverrides
        from vision_gps import CompassConfig, MinimapConfig, MinimapLayout
        hud = hud if hud is not None else HudOverrides()
        if roi is not None and _same_box(roi, self.minimap_roi):
            roi = None  # the profile's own box, as saved by the GUI (maybe by an older version)
        minimap = MinimapConfig(roi=roi or self.minimap_roi, center=self.minimap_center,
                                outer_radius=self.minimap_outer,
                                hsv_ranges=hud.hsv_ranges(self.route_colors, self.extra_colors))
        # A box or arrow the player set by hand is used as it is.
        if hud.center is None and roi is None:
            minimap.alternatives = tuple(MinimapLayout(*a) for a in self.minimap_alternatives)
        if hud.center is not None:
            minimap.center = tuple(hud.center)
        if hud.outer is not None:
            minimap.outer_radius = hud.outer
        return minimap, CompassConfig(enabled=self.has_compass, drop_pin=not self.custom)

    @property
    def color_names(self) -> tuple[str, ...]:
        """The colours this game can use: built-in names first, then its own sampled ones."""
        return (*self.route_colors, *(e[0] for e in self.extra_colors))

    def ai_context(self) -> str:
        """HUD notes plus what the game cannot do, for the AI's instructions."""
        extra = []
        if not self.has_autodrive:
            extra.append("This game has no autodrive: never choose autodrive - drive with follow_gps.")
        if not self.has_compass:
            extra.append("There is no compass bar at the top of the screen; the minimap route is the guide.")
        if not self.study_button:
            extra.append("This game has no animals to study: never choose study.")
        notes = "".join("\n\n" + n for n in (self.travel_notes, self.explore_notes) if n)
        return " ".join([self.prompt_context, *extra]) + notes


_WIN = sys.platform == "win32"

PLATFORM_PROFILES: dict[str, PlatformProfile] = {
    "playstation": PlatformProfile(
        key="playstation",
        name="PlayStation (capture card + Remote Play)",
        viewer_window_titles=DEFAULT_WINDOW_TITLES,  # per OS: Elgato/PS Remote Play, or chiaki-ng on Linux
        captures_game_window=False,
        button_legend=("Video comes from a capture card or a viewer window. The virtual controller is relayed to "
                       "the console through a Remote Play app. Action buttons use Xbox names: A=Cross, B=Circle, "
                       "X=Square, Y=Triangle, LB=L1, RB=R1, LT=L2, RT=R2, BACK=Touchpad, START=Options. On-screen "
                       "prompts show PlayStation symbols - translate them with this table. Careful: the cross symbol (it "
                       "looks like an X) is button A; button X is the square symbol."),
        # Windows: VIIPER, because ViGEmBus is archived; Sony's Remote Play app only takes PlayStation pads.
        # Linux: the kernel's own uinput; chiaki-ng takes any SDL pad.
        pad_type="viiper:dualsense" if _WIN else "xbox",
        note=("Video from the capture card (or a viewer window); input: virtual DualSense (VIIPER) -> Remote Play app."
              if _WIN else
              "Video from the capture card (or the chiaki-ng window); input: virtual Xbox pad -> chiaki-ng."),
    ),
    "pc": PlatformProfile(
        key="pc",
        name="PC (native game window)",
        viewer_window_titles=(),
        captures_game_window=True,
        stream_delay_ms=0,
        button_legend=("Video comes from the native game window. Native virtual Xbox controller: A, B, X, Y, LB, "
                       "RB, LT, RT, BACK=View, START=Menu. On-screen prompts show Xbox symbols."),
        pad_type="viiper:xbox" if _WIN else "xbox",
        note="Video from the selected game's window; the game sees a normal Xbox pad.",
    ),
}

GAME_PROFILES: dict[str, GameProfile] = {
    "gta_vi": GameProfile(
        key="gta_vi",
        name="Grand Theft Auto VI",
        guide_name="GTA VI",
        window_titles=("Grand Theft Auto VI", "GTA VI", "GTA6"),
        open_map="BACK",
        # Measured on PS5. Big map: minimap always visible. Small map: GTA VI's dynamic minimap.
        minimap_roi=(0.0166, 0.7587, 0.2344, 0.9740),
        minimap_center=(0.498, 0.749),
        minimap_alternatives=(((0.0176, 0.8194, 0.1748, 0.9740), (0.5, 0.775)),),
        autodrive_combo=GTA_VI_COMBO,  # used by hand on a PS5
        autodrive_bars=True,
        autodrive_faster=1,  # speed 1 / 2 / 3, L2 and R2 change it; it starts at 2
        struggle_button="X",  # Square; used on a PS5 against a car's owner and a police officer
        run_button="L3",  # Cross only makes the character jump
        wheelie=True,
        scan=True,
        couple=True,
        workout=True,
        stick_dead_zone=0.25,  # measured on PS5: at 0.23 a pickup holds its line for seconds
        prompt_context=("Leonida's route and compass tracking are calibrated for this game's HUD: the minimap with "
                        "the GPS route line is at the bottom-left, and the waypoint pin sits on the compass bar at "
                        "the top. The game has a built-in autodrive to the map waypoint. The WHEELIE challenge (0.4 km) "
                        "worked on the drag strip of the Gellhorn raceway: roll a motorbike into the pink box at the start "
                        "of the strip, which begins a solo time trial, stand straight in a lane, then choose wheelie. "
                        "The map's PROGRESS > CHALLENGES > VEHICLE page shows whether it is COMPLETED. WAiNK scans (landmarks, curiosities, sculptures): put the "
                        "destination on the road beside the place, drive there, get off, then choose scan."),
        # Diving tried on a PS5 on 25 December 2026; study_button is from guides.
        dive_button="RB", surface_button="A", study_button="RB",
        air_bar=(0.0352, 0.0365, 0.1240, 0.0469),
        explore_notes=(
            "Water and animals in GTA VI (from guides; if the game's own prompts differ, follow those):\n"
            "- swim with button RB dives, with button A it goes up. RB has to stay held to stay down: without it the "
            "character floats up slowly. A full breath lasts about 50 seconds. The oxygen meter (lungs) is at the top "
            "left; Leonida reads it by itself. Scuba gear is on some boats: hold Y at its prompt; it comes with a "
            "speargun.\n"
            "- LT focuses on an animal and shows what you can do; RB studies it. Each species counts once, in the wild "
            "or at the zoo.\n"
            # Tried on a PS5 on 25 December 2026.
            "Houses and training in GTA VI:\n"
            "- A door's prompt says Open while it is closed and Close while it is open: do not press Y at Close.\n"
            "- Reading: Y at Examine picks the thing up. Then RB opens it or turns the page, LB goes back, X flips it, Y at Show "
            "Text shows it as large plain text, B puts it back.\n"
            "- Over a railing or low wall: walk against it and press A.\n"
            "- Training only counts while its workout window is open (phone, Fitness app). Stand close until the prompt "
            "with a heart shows and press Y; a padlock there means it is done for now. A keeps the weight, then LT and RT together "
            "for each repetition, let go in between, until the counter is full. A punching bag has no prompt: stand at it "
            "and press X, and rest when the bar at the top left is short."),
        # Tried on a PS5 on 15 December 2026 ("Y" etc. are the pad names every platform legend explains).
        travel_notes=(
            "Getting around in GTA VI:\n"
            "- Left alone for a while, the game shows your character with black bars and no HUD. That is the idle "
            "camera, not a cutscene: do not wait, use walk with stick_y 1 for a second and the HUD comes back. Only "
            "wait if that changes nothing.\n"
            "- Never take someone else's vehicle: the police come, and an arrest costs thousands. Y takes the "
            "NEAREST vehicle, so before pressing it check that the nearest one is yours and that no other car "
            "is close or driving past. If one is, wait or walk away from it first.\n"
            "- Fallen off your bike: it is shown as a motorbike icon on the minimap. Walk right up to it, on the side "
            "without a pole or wall in between, and press Y. If nothing happens, use look to face the bike, step "
            "closer and press Y again.\n"
            "- No vehicle of your own nearby, or a trip you would rather not drive: take a RydeMe cab. It is cheap "
            "(about $20 for 500 m). 1) Set the destination on the map with A (the cross symbol; X only drops a marker) and close the map. 2) On foot, interact with "
            "DPAD_UP to open the phone. 3) Press the D-pad one step at a time until the name under the icons says RydeMe (first row, two to the right), then "
            "press A. 4) Check the destination and press A on Book Ryde. 5) Wait: a cab icon appears on the "
            "compass and minimap, and a message says the driver has arrived. It is often behind you: turn around. It may stop some 50 m away, so when the icon stops moving go there: use look until the cab icon is in the middle of "
            "the compass, walk straight ahead (stick_y 1). Roughly in the middle is "
            "enough: correct the rest with a little stick_x while walking, and walk 4-6 s at a time while the cab is "
            "still far, because it will not wait for long. Once you see the cab use approach on it. "
            "The cab can be any ordinary car: it is the one with the cab icon floating above it, standing still. It is "
            "waiting for you, so do not wait for it to drive off. "
            "Do not stand in front of it; it leaves after about two minutes. 6) Press Y once you stand within a step "
            "or two of the side of that car and no other vehicle is as close. The game may show 'to get in your ride', "
            "but often shows no prompt: do not wait for one. The driver inside is normal. 7) During the ride choose wait with "
            "hold_seconds 10-15 (ignore the DRIVER L2 menu, its extras cost money): the driver steers, although the route line stays visible (not follow_gps). "
            "You are dropped off next to the pin.\n"
            "- Jason and Lucia are a couple. The partner actions do what the partner menu (hold D-pad right) and L2 beside "
            "the partner offer. To meet: partner_meet calls them, then their place is on the map: go there. Together: "
            "partner_kiss, partner_chat, partner_hands (a walk hand in hand; a narrow door ends it), partner_drive to let "
            "them drive, partner_split to part. Never use interact or talk with X near the partner: without the L2 sign "
            "on the screen X is a punch.\n"
            "- The phone's Scooter Bros app lists your own vehicles, for when yours is lost.\n"
            "- Crouching (after pressing B on foot) makes the character slow: press B once more to stand up.\n"
            "- Eat at a restaurant or snack bar (fork and knife on the map): walk in through the door. Inside, the "
            "minimap shows the room: go to the fork and knife icon, at the till, not to a stool or table (SIT is only "
            "sitting). When STAFF MEMBER L2 appears at the bottom right use talk with button Y (Order), then A on a "
            "dish (heart = health) and B to close the list, which stays open. Then RB for each bite while the EAT or "
            "FINISH prompt is shown, no longer: without it RB ducks behind the counter. One dish is enough.\n"
            "At home in GTA VI (safehouse):\n"
            "- The map shows the floor you are on. Its icons have names when the "
            "cursor is on them (Your Bedroom, Penthouse Gym). Set one as the destination and walk to its pin. "
            "Doors open when you walk into them.\n"
            "- Eat and drink: Y at the fridge, D-pad to choose, A to take, then RB for each sip or bite. The icons show "
            "what it restores: heart = health, lightning = energy, eye = focus. Beer shows no benefit. Have one thing, not "
            "more: overeating makes the character gain weight. Hold X next to a table to put the rest down.\n"
            "- Sleep: only in Your Bedroom, and each character has their own side of the bed. No Rest prompt on one side: "
            "walk around to the other. Y to lie down, X for sleep, DPAD_UP changes when to wake up (choose "
            "morning, for daylight), A to sleep. The character wakes up in underwear: go to the wardrobe and "
            "press X (Dress) to put the last clothes back on. Y opens the full wardrobe; hold B to leave it.\n"
            "- Gym: stand at the equipment until its Triangle prompt shows, then choose bench_press or kettlebell: it starts "
            "the exercise and lifts until the counter (REPS 8/14, the goal is another one for each character) is full. A heart "
            "in the prompt means that it does something for the body, a padlock that it is over for now: do another one. For any "
            "other exercise press Y, confirm a weight with A (not one with a padlock), then use reps. "
            "If the exercise shows a meter with a marked zone instead, tap A (cross) to bring it into the zone. With the "
            "game's assist setting one tap is enough, and another every few seconds when it drifts, until 100%; without "
            "it, keep tapping A to stay inside the zone. A lock "
            "and 'You need time to recover' mean that exercise is over for now.\n"
            "- Leaving: at the control panel left of the Sky Garage doors hold A (Call my vehicle), choose a car, press "
            "A: you sit in it at street level at once. Y only calls the lift."),
    ),
    # PC games: run them in borderless/windowed mode so the window can be captured, single-player only.
    "gta_v_enhanced": GameProfile(
        key="gta_v_enhanced",
        name="Grand Theft Auto V (Enhanced / Legacy, PC)",
        guide_name="GTA 5",
        window_titles=("Grand Theft Auto V", "GTA5", "GTA V"),
        explore_notes=("Water in GTA V: air is the light blue bar under the minimap, beside health and armour. Go by the "
                       "prompts on screen for diving and going up."),
        open_map="START",  # the pause menu opens on the map
        autodrive_combo="DPAD_DOWN:1.2, START, B:1.2",  # unused: GTA V has no autodrive
        prompt_context=("Grand Theft Auto V HUD: the radar (minimap) is at the bottom-left; a route to a waypoint "
                        "you set is purple, a mission route is yellow. START opens the pause menu on the map: move "
                        "the cursor with the left stick, A sets or removes a waypoint, B closes the menu."),
        minimap_roi=(0.015, 0.785, 0.165, 0.975),
        minimap_center=(0.5, 0.62),
        minimap_outer=1.1,
        route_colors=("purple", "yellow"),
        has_compass=False,
        has_autodrive=False,
        calibrated=False,
        platforms=("pc",),
    ),
    "cyberpunk_2077": GameProfile(
        key="cyberpunk_2077",
        name="Cyberpunk 2077 (PC)",
        guide_name="Cyberpunk 2077",
        window_titles=("Cyberpunk 2077",),
        open_map="BACK",  # check your controller bindings (Settings -> Controls)
        autodrive_combo="DPAD_DOWN:1.2, START, B:1.2",  # unused: autodrive is off for this profile
        prompt_context=("Cyberpunk 2077 HUD: the round minimap is at the top-right with the player arrow in its "
                        "centre; the route to a tracked quest is yellow and to a gig teal. A custom waypoint's "
                        "route is white, which the route tracker cannot follow, so prefer tracking the quest or "
                        "gig. Open the map, move the cursor, set the destination with the on-screen prompt."),
        minimap_roi=(0.84, 0.03, 0.985, 0.29),
        minimap_center=(0.5, 0.5),
        minimap_outer=0.95,
        route_colors=("yellow", "teal"),
        has_compass=False,
        has_autodrive=False,
        calibrated=False,
        platforms=("pc",),
    ),
}

DEFAULT_PLATFORM = "playstation"
DEFAULT_GAME = "gta_vi"

# Games you made in the app or imported (custom_games.load_games fills this at start-up).
CUSTOM_GAMES: dict[str, GameProfile] = {}


def set_custom_games(games: dict[str, GameProfile]) -> None:
    CUSTOM_GAMES.clear()
    CUSTOM_GAMES.update({k: g for k, g in games.items() if k not in GAME_PROFILES})


def all_games() -> dict[str, GameProfile]:
    """Built-in games first, then yours (sorted by name)."""
    return {**GAME_PROFILES, **dict(sorted(CUSTOM_GAMES.items(), key=lambda kv: kv[1].name.lower()))}


def platform_profile(key: str | None) -> PlatformProfile:
    return PLATFORM_PROFILES.get(key or "", PLATFORM_PROFILES[DEFAULT_PLATFORM])


def game_profile(key: str | None) -> GameProfile:
    return GAME_PROFILES.get(key or "") or CUSTOM_GAMES.get(key or "") or GAME_PROFILES[DEFAULT_GAME]


def window_titles_for(platform_key: str | None, game_key: str | None) -> tuple[str, ...]:
    """Default window-title matches for a platform/game pair: the game's own window on PC, the
    viewer/Remote Play windows (independent of the game) on console."""
    platform = platform_profile(platform_key)
    return game_profile(game_key).window_titles if platform.captures_game_window else platform.viewer_window_titles


def parse_combo(text: str) -> list[tuple[str, float]]:
    """'DPAD_DOWN:0.7, START, B:1.5' -> [('DPAD_DOWN', 0.7), ('START', 0.15), ('B', 1.5)]. With "+" the next
    button is pressed while the one before stays down: 'DPAD_DOWN:0.7+START' -> [..., ('+START', 0.15)]."""
    from controller import BUTTONS

    steps: list[tuple[str, float]] = []
    for part in text.replace(";", ",").replace("+", ",+").split(","):
        part = part.strip()
        if not part:
            continue
        with_last = part.startswith("+") and bool(steps)
        name, _, hold = part.lstrip("+").partition(":")
        name = name.strip().upper()
        if name not in BUTTONS:
            raise ValueError(f"Unknown button '{name}' (use: {', '.join(sorted(BUTTONS))})")
        try:
            secs = float(hold) if hold.strip() else 0.15
        except ValueError:
            raise ValueError(f"Bad hold time in '{part}'") from None
        steps.append(("+" * with_last + name, max(0.05, min(5.0, secs))))
    if not steps:
        raise ValueError("Empty button sequence")
    return steps
