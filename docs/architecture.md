# How Leonida works

[Back to the README](../README.md)

The desktop app runs on Windows and Linux (see [Linux](../README.md#linux)) and has two parts:

- A fast local OpenCV reflex loop steers along the GPS route and frees the car when it is stuck.
- An AI that you choose (Claude at first), as a slow planner, picks the next high-level action every few seconds. Examples: set a waypoint on the map, autodrive there, walk to the collectible, press the prompt.

It reads nothing from the game itself: no game files, memory reading, injection or mods. It only sees what you see and presses what you could press. The same app works on a console through a capture card and PS Remote Play, and on a legit PC release through the game window.

Some goals need no planner: `goals.py` has fixed rules for them, which check every step on the screen, and `goal_list.py` does several in turn.

**Bring your own API key**, or a local model. The app runs on your own account, and the log shows what each call costs. Nobody else pays for your tokens, and nobody sees your key.

```
capture card ─(MSMF, direct)─┐
viewer / game window ─(WGC)──┴► frame (≤1024 px)
                                   │
              ┌─ up to 60/s, local ┴───────────────────────────────┐
              │ vision_gps: minimap route + compass pin → PD steer │
              │ stuck detector, button sequences (autodrive)       │
              └───────────────┬────────────────────────────────────┘
                              ▼
                   controller.py (VIIPER) ─ DualSense ─► Remote Play app ──► PS5/PS4
                              ▲               └─ Xbox 360 ──► PC game
JPEG every few s ──► claude_brain (Sonnet 5.6, structured JSON) ─ high-level action
                              ▲
                    ign_scraper: relevant guide excerpt
```

| File | Role |
|---|---|
| `capture_win.py`, `capture_x11.py` | Platform parts of capture: Win32 + Windows Graphics Capture + F12 hook; X11 window list + pynput F12 |
| `paths.py` | Per-OS data folder (`%LOCALAPPDATA%\Leonida`, `~/.local/share/Leonida`) |
| `capture.py` | Reads the capture card directly (MSMF), or a window via Windows Graphics Capture, which works even when the window is covered. Auto-crops the video area, encodes JPEG, and runs the global F12 keyboard hook |
| `vision_gps.py` | Minimap route mask, top compass waypoint pin, PD steering + throttle, stuck detector, preview overlay |
| `controller.py` | Thread-safe virtual pad (through VIIPER; uinput by default on Linux; ViGEmBus as an older option on Windows): non-blocking taps, `release_all()`, dry-run mode |
| `viiper_pad.py` | Client for VIIPER's local API: plugs in a USB Xbox 360 / DualShock 4 / DualSense controller and streams its state |
| `traffic.py` | Sees cars and people in front with a small recognition model (YOLOX-Nano, on this PC): distance, how fast they come nearer, gas and brake. Slower and earlier when the road is hard to see. `tools/sim/drive.py --in dark` tries that |
| `looming.py` | Notices anything the vehicle is about to run into, because it grows in the picture. Leonida's own code, no model |
| `shooting_range.py`, `range_plan.py`, `range_losses.py`, `tools/range_sim.py` | Groundwork, not used by the app yet: whom to shoot at a range and when; the fixed groups, learned by watching a round once; and a pretended range to try both |
| `hunting.py`, `assets/gta_vi_hunting.json` | Groundwork, not used by the app yet: the hunting missions, the animals, what the guides say and how certain it is |
| `hunt_eyes.py`, `hunt_shot.py`, `tools/hunt_sim.py` | Groundwork as well: the red spots that focus shows, one shot through the scope or none, and a pretended hunt to try it |
| `hunt_steps.py`, `tools/hunt_world.py` | Groundwork as well: the order of a whole hunt, from the save to the delivery, and a pretended world full of trouble |
| `criminal_profile.py`, `profile_dialog.py`, `profile_popups.py` | GTA VI's criminal profile: a calculator with unofficial numbers, its page, and counting the game's pop-ups (off at first) |
| `range_place.py` | Groundwork as well: compares the view with a start picture and gives the steps and degrees back that the character has moved |
| `range_aim.py`, `tools/range_hard.py` | Groundwork as well: one closed aiming loop that learns the stick in every round and checks every shot, and a pretended range about as hard as the real one to try it |
| `range_targets.py`, `range_hud.py` | Groundwork as well: finds the real targets of the alien and the hunting range, and reads points, multiplier, clock and bullets from the display |
| `range_figures.py` | Groundwork as well: finds the zombies, the robbers (and the officers, who are friends) and the saloon robots |
| `range_look.py`, `tools/range_world.py`, `tools/range_drawings.py` | Groundwork as well: joins the readers for the aiming loop (a picture in, places in degrees, turning and points out), and the pretended range as drawn camera pictures to try the whole chain without the game. `tools/range_replay.py` tries it on recorded pictures instead, one at a time, held still |
| `defence.py` | Sees in the picture that somebody grabs the character (Square prompt) or that the police are after them (red and blue compass bar) |
| `goals.py` | Simple goals without any AI: which sentences count, and the fixed rules from step to step |
| `mapindex.py` | Sets a destination with the map's Index: goes through the lists with the D-pad, checks every press on the screen, compares the distances |
| `cab.py` | Books a RydeMe cab on the phone, walks to it, gets in and waits until the ride is over; checks every step on the screen |
| `minimap_icons.py` | Finds the waiting cab and the ring round the destination on the minimap, with drawn pictures of them |
| `menutext.py` | Reads one line of menu text, and the distance on the map, by comparing it with drawn letters (no model, no download) |
| `homing.py` | Walks closer to a place to scan by the controller's vibration |
| `signs.py` | Finds button signs, a heart and a padlock in the game's prompts, with drawn pictures of them |
| `couple.py` | Jason and Lucia as a couple: partner menu, kiss, chat, holding hands. Presses only what the picture offers |
| `scan.py` | Scans places with the phone's WAiNK app: finds the marker, aims and checks the result |
| `meditate.py` | Meditating: breathes with the triggers as the two rings show it, and holds the two dots with the sticks |
| `refuel.py` | Refuels beside a pump: Services, Refuel, R2 while its sign is there; reads the fuel ring and tries once more |
| `savegame.py` | Saves over one chosen save in the pause menu; reads every row and the question first, and never presses Square |
| `workout.py` | Bench press and kettlebell: starts, lifts at the right pace, reads the counter and stops when it is full |
| `fitness.py` | Reads the phone's Fitness app from a tilted phone (level, ring, goal, workout window) and picks the next kind of exercise. Tried on drawn pictures only, not used by the agent yet |
| `wheelie.py` | Rides a motorbike on its back wheel: reads the wheel height from the number plate and balances with the gas |
| `autodrive.py` | The game's own autodrive: button presses, and what the cinematic camera's bars and prompt say about it |
| `behaviours.py` | Behaviour tab settings: polite / de-escalation rules for the AI, care detours, characters |
| `profiles.py` | Separate platform profiles (video/input path, viewer windows, button legend) and game profiles (game window, map button, autodrive sequence, HUD notes) |
| `learned.py`, `notes_dialog.py` | Menu and map steps that worked before, repeated without an AI call, and notes about earlier goals (SQLite, on this PC only) |
| `claude_brain.py` | Claude call: image + objective + guide → validated `Decision`; handles prompt caching, refusal fallbacks and cost tracking |
| `ai_providers.py` | The other brains (OpenAI, Gemini, Hetzner, OpenAI-compatible) behind the same interface, plus the model/price catalogue |
| `local_ai.py` | Local Ollama / LM Studio models (loopback only) and the randomized-image vision check |
| `ign_scraper.py` | Fetches a guide URL, splits it into sections, and picks the ones that match the objective. Sites that block scripts are fetched through Claude's web_fetch tool instead |
| `leonida_guides.py` | Reads and checks E-Arena's Leonida guides (JSON target lists), finds them in the site's index, and picks the targets a request covers. No AI calls |
| `places.py` | GTA VI places by name, kind and area, from a built-in list (no guide search, no AI call); `tools/update_places.py` refreshes it, and a weekly GitHub job opens a pull request when there is new data |
| `guide_sources.py` | The guide sites Leonida reads (E-Arena, IGN, PowerPyx, PSNProfiles, PlayStationTrophies, TrueTrophies, GTA Wiki, GTABase, GameFAQs, Game8 and more) with their article selectors |
| `guide_finder.py` | Searches those sites for an objective or trophy (Claude web search limited to the known domains) |
| `achievement_planner.py` | "Get me this achievement": finds guides, reads them, returns an ordered step list for the queue |
| `missions.py` | The target queue the agent works through |
| `progress.py` | Your collected/unlocked records (`%LOCALAPPDATA%\Leonida\progress.json`), used to skip what you already have |
| `reports.py` | Session report (HTML + Markdown + screenshots of each find) and the all-time progress report |
| `footage.py` | Records every planner call (frame, prompt context, decision) and stores your labels |
| `lab.py` | Replays recordings against any model, scores them and writes the comparison report (also a CLI) |
| `agent.py` | Two-tier loop and button-sequence runner. The planner runs on a worker thread, and `finally` always zeroes the pad. Its other methods are in the parts below, which `Agent` inherits |
| `agent_base.py` | The agent's settings and limits, and what several parts use |
| `agent_plan.py`, `agent_goals.py`, `agent_targets.py` | Asking the AI and starting what it says; the goals without AI; targets, the character's needs, switching characters |
| `agent_moves.py`, `agent_autodrive.py`, `agent_tasks.py` | Steering, traffic and walking; button sequences and the game's autodrive; trouble with people, wheelie, scan and other tasks |
| `app.py` | PySide6 GUI: the window itself, Start, Pause and Stop, the preview, the self-test. Its other methods are in the parts below, which `MainWindow` inherits |
| `window_build.py` | Builds all tabs, and connects the buttons |
| `reflexes.py`, `agent_reflexes.py` | Quick reactions without the AI: thrown off the bike, the "get up" prompt, "Wasted" and "Busted" (the last two off by default) |
| `guard.py`, `agent_guard.py` | Goals without AI: when to stop at once (arrest, death, police, no picture, no controller, nothing moves, the player), and pausing the game |
| `night.py` | The morning report of a list: one page, a small log, pictures up to a size limit |
| `tools/long_list.py` | Hours of the list of goals in a drawn town with troubles on purpose; checks buttons, saves, memory, files and threads |
| `goal_list.py`, `window_goals.py` | The list of goals without AI: its steps, rounds and place in a file; the tab "Goals" |
| `window_ai.py`, `window_guides.py`, `window_games.py` | The AI key and models; guides, plans and the queue; the game, the platform and your own games |
| `window_pad.py`, `window_lab.py`, `window_updates.py` | The controller, its test and the co-pilot; the footage lab; About and updates |
| `setup_check.py`, `setup_dialog.py` | "Check my setup": what is missing on this PC and how to fix it. Only looks |
| `about.py`, `version.py` | About box, version number and project links |
| `updater.py` | Checks GitHub Releases and performs the confirmed self-update in a helper process |
| `build.py` | Builds, self-tests and zips the packaged Windows app (PyInstaller) |
