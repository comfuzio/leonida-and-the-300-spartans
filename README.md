# Leonida and the 300 Spartans

**An AI autopilot for open-world driving games, built for GTA VI's state of Leonida.** It watches the screen, plays with a virtual controller, and uses Claude as its brain.

> ⚠️ **Early development.** It drives, reads the GPS and plans with Claude, but expect rough edges and calibration work. Pull requests are very welcome. See [Contributing](#contributing).

The Windows desktop app has two parts:

- A fast local OpenCV reflex loop steers along the GPS route and frees the car when it is stuck.
- Claude vision, as a slow planner, picks the next high-level action every few seconds. Examples: set a waypoint on the map, autodrive there, walk to the collectible, press the prompt.

It reads nothing from the game itself: no game files, memory reading, injection or mods. It only sees what you see and presses what you could press. The same app works on a console through a capture card and PS Remote Play, and on a legit PC release through the game window.

**Bring your own Claude API key.** The app runs on your own Anthropic account, and the log shows what each call costs. Nobody else pays for your tokens, and nobody sees your key.

```
capture card ─(MSMF, direct)─┐
viewer / game window ─(WGC)──┴► frame (≤1024 px)
                                   │
              ┌──── 24 fps, local ─┴───────────────────────────────┐
              │ vision_gps: minimap route + compass pin → PD steer │
              │ stuck detector, button sequences (autodrive)       │
              └───────────────┬────────────────────────────────────┘
                              ▼
                   controller.py (ViGEm) ─ DualShock 4 ─► PS Remote Play app ──► PS5/PS4
                              ▲               └─ Xbox 360 ──► PC game
JPEG every few s ──► claude_brain (Sonnet 5.5, structured JSON) ─ high-level action
                              ▲
                    ign_scraper: relevant guide excerpt
```

| File | Role |
|---|---|
| `capture.py` | Reads the capture card directly (MSMF), or a window via Windows Graphics Capture, which works even when the window is covered. Auto-crops the video area, encodes JPEG, and runs the global F12 keyboard hook |
| `vision_gps.py` | Minimap route mask, top compass waypoint pin, PD steering + throttle, stuck detector, preview overlay |
| `controller.py` | Thread-safe virtual pad (DualShock 4 or Xbox 360): non-blocking taps, `release_all()`, dry-run mode |
| `profiles.py` | Separate platform profiles (capture/input) and game profiles (game windows, map button and autodrive sequence) |
| `claude_brain.py` | Claude call: image + objective + guide → validated `Decision`; handles prompt caching, refusal fallbacks and cost tracking |
| `ign_scraper.py` | Fetches a guide URL, splits it into sections, and picks the ones that match the objective |
| `agent.py` | Two-tier loop and button-sequence runner. The planner runs on a worker thread, and `finally` always zeroes the pad |
| `app.py` | PySide6 GUI |

## Setup

```powershell
python -m venv .venv
```
```powershell
.venv\Scripts\python -m pip install -U -r requirements.txt
```
- **ViGEmBus driver**: install or upgrade it to the latest release with `winget install --id ViGEm.ViGEmBus` (or `winget upgrade --id ViGEm.ViGEmBus`). The installer that vgamepad offers during `pip install` is an older version (1.17), so prefer winget. Close Leonida first; a reboot may be needed.
- **Claude API key**: create one at https://platform.claude.com/settings/keys. Paste it in the app's **Claude** tab and press **Save**. It is stored in Windows Credential Manager, never in the project folder, settings or logs. **Test** checks it with a free call. `ANTHROPIC_API_KEY` also works.

```powershell
.venv\Scripts\python app.py
```

## Video source (Capture tab)

- **How input reaches the console**: the capture card only carries video, so controls go through a Remote Play app connected to the console. Pick the virtual controller under **Controls → Controller**:
  - **DualShock 4** for Sony's PS Remote Play app (the default; it ignores Xbox pads).
  - **Xbox 360** for third-party clients such as Asobi (via Steam) or chiaki-ng, and for the PC game.
  - Use **Test input → START → Press once**: if the pause menu opens, input works. All Remote Play apps use Sony's Remote Play service, so keep more than one working option.
- **Platform** is either *PlayStation (capture card + Remote Play)* or *PC (native game window)*. It selects the video/input path and the controller-button legend Claude is given.
- **Game** selects game-specific window-title matches and default controls. The current built-in game profile is GTA VI; other games need their own calibrated profile before Leonida can make game-specific navigation assumptions.
- **Capture device: Elgato 4K X** reads the card directly. You don't need a viewer app and no overlay can get in the way. Only one program can use the card at a time, so **close Elgato Studio** first. The app shows the picture itself.
- **Viewer / game window** grabs a window such as Elgato Studio, PS Remote Play or the selected PC game's window. The window may be behind others but must not be minimised. Elgato Studio's toolbar pops up whenever the mouse moves over it and covers the minimap, so keep the mouse out of that window or use the direct device instead.

## Autodrive and the map (Controls tab)

The agent can use the game's own drive-to-waypoint feature. This is the cheapest way to travel: while the game drives, the agent sends no input and calls Claude only rarely. The planner's travel strategy is:

1. Open the map with **open_map**.
2. Move the cursor to the target with **map_cursor** (stick + triggers to zoom).
3. Set the destination with **interact**, then close the map.
4. Get in a vehicle and choose **autodrive**. The app plays the *Autodrive* button sequence once, then stays hands-off. The camera turns cinematic and the minimap disappears, which is expected.
5. When the minimap comes back (arrival), Claude is asked right away. It continues on foot with follow_gps / sprint / interact, for example to pick up a collectible.

The sequence format is `BUTTON` or `BUTTON:hold seconds`, comma-separated, using Xbox names. The default `DPAD_DOWN:1.2, START, B:1.2` means: hold D-pad down, tap Options, hold Circle. **Adjust these to what your game version actually needs.**

## Using it

1. **Dry run is on by default.** The agent captures, tracks the route and asks Claude, but **sends no controller input**. Use it to check the minimap box and steering arrow in the preview.
2. Untick *Dry run* only when you want the agent to play. The virtual pad is plugged in at Start.
3. **F12** (works system-wide) or **EMERGENCY RELEASE** zeroes every axis, trigger and button, cancels a running sequence and pauses the agent. These also release the pad: Pause, Stop, losing the video, and any error.

Env `LEONIDA_DRY_RUN=1` forces dry run regardless of the checkbox.

## Tuning

- **Minimap box** is given as frame fractions `x0, y0, x1, y1`. HSV ranges, the steering annulus and the player-arrow centre are in `MinimapConfig`. The compass strip is in `CompassConfig`. PD gains are in `SteeringController`.
- **Model**: `claude-sonnet-5-5` at effort `low` is the default. Opus 5.5 reasons better but is slower and costs about 2×. Haiku 5.5 is the cheapest. The log shows each call's tokens, latency and estimated cost.

## Caveats

- HUD colours, the map button and the autodrive sequence are calibrated from footage. Expect to tune them.
- Sites can block scrapers. If the guide fetch fails, the agent runs on screen + objective only.
- Single-player only. Using automation online may break the game's terms.

## Contributing

Every Spartan counts. You can contribute in any of these ways:

- **Open a pull request.** Fixes, HUD calibrations, new profiles and better prompts are all welcome. Use your own Claude tokens to test your changes (and to write them with Claude Code if you like).
- **Open an issue** with a short clip or screenshot when the agent gets confused. Real footage is the most valuable thing for tuning.
- Share working settings for your setup: capture card, platform, button timings.

Ground rules:

- Keep it **screen + controller only**. No memory reading, game-file mods or online cheating.
- **Never commit API keys.** The app keeps keys in Windows Credential Manager, so they never belong in the repo.
- Test with **Dry run** on, and never send inputs to a session someone else is playing.

## Support the project

If Leonida saves you some grinding and you want to keep the project running, you can donate through **PayPal to comfuzio@gmail.com**. Thank you!

## License and disclaimer

Released under the [MIT License](LICENSE). Copyright © 2026 comfuzio.

This is an independent fan project. It is **not affiliated with, endorsed by or sponsored by** Rockstar Games, Take-Two Interactive, Sony Interactive Entertainment, Microsoft, Elgato/Corsair or Anthropic. All trademarks belong to their owners. Game names are used only to describe compatibility. No game assets are included. Use it at your own risk and within the terms of the games and services you use.
