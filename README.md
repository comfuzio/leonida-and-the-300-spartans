# Leonida and the 300 Spartans: an open-source AI autopilot for GTA VI

**It drives, reads the GPS and plans its next move in GTA VI (GTA 6) and other open-world games, on PS5 or PC.** Leonida watches the screen, holds a virtual controller, and lets an AI model decide what to do next: Claude, GPT, Gemini or a local model. Free, MIT-licensed, written in Python.

> ⚠️ **Early development.** Expect rough edges and calibration work; [where it stands](#where-it-stands-december-2026) says what works and what does not yet.

[![Build packages](https://github.com/comfuzio/leonida-and-the-300-spartans/actions/workflows/build.yml/badge.svg)](https://github.com/comfuzio/leonida-and-the-300-spartans/actions/workflows/build.yml)
[![Latest release](https://img.shields.io/github/v/release/comfuzio/leonida-and-the-300-spartans?include_prereleases&label=latest%20build)](https://github.com/comfuzio/leonida-and-the-300-spartans/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![Pull requests welcome](https://img.shields.io/badge/pull%20requests-welcome-brightgreen)](CONTRIBUTING.md)

![Leonida's window with a drawn coast road: it follows the route on the minimap and the waypoint on the compass](docs/screenshots/main.png)

**[Download](#download-windows)** · **[First steps](#first-steps-windows-and-a-ps5)** · **[How it works](docs/architecture.md)** · **[Help build it](#help-build-it)** · **[Changelog](CHANGELOG.md)**

> **This is not a PC port of GTA VI.** Leonida contains no game files or game code and cannot run the game. You need your own legal copy, running on your own console or PC; Leonida only looks at the picture and presses controller buttons. It has nothing to do with other projects that have "Leonida" in their name.

## How it plays

- **It sees what you see.** The picture comes from a capture card, a Remote Play window or the PC game's window. OpenCV follows the GPS line on the minimap and steers, on your own computer.
- **It presses what you could press.** A virtual controller (a DualSense for the PS5, through [VIIPER](https://github.com/Alia5/VIIPER)), and nothing else. No mods, no memory reading, no injection.
- **It plans with the AI you choose.** Bring your own API key, or run a local model with Ollama or LM Studio. The log shows what each call costs.
- **Some goals need no AI at all**: driving to a place, a workout, refuelling, saving. They cost nothing, and you can put them [in a list](#a-list-of-goals-goals-tab).
- **You stay in charge.** Dry run is on at every start, and F12 lets go of all controls at once.

## Where it stands (December 2026)

| | Status |
|---|---|
| Following the GPS route on a motorbike | **Works.** 800 m through traffic on a PS5, with a right turn, without crashing |
| Riding a motorbike on its back wheel | **Works.** 400 m wheelie on a PS5, done in two saved games |
| Reading the minimap, always visible or dynamic | **Works** on recorded footage; driven so far only with the always-visible one |
| The virtual controller | **Works.** A DualSense from VIIPER, many hours on a PS5 through Asobi. It also feels the vibration the game sends |
| Scanning places with the WAiNK app | **Works.** 14 scans on a PS5 in 7 to 26 seconds each, without AI calls |
| Running, feeling the way to a place by vibration | **Work** on a PS5; not in a release yet |
| Guides and target queue, with E-Arena guides | **Works** without an AI call for E-Arena guides |
| The AI travelling on its own | **In progress.** It sets a destination and calls a cab by itself, but has not finished a trip yet ([#42](https://github.com/comfuzio/leonida-and-the-300-spartans/pull/42)) |
| Goals without AI, the list of goals, the morning report | **New, not tried in the game.** Tested only in a drawn town, for eight simulated hours with troubles on purpose |
| GTA VI's autodrive | **Works** from test scripts on a PS5, trips of several km by bike and car; the AI has hardly used it yet |
| Workouts | **In the app, not tried there yet.** Test scripts trained both characters |
| Shooting ranges | **Not in the app yet.** Test scripts won 8 gold medals at Rodgers Ranch |
| Driving a car itself, other games | **Not tested enough.** Reports are very welcome |

**Next:** trying the goals without AI in the real game, the AI finishing a trip on its own, and moving the shooting ranges from test scripts into the app.

## Help build it

Leonida is young and made by very few people, so one contributor makes a real difference. You don't need GTA VI, a console or an API key to start: the tests run without any of them.

| If you... | You could |
|---|---|
| have a PS5 and a few minutes | try the [latest build](https://github.com/comfuzio/leonida-and-the-300-spartans/releases) and [tell us what broke](https://github.com/comfuzio/leonida-and-the-300-spartans/issues/new/choose) |
| know Python or OpenCV | improve driving, walking or reading the screen: see [how it works](docs/architecture.md) |
| play another open-world game | add or test a profile for it |
| use Linux | test the controller and window capture on your distribution |
| have opinions | join [which emergency reflexes should it have?](https://github.com/comfuzio/leonida-and-the-300-spartans/issues/82) |

Setup takes a few commands: [CONTRIBUTING.md](CONTRIBUTING.md). If you like the idea, a star helps other people find it.

## Screenshots

| List of goals | AI providers and models | Behaviour |
|---|---|---|
| ![Goals tab](docs/screenshots/goals.png) | ![AI tab](docs/screenshots/ai-providers.png) | ![Behaviour tab](docs/screenshots/behaviour.png) |

| Footage lab | Criminal profile | About |
|---|---|---|
| ![Lab tab](docs/screenshots/lab.png) | ![Criminal profile page](docs/screenshots/criminal-profile.png) | ![About box](docs/screenshots/about.png) |

![HUD calibration: drag the minimap box, click the player arrow and the route line](docs/screenshots/calibrate.png)

The window is the real one; the picture of the road in it is drawn, and the queue and the numbers are examples. The minimap box, the route arrow and the compass pin are Leonida's own detection on that picture. `.venv\Scripts\python docs\make_screenshots.py` makes them again. No picture of a game belongs in this repository.

The code, the two loops and what each file does: **[docs/architecture.md](docs/architecture.md)**.

## First steps (Windows and a PS5)

1. **Download** the app and unzip it (next section), then open `Leonida.exe`.
2. **Install the virtual controller**, [VIIPER](#the-virtual-controller): click the Windows Start button, type `powershell`, press Enter, and run `winget install Alia5.VIIPER`. Restart the PC, then start VIIPER from the Start menu.
3. **Connect to the PS5** with a Remote Play app (PS Remote Play, Asobi, chiaki-ng) and start the game. Turn your own controller off, so that Leonida's becomes player 1.
4. **Check the picture**: Leonida finds the Remote Play window by itself and shows it. The red corners should sit around the minimap. For a capture card, pick it in the **Capture** tab.
5. **Check the controller**: untick **Dry run**, open the **Controls** tab, choose **DualSense · VIIPER** and press **Test input → START → Press once**. The game's pause menu should open. This costs nothing.
6. **Choose the AI**, unless [goals without AI](#goals-without-ai-gta-vi) are enough for you: those need no key. In the **AI** tab, paste your own API key (the provider charges you for its use) or pick a local model.
7. **Say what you want** in the **Mission** tab, for example `Go to the nearest gym`, and press **Start**. Beside a goal that costs nothing you see **no AI needed**. Dry run is on again at every launch: with it on, Leonida watches and plans, which also uses the AI for the other goals, but presses nothing.

**Check my setup** at the top of the window does these checks for you: it says in green, yellow or red what is there and how to fix the rest. It opens by itself at the very first start, presses nothing, installs nothing and costs nothing.

**F12** or the red button lets go of all controls at once.

**The window** has seven tabs: **Mission** (what to do now, guides, the queue), **Goals** (a list without AI), **Capture** (picture and game), **Controls** (controller, autodrive, quick reactions, cabs, saving), **Behaviour**, **AI** (key, model, limits) and **Lab**. Everything can be reached with the Tab key and has a name for screen readers. On a small screen the tabs scroll.

## Download (Windows)

The easiest way is the packaged app: download `Leonida-<version>-windows-x64.zip` from the [latest release](https://github.com/comfuzio/leonida-and-the-300-spartans/releases/latest), unzip it anywhere you can write to (e.g. `Documents\Leonida`), and run `Leonida.exe`. No Python is needed. You still need **VIIPER** for the virtual controller (`winget install Alia5.VIIPER`) and, for everything but the goals without AI, your own key or a local model.

- Windows may show a SmartScreen warning because the app is not code-signed yet: choose **More info → Run anyway**.
- The packaged app updates itself from **About** (see [Updates](#updates)).
- To build it yourself: `.venv\Scripts\python -m pip install -U -r requirements-dev.txt`, then `.venv\Scripts\python build.py`. The output in `dist\` is self-tested before it is zipped. Official packages for Windows and Linux are built by GitHub Actions (`.github/workflows/build.yml`) and attached to each release automatically.

## Linux

Download `Leonida-<version>-linux-x64.tar.gz` from the [latest release](https://github.com/comfuzio/leonida-and-the-300-spartans/releases/latest), unpack it (`tar -xzf Leonida-*-linux-x64.tar.gz`) and run `./Leonida/Leonida`. It is built on Ubuntu 22.04, so it runs on that and newer distributions; a normal desktop already has the libraries it uses. On a minimal system, install them (Debian/Ubuntu names): `libgl1 libegl1 libfontconfig1 libdbus-1-3 libxkbcommon-x11-0 libxcb-cursor0 libxcb-icccm4 libxcb-keysyms1 libxcb-shape0 libevdev2`.

**Virtual controller**: there are two ways. **uinput** is the standard and needs no extra program. **VIIPER** plugs in a DualSense: choose it if you want the touchpad click (GTA VI's map button) in chiaki-ng, or vibration, which [WAiNK scans](#waink-scans) use to feel their way closer.

**uinput**: Leonida creates its Xbox / DualShock 4 pad through the kernel's `/dev/uinput`, which needs a one-time setup:

```sh
sudo modprobe uinput
echo uinput | sudo tee /etc/modules-load.d/uinput.conf
echo 'KERNEL=="uinput", MODE="0660", GROUP="input", OPTIONS+="static_node=uinput"' | sudo tee /etc/udev/rules.d/60-leonida-uinput.rules
sudo udevadm control --reload-rules && sudo udevadm trigger
sudo usermod -aG input "$USER"   # then log out and back in
```

Check it with `python packaging/linux/uinput_check.py` from a source checkout: it plugs in both pads and reads them back from the kernel. Without uinput access, Leonida stays in dry run and says why. chiaki-ng takes this pad's Back button as Share, not as the touchpad, unless you change it in its controller settings.

**VIIPER** ([what it is](#the-virtual-controller)) needs a 64-bit PC (x64 or ARM) and administrator rights to install:

1. Install the `usbip` tool. Ubuntu: `sudo apt install linux-tools-$(uname -r)`. Debian: `sudo apt install usbip`. On Arch and Fedora VIIPER's installer does it.
2. Install VIIPER: `curl -fsSL https://alia5.github.io/VIIPER/stable/install.sh | sh`. It also loads the kernel module `vhci-hcd` and starts VIIPER as a system service, now and with every start of the PC. It has to be the service, because plugging in needs root. Leonida itself does not. Run the same command to update.
3. Let your user open the DualSense directly, which SDL (and so chiaki-ng) needs for the touchpad click:

   ```sh
   echo 'KERNEL=="hidraw*", ATTRS{idVendor}=="054c", TAG+="uaccess"' | sudo tee /etc/udev/rules.d/70-leonida-viiper.rules
   sudo udevadm control --reload-rules
   ```

4. In Leonida, choose **Controls → Controller → DualSense · VIIPER**.

If VIIPER cannot plug the controller in, Leonida says what is missing. On Ubuntu that can happen after a kernel update: repeat step 1. `sudo systemctl disable --now viiper` stops the service, `sudo viiper uninstall` removes it. Check everything with `python packaging/linux/viiper_check.py` from a source checkout: it presses every button of the DualSense, Xbox 360 and DualShock 4 and reads them back. GitHub Actions runs it on Ubuntu 24.04 (ARM) and 26.04 (x64) every week. Not tried yet: a real Linux desktop with chiaki-ng and a PlayStation. If you do, please [tell us](https://github.com/comfuzio/leonida-and-the-300-spartans/issues).

- **Remote Play**: use [chiaki-ng](https://streetpea.github.io/chiaki-ng/). It accepts the virtual Xbox pad, which is the Linux default for the PlayStation profile.
- **Video**: the capture card works directly (V4L2). A window can be captured in an X11 session, and on a Wayland desktop when its program runs under XWayland (e.g. `QT_QPA_PLATFORM=xcb chiaki-ng`, or `SDL_VIDEODRIVER=x11` for Asobi): Wayland does not let apps copy native Wayland windows. Other windows may cover it, but it must not be minimised.
- **F12** works system-wide on X11. On Wayland it works while Leonida has focus; the on-screen button always works.
- **API keys** are stored in your desktop keyring (GNOME Keyring / KWallet via Secret Service). Without one, set `ANTHROPIC_API_KEY` (or the other providers' variables) instead.
- **Data** (logs, records, reports, footage) lives in `~/.local/share/Leonida`.
- **From source**: as below, plus a C compiler and the kernel headers for `evdev` (`sudo apt install gcc python3-dev linux-libc-dev libevdev2`). A Docker image that runs the tests, an X11 capture check and the build is in `packaging/linux/` (`docker build -f packaging/linux/Dockerfile -t leonida-linux . && docker run --rm leonida-linux`).

macOS isn't supported: it has no virtual-gamepad driver like VIIPER or uinput.

## Setup (from source)

```powershell
python -m venv .venv
```
```powershell
$env:VGAMEPAD_SKIP_VIGEMBUS_INSTALL = "true"; .venv\Scripts\python -m pip install -U -r requirements.txt
```
- **Virtual controller**: `winget install Alia5.VIIPER`, then restart Windows; see [the virtual controller](#the-virtual-controller). (`pip` is told to leave the older ViGEmBus driver alone.)
- **Claude API key**: create one at https://platform.claude.com/settings/keys. Paste it in the app's **AI** tab and press **Save**. It is stored in Windows Credential Manager, never in the project folder, settings or logs. **Test** checks it with a free call. `ANTHROPIC_API_KEY` also works. To use OpenAI, Gemini, Hetzner or another server instead, see [Choosing the AI](#choosing-the-ai-ai-tab).

```powershell
.venv\Scripts\python app.py
```

Tests (no game, capture card or API calls needed):

```powershell
.venv\Scripts\python -m pip install -U -r requirements-dev.txt
```
```powershell
.venv\Scripts\python -m pytest -q -n auto
```

## Video source (Capture tab)

- **How input reaches the console**: the capture card only carries video, so controls go through a Remote Play app connected to the console. Pick the virtual controller under **Controls → Controller**:
  - **DualSense · VIIPER** for a PlayStation, through PS Remote Play or Asobi. This is what Leonida is tested with.
  - **Xbox 360 · VIIPER** for games on this PC.
  - The rest is under [the virtual controller](#the-virtual-controller).
  - **One controller at a time.** A PS5 game listens only to player 1. While Leonida drives, turn your own controller off (hold its PS button for about 10 s) and close tools like DSX that make extra virtual pads. Otherwise Leonida's pad becomes a guest ("Press L1+R1 to join in") and the game ignores it. The virtual pad stays connected between runs; **Controls → Unplug controller** disconnects it when you want to play yourself.
  - Remote Play apps and Steam Input often ignore a controller while their window is in the background. So **Test input** and a live **Start** bring the Remote Play client (Asobi, PS Remote Play, chiaki-ng) or the PC game to the front first. If that fails, the log says so: click the window yourself.
  - Use **Test input → START → Press once**: if the pause menu opens, input works. All Remote Play apps use Sony's Remote Play service, so keep more than one working option.
- **Platform** is either *PlayStation (capture card + Remote Play)* or *PC (native game window)*. It selects the video/input path, the viewer window titles and the controller-button legend the AI is given.
- **Game** selects the game-specific parts: the game's window title (PC), the map button, the autodrive sequence, and what the AI is told about the HUD. The built-in profile is GTA VI. Other games need their own calibrated profile in `profiles.py` before Leonida can make navigation assumptions about them.
- **Capture device: Elgato 4K X** reads the card directly. You don't need a viewer app and no overlay can get in the way. Only one program can use the card at a time, so **close Elgato Studio** first. The app shows the picture itself.
- **Viewer / game window** grabs a window such as Elgato Studio, PS Remote Play or the PC game. The window may be behind others but must not be minimised. Elgato Studio's toolbar pops up whenever the mouse moves over it and covers the minimap, so keep the mouse out of that window or use the direct device instead.

## The virtual controller

Leonida plays through a controller that exists only in software. On Windows it uses [VIIPER](https://github.com/Alia5/VIIPER), a separate free program by Alia5 that is actively developed. To the PC it looks like a real USB controller, and it is the only option with a **DualSense** and with vibration.

1. Install it with `winget install Alia5.VIIPER` (VIIPER 0.10 or newer). `winget upgrade Alia5.VIIPER` updates it.
2. **Restart Windows** when it says so: that finishes the signed usbip-win2 driver.
3. Start VIIPER from the Start menu and keep it running (icon near the clock). Leonida talks to it on `127.0.0.1:3242`, on this PC only.

Without winget, use VIIPER's own installer in PowerShell, `irm https://alia5.github.io/VIIPER/stable/install.ps1 | iex`, or download `viiper-windows-amd64.exe` from [its releases](https://github.com/Alia5/VIIPER/releases) and run it with `install` from an administrator terminal. VIIPER is GPL-3.0; Leonida contains none of its code. Thank you, Alia5!

**Older option: ViGEmBus.** Its project was [archived in 2023](https://github.com/nefarius/ViGEmBus) and gets no more fixes, so new users should not start with it. If you already have it, it keeps working: choose a **ViGEmBus (older driver)** entry under **Controls → Controller** (DualShock 4 for PS Remote Play, Xbox 360 for PC games). A controller you chose before stays chosen.

**Linux** uses the kernel's own uinput by default, which needs no extra program. VIIPER works there too; see [Linux](#linux).

## PC games on this computer

Leonida also plays games that run on this PC. Pick **Platform: PC (native game window)** and the **Game**; choosing a PC-only game switches the platform for you. Leonida then captures the game's own window and plugs in a virtual Xbox controller, which the game sees as a normal pad.

| Game | Window | Minimap / route | Map | Autodrive |
|---|---|---|---|---|
| **GTA VI** | `Grand Theft Auto VI` | bottom-left, teal waypoint route + top compass pin | BACK | yes |
| **GTA V** (Enhanced or Legacy) | `Grand Theft Auto V` | radar bottom-left; purple = your waypoint, yellow = mission | START (pause menu opens on the map) | no |
| **Cyberpunk 2077** | `Cyberpunk 2077` | round minimap top-right; yellow = tracked quest, teal = gig | BACK (check your bindings) | no |

- **The right window**: Leonida looks for the game itself and skips browsers, chats and folders that only mention it in their title. The whole picture is used, also at 16:10 or ultrawide.
- **Keep the game in front**: many games ignore a controller while they are in the background. If you switch to another window, Leonida lets go of the controls and makes no AI calls until the game is in front again.
- **Run the game borderless or windowed**: exclusive fullscreen may not be capturable. GTA V supports `-borderless` in its launch options.
- **All GTA VI settings** (PS5) are listed in [docs/gta-vi-settings.md](docs/gta-vi-settings.md): what each one does, and which ones matter for Leonida.
- **GTA VI's minimap setting** can be always visible or dynamic: Leonida recognises both sizes by itself. Always visible is the better choice for long drives, because there is no route to read while the dynamic map is hidden (Leonida then steers by the compass pin).
- **Calibrate once**: the GTA V and Cyberpunk HUD values are estimates. Set a waypoint in the game so a route shows on the minimap, then press **Calibrate…** next to the Minimap box in the Capture tab:
  1. Drag a box around the minimap.
  2. Click the player arrow.
  3. If the route is not found, click the route line: Leonida samples its colour (this also covers HUD colour options, colour-blind modes and white routes such as Cyberpunk's custom waypoint).

  The dialog runs the route tracker on every change and shows "Route found" or what is missing. It works on the live picture, or on a recorded frame when you open it from the Lab. **Save** keeps the calibration per game, on top of the built-in profile; **Reset to game defaults** undoes it.
- **Add your own game**: press **Add…** under Game in the Capture tab. Enter its name, window title, where it runs, its map button, whether it has autodrive or a compass bar, and short notes for the AI. Then open the game and press **Calibrate…**. No code is needed.
- **Share games**: **Export…** saves the selected game, with your calibration, as a `.leonida-game.json` file. **Import…** adds a file someone shared. Imported files are checked field by field and never replace a built-in game. Read the notes for the AI shown before importing: they become part of the AI's instructions.
- **Cyberpunk**: a custom waypoint's route is white, which the route tracker cannot follow; track a quest or gig instead, or let the AI steer by the screen.
- Games without autodrive or a compass bar tell the AI so, and an autodrive choice becomes plain GPS following.
- Single-player only. Never use automation in online modes (GTA Online, etc.).

## Co-pilot: your own controller and the AI together (Controls tab)

With **Co-pilot** ticked, Leonida reads your own controller (for example a DualSense on the PC) and sends it through its virtual pad, so the console only ever sees **one** controller, always player 1:

- While you don't touch your controller, the AI drives.
- **Move a stick or press a button** and your input goes straight to the game. The AI pauses and the log says "YOU have the controller".
- After the idle time (default 5 s) without input, or at once when you **hold L3+R3 for a second**, control goes back to the AI. It looks at the screen again first, so a new waypoint you set counts.
- With the agent stopped, your controller still works through Leonida's pad, so you can just play.

Setup (Windows):
1. Install **HidHide**, a free tool from the makers of ViGEmBus, from [its releases page](https://github.com/nefarius/HidHide/releases). It asks for administrator rights once. DSX Premium's "hide controller" option uses HidHide too.
2. Open **HidHide Configuration Client**. Under *Applications*, add `Leonida.exe` (or the `python.exe` you run Leonida with). Under *Devices*, tick your controller and **Enable device hiding**. Now Asobi / PS Remote Play no longer see your controller, but Leonida does.
3. In Leonida: tick **Co-pilot**, press **Refresh**, pick your controller and set the idle time. Leonida's own virtual pad is never offered or read.

Notes: the PS and Create buttons, touchpad gestures, rumble and lights are not passed through yet; a touchpad press is. On Linux, Leonida reads the controller the same way, but hiding it from the Remote Play client depends on that client.

## Autodrive and the map (Controls tab)

The agent can use the game's own drive-to-waypoint feature. This is the cheapest way to travel: while the game drives, the agent sends no input and calls Claude only rarely. The planner's travel strategy is:

1. Open the map with **open_map**.
2. Move the cursor to the target with **map_cursor** (stick + triggers to zoom).
3. Set the destination with **interact**, then close the map.
4. Get in a vehicle and choose **autodrive**. The app plays the *Autodrive* button sequence once, then stays hands-off. The camera turns cinematic and the minimap disappears, which is expected. Without a vehicle of its own, in GTA VI it can call a **RydeMe** cab from the phone instead of taking someone's car.
5. On arrival the app switches back to the normal camera and Claude is asked right away. It continues on foot, for example to pick up a collectible (see below).

**Long trips**: with **Let the game drive long trips** (on by default), Leonida switches to autodrive without asking Claude once it has followed the route to your own destination for about 8 seconds and the destination is not on the minimap yet. The game keeps to the traffic rules; Leonida's own steering does not know stop signs. Mission routes (yellow) are left out. If the cinematic camera ends on the way, the game lets go of the vehicle while it is still rolling: Leonida brakes, using the minimap to tell the speed, and then asks Claude what happened. It does not keep a distance to the vehicle in front while braking.

**Keeping distance**: with **Keep distance to cars and people in front** (on by default), Leonida looks at the road up to 20 times a second (8 while it stands) while it steers a vehicle itself. A small recognition model on your PC finds cars, bikes and people, without AI calls. Leonida takes the gas away or brakes before it runs into them and waits behind a standing car. After 12 seconds it asks Claude whether that is a queue or a parked car; after 35 seconds it backs up and tries to get past. Distances are estimates from the size in the picture. Tested on a PS5 in GTA VI in daytime traffic with one pickup and an earlier version (looking more often, reckoning with the late picture and braking for people who step off the kerb were only simulated): it brakes, follows other cars and stops behind a queue at a red light. It still bumps into something now and then, for example trailers and trucks with an unusual load, which the small model does not always recognise. For those, Leonida also watches whether anything straight ahead grows in the picture, which tells how soon it would touch it without knowing what it is (`looming.py`). It needs to stand about as high as a car roof or higher, and it is left out in sharp bends. On a PS5 it braked for a truck and for trees that the pickup was heading for. When Leonida waits behind something that only reaches into the way from one side, such as a motorhome parked at the kerb, it steers round it if nobody is driving past there; this has not come up in the game yet. A car that stands right against the front is hidden behind your own roof: Leonida can then push against it for some seconds before it notices that it is stuck.

In GTA VI the vehicle must already be moving, and Options is pressed while D-pad down is held: `DPAD_DOWN:0.7+START, B:1.5` (`+` = while holding the button before). Leonida reads the cinematic camera's black bars and the prompt in the lower one, so it only presses Circle when the camera is up, and it notices when autodrive did not start or has ended. After two failed starts it drives itself. Driven on a PS5 with scripted answers, not with the real AI yet.

### Wheelies

GTA VI has a WHEELIE challenge: 0.4 km on the back wheel. Leonida holds the stick back, keeps the front wheel low and corrects the gas many times a second, without AI calls. It sees the height of the wheel from the number plate, which sinks in the picture as the front comes up.

1. Take a motorbike to the drag strip of the Gellhorn raceway and stop in the pink box at the start. That begins a time trial, which kept the strip free of racers.
2. Stand straight in a lane, with the pink marker right ahead.
3. Start Leonida with an objective such as `Ride a wheelie down the drag strip`.

On a PS5 this control completed the challenge on a Nagasaki SFB 1000, on the Gellhorn drag strip: about 15 seconds in one go at high speed, on the third try of the evening. An earlier, simpler version did it on a '72 Dinka Enduro. Both rides were started from a test script, not yet by the AI in the app. Other bikes may need other settings: on a Carbon RS the earlier version never managed it, and this one has not been tried there. A tap of the brake catches the bike when it is about to tip over backwards. A ride ends after 22 seconds at the latest. It does not look out for people or cars during the ride, so use an empty road and set the destination well before its end: Leonida brakes when it gets close (new, only tested on made-up pictures). Expect to fall off. F12 stops it at any time.

### WAiNK scans

For GTA VI's landmarks, curiosities and sculptures, Leonida uses the phone's WAiNK app by itself, without AI calls: it opens the scan camera, looks round for the small white marker, brings it into the frame, holds R1 and checks that the game shows the place's name. On a PS5, in two saves, it did 14 scans in 7 to 26 seconds each.

The game keeps a list of what you have found: map > PROGRESS > COLLECTIONS > WAiNK LOCATIONS.

1. Set the destination on the road beside the place, drive there and get off, with a free view of it. Stand on the verge or pavement: in the road drivers get out and hit you, and on private property people attack you or call the police.
2. Start Leonida with an objective such as `Scan the landmark here with WAiNK`.

If no marker is in sight all round, Leonida says so: go closer, or to another side. Vehicles carry the same marker, so do not park right in front of the place. Tried on a PS5.

**By vibration.** The controller vibrates about every 4 seconds near a place that you have not scanned yet, stronger the closer you are and the better you look towards it. With a VIIPER controller Leonida can feel that: when a scan finds nothing, it listens on all four sides, walks towards the strongest (up to 8 legs of about 8 m) and scans again, twice at most. It starts to feel a place from about 30 m. Tried on a PS5: from about 30 m, facing the wrong way, it walked right up to a monument in 56 seconds and then scanned it. While it walks it does not look out for traffic, so start it where no road lies between you and the place. The Remote Play app has to pass the vibration on: in Asobi, switch on *Haptics* in the settings of the console.

### Jason and Lucia, and workouts

In GTA VI Leonida knows the partner menu (hold D-pad right: message, meet up, "You drive", split up, switch), and beside the partner a kiss, a chat and holding hands with L2. It presses a button only when it recognises its sign in the picture, because Square without the L2 sign is a punch. In the partner menu it also reads the words, because Triangle is "Meet up" when you are apart and "Split up" when you are together. At the gym it starts the bench press or the kettlebell, lifts at the right pace, reads the counter (`REPS 8/14`) and stops when it is full.

The buttons and times were tried by hand on a PS5. How the signs look is drawn from that description, not from pictures of the game, so Leonida may not recognise them yet: then it presses none of the menu's buttons (it does hold D-pad right to open the menu, and L2 beside the partner), says so in the log with how near it was, and asks the AI.

### The last metres on foot

Sprinting gets the character close but overshoots small targets, so near the target the AI switches to slower, more precise moves:

- **sprint** runs toward the compass pin or route. It's for distance only.
- **walk** moves without sprinting and turns the camera gently. It's used for the last 20-30 metres.
- **approach**: when the AI can see the item on screen, it points at it in the frame. A local tracker follows that spot frame by frame (no extra AI calls), turns the camera to keep it centred, walks up, and stops once it's at the character's feet. Then the AI is asked again and presses the pickup prompt. If the item leaves the view, it stops and asks the AI too. The video shows the tracked spot with a small box.
- **look** turns the camera in place to search around the guide's spot before giving up on a target.

On foot, a stuck character makes the AI re-plan instead of triggering the vehicle's automatic reverse.

The sequence format is `BUTTON` or `BUTTON:hold seconds`, comma-separated, using Xbox names; `+` presses the next button while the one before is held. The default `DPAD_DOWN:0.7+START, B:1.5` means: hold D-pad down, tap Options while holding it, then hold Circle. **Adjust these to what your game version actually needs.**

## Using it

1. **Dry run is on by default.** The agent captures, tracks the route and asks Claude, but **sends no controller input**. Use it to check the minimap box and steering arrow in the preview.
2. Untick *Dry run* only when you want the agent to play. The virtual pad is plugged in at Start.
3. **F12** (works system-wide) or **EMERGENCY RELEASE** zeroes every axis, trigger and button, cancels a running sequence and pauses the agent. These also release the pad: Pause, Stop, losing the video, and any error.

Env `LEONIDA_DRY_RUN=1` forces dry run regardless of the checkbox.

### Goals without AI (GTA VI)

Some goals need no AI, no key and no money. **no AI needed** appears beside the goal while you type it:

| Goal | Before you press Start |
| --- | --- |
| `Go to my marker` | Set the marker on the map. Sit in your vehicle, or stand on foot if it is close. When it is too far to walk, Leonida stops, or takes a cab if you have allowed that (see below) |
| `Go to the nearest gym`, `gas station` or `food place` | Sit in your vehicle, or stand on foot, as above. Your character must have discovered such places: only those are in the map's Index |
| `Go to Muscle Sands` (a gym, food place, gas station, workshop, Pay 'n' Spray or car wash by its name) | The same. A name that several places have is left to the AI |
| `Take a cab to my marker`, `Take a cab to the nearest gym` | Stand on foot, near a road. The RydeMe app must be on the character's phone |
| `Work out`, `Bench press`, `Kettlebell` | Stand at the equipment, so that the Triangle prompt shows |
| `Meditate` | Stand at one of the meditation spots, so that the prompt `MEDITATE` with Triangle shows |
| `Refuel` | Sit in your own vehicle, standing right beside a free pump |
| `Go to the nearest gas station and refuel` | Sit in your own vehicle. It drives there first; when it does not stop close enough to a pump, drive up to one and write `Refuel` |
| `Save my game` | Write the name of the save to overwrite under **Controls**, **Save over**. Stand on foot in a quiet place, with no mission running |
| `Scan this place` | Stand near a WAiNK place, on foot |

Fixed rules do the steps and check each one on the screen. When a sign is missing or unclear, the police come, somebody
grabs the character or it takes too long, Leonida stops, lets go of everything and says why in the log. **Resume** tries it
again, or goes on with the next goal of a list. It does not hand over to the AI by itself, takes no vehicle
that is not yours, buys nothing except the cab and the fuel, and does not fight. Any word more in
the goal ("... and then rob the store") makes it a goal for the AI, and so does a queue. In a dry run it only says what it
would do first. Not tried in the game yet.

For a place, Leonida opens the map, looks through the Index, compares the distances, sets the destination and closes the map.
With many places this takes a minute or two. If more than one distance in ten cannot be read, it stops, because the nearest
place would be a guess; if fewer, the log says so. It needs the game's text in English.

**Meditating** takes about 3.5 minutes. Leonida holds Triangle, breathes with L2 and R2 as the two rings show it, holds the
two dots with the sticks, and stops when neither has been seen for 7 seconds. The steps come from four whole meditations with
a helper script on a PS5; Leonida itself has only done it with drawn pictures so far.

**Refuelling** holds Cross for "Services", chooses "Refuel", and holds R2 for at most 11 seconds. In a vehicle R2 is also the
accelerator, so Leonida only holds it while the game shows its R2 sign, and lets go when the vehicle moves. Afterwards it reads
the fuel ring above the minimap, and tries once more when the tank is not full. The fuel costs the game's money. Leonida cannot see
whose vehicle it is: use it only in your own. Tried only with a pretended pump so far.

**Saving** goes through the pause menu: Options, Game, Save. Leonida reads the whole list and overwrites only the save whose
name you wrote under **Save over**, with the same percent, and only when the game's question names it too. It stops when two
saves look alike, when it cannot read the name for sure, or when the question is another one. Square deletes a save in that
list, so Leonida's controller sends no Square at all until the minimap is back. It does not save with the police after you, or
within two minutes after police, a fight, "Wasted" or "Busted". Tick **Save after arriving** to save at the end of `Go to ...` and
`Take a cab ...` as well. After saving, the game may show the save under a new name: write that one there for the next time. How the
menu looks was only read in guides, so the first tries may well end with "not recognised". Loading a save often puts the
character at home, not where the game was saved. **Make a second save by hand first.**

**The cab costs the game's money**, from BuckMe: in guides about $20 for a short ride and over $300 across the map. In the
**Controls** tab, **Most a cab may cost** is $50 at first. Leonida reads the price on the phone before it books. When the cab
costs more, or the price cannot be read, it puts the phone away and says so in the log. `Go to my marker` and `Go to the
nearest ...` take a cab by themselves only when **Take a cab when it is too far to walk** is ticked, which it is not at first;
`Take a cab ...` always may. These limits do not count for cabs that the AI books. Leonida opens RydeMe on the phone, presses only "Book Ryde", waits, walks to the cab's icon on the minimap and gets in
when the game says "to get in your ride", or right beside the icon when only one car is there. During the ride it presses
nothing, so no extras are paid. It never books a second cab for the same goal. Built from public pictures and guides.

### A list of goals (Goals tab)

Put goals without AI one after the other, for example `Go to the nearest gym`, `Work out`, `Save my game`, and press **Start the
list**. Leonida goes on only when the picture shows that a goal is done.

- You choose how many times it does the list, the time at which no new goal begins, and whether it goes on or stops when a goal
  has failed twice. The place in the list is kept when you close the app.
- **When to stop.** Leonida stops and pauses the game after an arrest, a death or a wanted star, when the picture or the controller
  is gone, when nothing on the screen has changed for some minutes (you choose how many), and as soon as you press something on your own controller, if it
  is connected to this PC. This counts for every goal without AI. **Resume** goes on.
- **Morning report**: what was done when, what failed and why, and what it cost, with a picture at the end of every goal. It stays on
  this PC. You choose how much space the pictures may take; the oldest go first.
- **Criminal profile**: a small calculator for what moves Jason's and Lucia's profile, with unofficial numbers from players. It
  warns before "irredeemable", which cannot be undone. Leonida commits no crime because of this page.

Not tried in the game yet: stay near it the first times.

### Quick reactions (Controls tab)

Some things cannot wait for the AI or the next step. Leonida acts once, only after it has seen the sign in several pictures, and
then looks again. They do nothing in a dry run, when paused, or while you have the controller.

- **Let go at once when thrown off the bike** (on at first).
- **Get up at once**, and **"Wasted": let go** (off at first, until somebody has checked them with real pictures).

## Choosing the AI (AI tab)

Claude is the default and the most tested brain. You can switch to another provider with your own key for that service. Every key is stored in Windows Credential Manager, one entry per provider.

| Provider | Key | Models in the list (cheapest → strongest) | Notes |
|---|---|---|---|
| **Claude** (default) | `sk-ant-…` / `ANTHROPIC_API_KEY` | Haiku 5.5, Sonnet 5.6 (recommended), Opus 5.6, Fable 5.2, plus Sonnet 5.5 and Opus 5.5 | Guide search and fetching blocked pages use Claude |
| **OpenAI** | `sk-…` / `OPENAI_API_KEY` | gpt-6-luna, gpt-6.1-terra, gpt-6.2-sol (recommended), gpt-6.3-astra, plus older 6.x/5.x | Can also search for guides |
| **Google Gemini** | `AIza…` / `GEMINI_API_KEY` | 2.5/3.1/3.5 Flash-Lite, 3.6/3.8 Flash, Helium, Gemini 4 Hydrogen/Neon/Carbon, previews | 3.6/3.8 Flash double in price on 2027-01-01 |
| **Hetzner Inference** (EU, prices in €) | Inference Token from Hetzner Console / `HETZNER_INFERENCE_TOKEN` | GLM 5.3 Flash (only one with vision), GLM 5.3, Kolibri 1 | The text-only models can plan achievements but cannot drive |
| **Local model: Ollama** | none | the vision models you pulled (**Refresh** lists them) | Runs on this computer: no fees, nothing leaves the PC. Ollama's native API with structured outputs, at `http://localhost:11434` |
| **Local model: LM Studio** | none | the models loaded in LM Studio | Same, through LM Studio's server at `http://localhost:1234/v1` |
| **Other OpenAI-compatible** | optional | whatever the server offers (type a name or press **Refresh**) | Any other server or gateway, also on another machine (e.g. `http://192.168.1.5:8000/v1`) |

- Each model in the dropdown shows its price per 1M tokens (input / output) and a tier label, so you can trade cost for quality. Prices are from each provider's pricing page as of December 2026; the log and the Spend tile use them for estimates.
- **Refresh** lists every model your key can use; models not in Leonida's price list show "price unknown".
- **Effort** maps to each provider's own setting: OpenAI `reasoning.effort`, Gemini `thinking_level`, Hetzner `reasoning_effort`.
- Finding guides needs a Claude or OpenAI key, except Leonida guides on E-Arena, which need none. With only a Gemini/Hetzner key, paste a guide URL, press **Fetch**, then **Plan it**: the plan is built from that guide.
- **Local models**: start Ollama or LM Studio, load a *vision* model (e.g. a Qwen-VL, Gemma or Llama vision variant), pick it after **Refresh**, and press **Vision check**. Leonida sends a small random test image (shape, colour, background) and only passes the model if it reads it correctly and answers in Leonida's JSON format, so a model that cannot see is caught before it drives. Local servers are accepted only on this computer (localhost / 127.0.0.1); use *Other OpenAI-compatible API* for a server elsewhere. Small local models are slower and less accurate than the cloud ones: compare them in the [footage lab](#footage-lab-lab-tab-test-and-compare-models-without-the-console) first.
- Cheaper models misread the screen more often. Try a new model with Dry run on first.

## Behaviour (Behaviour tab)

Everything here is optional and off until you tick it, and Leonida does not assume your game has these mechanics: the AI acts only on what the screen shows.

- **Greet NPCs politely**: when a pedestrian is close and the game shows a greet / talk prompt, the AI may greet them once with the button you choose, then carries on. It never insults, pushes or attacks anyone.
- **De-escalate conflicts** (on by default): never start or join a fight or draw a weapon. If an NPC turns hostile or police appear, it calmly walks or drives away and resumes when it is calm.
- **Fight back when attacked** (on by default): only when a person keeps attacking and leaving does not help. Bare hands, until they give up, never against the police.
- **Breaking free and the police** (GTA VI, automatic): when somebody pulls the character out of the vehicle or holds them down, Leonida presses Square quickly at once, without waiting for the AI. It also sees a wanted level by the red and blue compass bar, tells the AI to get out of sight, and does not use the game's calm autodrive until it is over.
- **Care: sleep, eat, gym**: each has a tick box, the instruction the AI gets for the detour (edit it to match your game), and a timer. *when shown* means only when the game visibly shows the need (a meter or icon, a message, or the character's animation); a number of minutes also triggers it on a schedule. A detour pauses the current guide step and resumes it afterwards with its notes, without ticking anything off. The same detour won't repeat within 10 minutes.
- **Characters**: list the playable characters and the button sequence that switches to each, e.g. `Jason = DPAD_DOWN:0.6, DPAD_LEFT; Lucia = DPAD_DOWN:0.6, DPAD_RIGHT` (same format as Autodrive; check your game's controls). Set who you're *playing as*. With **Auto-switch**, a planned achievement step that names a character (the planner takes this from the guide) switches to them before starting. Without a sequence for that character, Leonida asks you in the log to switch yourself.

## Achievements, the queue and reports (Mission tab)

- **Get me this achievement**: type a trophy name or a goal ("all Letter Scraps") and press **Plan it**. Leonida searches the guide sites, reads the best two or three guides, and fills the **Queue** with one step per item, in travel order, with location hints. Missable warnings and parts that need you to play are shown in the log. Planning costs one search call plus one planning call (a few cents with Sonnet).
- **Places need no guide (GTA VI)**: Leonida knows about 3,300 places: gyms, gas stations, gun shops, barbers, banks, hotels, areas and more. Type `go to the nearest gym`, `gas station in Waning Sands` or a place's name in **Plan it** or as the Objective. **Plan it** then makes the target without a search or an AI call, and the AI gets the matching places with every objective that mentions one. Collectibles and missions are not in the list; they still come from guides. The data is made by volunteers and some places are missing.
- **Find guides** searches the same sites for the current Objective and loads the best matches. **Fetch** still takes any URL you paste.
- **Leonida guides from [E-Arena](https://e-arena.eu/leonida)** are target lists written for this app, so they become the queue directly: in the guide's order, with locations and completion signals, and without an AI call or an API key.
  - **Fetch** with a guide's page address, or the same address plus `/leonida.json`, queues the whole guide. Any site that serves the format works.
  - **Plan it** and **Find guides** look on E-Arena for the selected game first. The paid web search only runs when no guide there covers the request.
  - **Plan it** can queue part of a guide: an item's name, numbers (`Letter Scrap #12`, `Letter Scraps 5-12`, `first 10 Letter Scraps`), a kind (`all missions`) or a place (`Letter Scraps downtown`). Leave the Achievement box empty to queue the whole loaded guide.
  - Progress is remembered by the guide's address and the target's id, so it survives renamed or reordered targets.
- **Queue**: Start works through it target by target. With an empty queue, Start runs the single Objective as before. **+ Add** queues the Objective, **Have it** marks targets you already own, **Retry** sets them back to pending.
- **Items you already have are skipped.** Before each target, Leonida checks your records. At the spot, if the game shows the item was taken before (no item where the guide puts it, a ticked map icon, a counter that already includes it), Claude reports `already_collected` and the agent moves on. If it sees nothing and no sign of collection twice in a row, the target is marked *not found* and skipped.
- **Picked up by chance**: every pickup or trophy notification Claude reads on screen is recorded, even when it is not the current target. If that item is queued, it is ticked off and skipped later.
- **Reports**: each time the agent stops, a session report is written to `%LOCALAPPDATA%\Leonida\reports\<time>\report.html`. It lists everything collected, already owned, picked up on the way and unlocked, with screenshots, guides used and Claude cost. **Progress report** opens the all-time list.

## Footage lab (Lab tab): test and compare models without the console

1. **Record**: tick **Record footage for the Lab** (Control card) and play a session; Dry run is fine. Each frame the AI looked at is saved with exactly what it was told (objective, telemetry, its notes, the guide excerpt) and what it answered, in `%LOCALAPPDATA%\Leonida\footage\<time>\`. That is about 6 MB per 10 minutes.
2. **Browse**: open the **Lab** tab and drag the frame slider. The video view shows the recorded frame with the minimap and compass overlay. It uses the Capture tab's minimap box, so you can tune the box on recorded frames.
3. **Label**: for frames that matter, enter the correct answer: acceptable actions, target status, pickup and trophy pop-ups visible (`none` when nothing is visible; leave a field empty to not score it). **Copy AI** fills the fields from the recorded answer, so you only fix what is wrong. **Save** moves to the next frame.
4. **Replay**: pick any provider/model in the AI tab and press **Replay**. Leonida shows the estimated cost, then asks that model the same questions, frame by frame. **Labelled only** keeps it cheap.
5. **Compare**: **Report** opens a side-by-side table with every model run on the recording: valid answers, action and status accuracy, pickup/trophy precision and recall, agreement with the original model, latency and cost per frame. Each frame shows each model's answer, coloured against your label.

**Hazards** (collision awareness): label the visible hazard categories on the immediate planned path - `vehicle`, `pedestrian`, `animal`, `hostile_npc` or `other` - `none` when the path is clear, or leave it blank to not score the frame. A relevant hazard blocks, crosses or makes the path uncertain; distant/background actors don't count. Reports show category precision/recall and exact matches; runs recorded before `hazards_seen` existed are left out of this metric.

The same works from the command line, with the keys saved in the app:

```powershell
.venv\Scripts\python lab.py list
```
```powershell
.venv\Scripts\python lab.py run latest --provider openai --model gpt-6-luna --labelled
```
```powershell
.venv\Scripts\python lab.py report latest
```

**Share recordings**: a recording folder (frames + labels) is the most useful thing you can attach to an issue. It holds only game frames and prompt text, no keys.

## Tuning

- **Minimap box** is given as frame fractions `x0, y0, x1, y1`. HSV ranges, the steering annulus and the player-arrow centre are in `MinimapConfig`. The compass strip is in `CompassConfig`. PD gains are in `SteeringController`.
- **Fewer AI calls** (AI tab, both on by default): **Ask the AI only when needed** lets Leonida follow the route by itself while it goes well; it asks when it is stuck twice, the route ends or something changes, and otherwise looks every 30 s. **Repeat what worked** keeps the menu and map steps that led to a finished objective and repeats them without the AI when the same screen comes back for the same objective. They stay on your PC (`learned.db` in the data folder); **Forget** deletes them. Dry runs always ask the AI. **Spend at most** pauses a run that has cost this much by Leonida's own estimate (10 by default, in the currency of the Spend tile; 0 = no limit); **Resume** allows the same amount again. It cannot limit a model whose price Leonida does not know.
- **Notes…** (AI tab): your own tips, such as `rydeme` → "hold L2 in the cab for the options". The AI reads a note when the goal contains its words. When Leonida finishes a goal or cannot find something, it writes a note itself, so the next try starts with what it already knows.
- **Model**: `claude-sonnet-5-6` at effort `low` is the default. Opus 5.6 reasons better but is slower and costs about 2×. Haiku 5.5 is the cheapest. Opus 5.6 and Fable 5.2 need an Anthropic account that allows 30-day data retention (the normal setting). The log shows each call's tokens, latency and estimated cost.

## Caveats

- HUD colours, the map button and the autodrive sequence are calibrated from footage. Expect to tune them.
- The planner prompt asks the selected vision model to yield to visible traffic, pedestrians, animals and hostile NPCs.
  This is model guidance, not a guaranteed object detector. Built-in autodrive remains controlled by the game.
- Many guide sites (IGN, Fandom, PSNProfiles) answer scripts with HTTP 403. With an API key saved, Leonida then fetches the page through Claude's web_fetch tool on Claude Haiku 5.5 (about a cent per page). If that fails too, the agent runs on screen + objective only.
- **IGN does not let AI fetchers read its pages at all**, so use **Paste guide**: open the guide in your own browser, press Ctrl+A then Ctrl+C, and press **Paste guide** (Mission tab, next to Fetch). Leonida keeps the page's headings, so it can pick the right entry ("#12") later. The address in the box is kept as the source.
- If **Find guides** reports that your Anthropic organization limits web-search domains, Leonida retries without its site list and keeps only results from known guide sites.
- Single-player only. Using automation online may break the game's terms.
- **Crash or freeze**: Leonida writes `crash.log` in its log folder (**Open log folder**, below the log). It records crashes, errors, and what was running if the window stopped responding for 10 s. Please attach it to bug reports. A session log is limited to twice 10 MB; the oldest part is dropped.
- **"No virtual controller"**: Leonida cannot reach VIIPER, so nothing it chooses reaches the game. Start VIIPER from the Start menu. If it is not there, run `winget install Alia5.VIIPER` and restart Windows. On [Linux](#linux) the message says what to do. `VIGEM_ERROR_BUS_NOT_FOUND` means that a ViGEmBus controller is selected without its driver: choose a VIIPER one instead.

## Contributing

Every Spartan counts. [CONTRIBUTING.md](CONTRIBUTING.md) has the setup and a map of the code. You can contribute in any of these ways:

- **Open a pull request.** Fixes, HUD calibrations, new profiles and better prompts are all welcome. Use your own Claude tokens to test your changes (and to write them with Claude Code if you like).
- **Open an issue** with a short clip, screenshot or, best of all, a Lab recording folder when the agent gets confused. Real footage is the most valuable thing for tuning.
- Share working settings for your setup: capture card, platform, button timings.

Ground rules:

- Keep it **screen + controller only**. No memory reading, game-file mods or online cheating.
- **Never commit API keys.** The app keeps keys in Windows Credential Manager, so they never belong in the repo.
- Test with **Dry run** on, and never send inputs to a session someone else is playing.

## Updates

Leonida checks [GitHub Releases](https://github.com/comfuzio/leonida-and-the-300-spartans/releases) once a day at start-up; you can turn this off or check now under **About**. When a newer version is out, it shows the release notes and asks before doing anything.

**Update now** closes Leonida, installs the new version in a console window and starts it again. Your settings, API keys, records and footage are stored outside the program folder and are kept.

- **Packaged app** (`Leonida.exe`): downloads the release's build for your PC, backs up the current folder to `%LOCALAPPDATA%\Leonida\update-backup\<old version>\`, swaps the files and restarts. If copying fails, it restores the backup. Only the program's own `_internal` folder is mirrored; nothing else in the folder is deleted.
- **Git clone**: fast-forwards to the release tag. If you have local changes or are on another branch, it leaves your checkout alone and tells you to update with git.
- **Downloaded copy**: downloads the release from GitHub (only github.com addresses are accepted). Each file it replaces is saved first to `%LOCALAPPDATA%\Leonida\update-backup\<old version>\`.
- Then it installs the requirements into the same environment. A log is written to `%LOCALAPPDATA%\Leonida\logs\update-*.log`. If anything fails, the version you had starts again.

### Test builds

New features are first published as **test builds**: GitHub pre-releases tagged like `v0.6.2-beta.1`. Nobody gets them unless they tick **Include test builds (pre-releases)** in About. With it ticked, Leonida offers the newest version of either kind, so a tester goes 0.6.2-beta.1 → beta.2 → the final 0.6.2. The update box says when something is a test build.

Untick it to go back to normal releases. You keep the test build you have until a newer normal release comes out (the final 0.6.2 counts as newer than any 0.6.2 test build). If a test build gives you trouble, the previous version is in `update-backup`, or download any release from the Releases page.

Check from the command line with `.venv\Scripts\python updater.py` (add `--beta` to include test builds). Changes per version are in [CHANGELOG.md](CHANGELOG.md).

## About

Leonida and the 300 Spartans is made by **comfuzio**: [comfuzio.eu](https://comfuzio.eu) · [github.com/comfuzio](https://github.com/comfuzio). The app's **About** box shows the version and these links.

## Support the project

If Leonida saves you some grinding and you want to keep the project running, you can donate through **PayPal to comfuzio@gmail.com**. Thank you!

## License and disclaimer

Place data (`assets/gta_vi_places.json`): "GTA VI Landmarks Data" by gtadb.org and contributors, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), https://map.gtadb.org. Leonida ships a shortened copy: names, areas, rounded positions and kinds of place.

Hunting data (`assets/gta_vi_hunting.json`): facts in our own words from public guides, among them PowerPyx, KeenGamer, Game Rant, TheGamer, Space4Games and GTA BOOM; the file names the page for every line.

Criminal profile data (`assets/gta_vi_criminal_profile.json`): facts from ["How Criminal Profiles REALLY Work in GTA 6!"](https://www.youtube.com/watch?v=GuyKIaMguyE) by TheXclusiveAce, in our own words. Unofficial numbers. Thank you for the testing!

Car recognition (`assets/yolox_nano.onnx`): [YOLOX-Nano](https://github.com/Megvii-BaseDetection/YOLOX), copyright © Megvii Inc., unchanged, [Apache License 2.0](assets/yolox_LICENSE.txt).

Wheelies: Leonida's own code, inspired by ["Learning Bicycle Stunts"](https://faculty.cc.gatech.edu/~turk/paper_pages/2014_bicycle_stunts/index.html) (Tan, Gu, Liu, Turk; Georgia Tech, 2014). Thank you for showing the way!

Released under the [MIT License](LICENSE). Copyright © 2026 comfuzio.

This is an independent fan project. It is **not affiliated with, endorsed by or sponsored by** Rockstar Games, Take-Two Interactive, Sony Interactive Entertainment, Microsoft, Elgato/Corsair or Anthropic. All trademarks belong to their owners. Game names are used only to describe compatibility. Leonida contains no game files and changes none, and the pictures here are drawn. Use it at your own risk and within the terms of the games and services you use.
