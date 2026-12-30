# Contributing

Every Spartan counts. Code, footage, working settings and clear bug reports all help.

## Without writing code

- **Report a problem** with the [issue form](https://github.com/comfuzio/leonida-and-the-300-spartans/issues/new/choose). A Lab recording or a screenshot with the minimap visible is the most useful thing you can add.
- **Try it in the real game** with the [test plan](docs/game-test-plan.md): steps of about 5 minutes, the first ones without AI or button presses.
- **Share settings** that work for your capture card, platform or game.
- **Write a guide.** Leonida reads [E-Arena guides](https://e-arena.eu/leonida) directly.

Remove API keys, account names and other people's names from anything you upload.

## With code

Python 3.14 and 3.15 are tested.

```powershell
git clone https://github.com/comfuzio/leonida-and-the-300-spartans
cd leonida-and-the-300-spartans
python -m venv .venv
$env:VGAMEPAD_SKIP_VIGEMBUS_INSTALL = "true"
.venv\Scripts\python -m pip install -U -r requirements-dev.txt
.venv\Scripts\python -m pytest -q -n auto
```

The tests need no console, controller, driver or API key, and cost nothing.

| Area | Files |
|---|---|
| Main loop: decisions and actions | `agent.py`, `agent_*.py` |
| Minimap route, compass, steering | `vision_gps.py` |
| Walking to something on screen | `foot.py` |
| Rules for the AI, answers from the AI | `claude_brain.py`, `ai_providers.py`, `local_ai.py` |
| What is special about each game | `profiles.py` |
| Virtual controllers | `controller.py`, `viiper_pad.py` |
| Window | `app.py`, `window_*.py`, `ui.py` |

Every file and how the two loops fit together: [docs/architecture.md](docs/architecture.md).

## Ground rules

- **Screen and controller only.** No memory reading, game-file mods or online cheating.
- **Never commit API keys.** The app keeps them in the system's credential store.
- **Dry run in tests.** Never send input to a session someone else is playing.
- **No pinned versions.** `requirements.txt` has minimum versions only. A weekly check on GitHub installs the newest of everything and runs the tests.
- **Say what you checked,** and what you could not.
