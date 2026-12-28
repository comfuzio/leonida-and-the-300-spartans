# A small recognition model for the game's HUD

Leonida reads the minimap and the compass with hand-written rules. For button prompts, the phone, hearts, padlocks,
wanted stars and the health bar, a small model of our own could do that on this PC, without AI calls. This folder
holds everything to train and check one. **There is no trained model here and the app does not use one yet**: that
needs real pictures from the game.

| File | What it does |
|---|---|
| `generate.py` | Draws practice pictures and knows where everything in them is |
| `label.py` | Marks the elements in your own recordings |
| `hud.py` | The kinds of elements, the label format, and how the model's answer is read |
| `train.py` | Trains, and writes the ONNX file |
| `check.py` | Runs the ONNX file with OpenCV, as the app would, on pictures it has never seen |

## Set up

Give the training tools an environment of their own. PyTorch is large, and the app does not need it.

```powershell
python -m venv .venv-model
.venv-model\Scripts\python -m pip install -U -r tools/model/requirements.txt
```

`generate.py`, `label.py` and `check.py` also run in the app's own environment.

## Run it

```powershell
python tools/model/generate.py models/look --count 40     # look at some practice pictures
.venv-model\Scripts\python tools/model/train.py --out models/hud --minutes 60
python tools/model/check.py models/hud.onnx
```

`check.py` shows for every kind of element:

- **precision**: how much of what the model reported is really there;
- **recall**: how much of what is there it found.

An element counts as found if the reported box and the true one share at least half of their area. The last line is
the time for each picture. The target is under 10 ms and a few MB.

`models/` is ignored by git, like every `.pt` and `.onnx` file.

## What is needed from you

Drawn pictures are only a start. The size and look of the round buttons and the R1 plate were measured in the game.
The shapes of the phone, hearts, padlocks, stars and the health bar are guesses. To go on:

1. Tick **Record footage** in the app and play a few sessions that differ: day and night, rain, on foot, driving, with the
   phone open, in a shop or restaurant, with the police after you, with low health.
2. Mark them: `python tools/model/label.py latest` (or the name of a recording). Mark **everything** of these
   kinds in a picture, or leave the picture out with N. A few hundred pictures are a sensible first try, with 50 or
   more of every kind; how many it really takes, only the check will tell.
3. Train with all recordings but one or two:
   `train.py --out models/hud2 --start models/hud.pt --recording <folder> <folder>`
4. Check with the ones you kept out: `check.py models/hud2.onnx --recording <folder>`. It refuses recordings the model
   has learnt from.

Recordings and labels stay on your PC. Do not put them into the repository: they are pictures of the game.

The labels are in `hud.json` in the recording's folder, next to the Lab's `labels.json`. The format is described
at the top of `hud.py`.

## What it cannot do

- It says where the health bar is, not how full it is.
- It does not read words: a prompt is a place and a button.
- Pictures are stretched to 640 x 384, which suits 16:9. Very wide PC screens would need training of their own.

## Licences

| Used for | What | Licence |
|---|---|---|
| Model, pictures, tools | Written for Leonida; no code or weights taken from other models | MIT, like Leonida |
| Training | PyTorch | BSD-3-Clause, parts under Apache-2.0, MIT and similar |
| Writing the ONNX file | onnx, onnx-ir, ml_dtypes / onnxscript / protobuf | Apache-2.0 / MIT / BSD-3-Clause |
| Pictures, running the model | OpenCV / NumPy | Apache-2.0 / BSD-3-Clause |
| Letters in the drawn pictures | Rubik, the font built into OpenCV 5 | SIL Open Font License 1.1 |

These are installed by pip and not part of this repository. The font is only used to draw; no font file is copied.
The practice pictures contain nothing from the game.
