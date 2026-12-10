"""Inside a privileged Linux container (or on a real Linux PC): plug in Leonida's virtual Xbox and
DualShock 4 pads through uinput, move them, read the events back from the kernel, and unplug."""

import glob
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
print("/dev/uinput:", "present" if os.path.exists("/dev/uinput") else "missing",
      "| writable:", os.access("/dev/uinput", os.W_OK))

import libevdev  # noqa: E402

from controller import Controller  # noqa: E402

for kind in ("xbox", "ds4"):
    before = set(glob.glob("/dev/input/event*"))
    pad = Controller(pad_type=kind)
    print(f"{kind}: dry_run={pad.dry_run} error={pad.error}")
    if pad.dry_run:
        continue
    time.sleep(0.5)
    new = sorted(set(glob.glob("/dev/input/event*")) - before)
    print(f"{kind}: new input device(s): {new}")
    with open(new[0], "rb") as fd:
        dev = libevdev.Device(fd)
        print(f"{kind}: kernel sees '{dev.name}'")
        pad.set_axes(lx=1.0, rt=1.0)
        pad.hold("A")
        time.sleep(0.2)
        x = dev.absinfo[libevdev.EV_ABS.ABS_X].value
        print(f"{kind}: left stick X after full right = {x}")
    pad.close()
print("UINPUT CHECK DONE")
