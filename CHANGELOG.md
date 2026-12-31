# Changelog

All notable changes to Leonida. Versions are tagged `v<version>` on GitHub; the in-app updater installs published releases.

## Unreleased

- **Linux desktop: window capture works on Wayland, and with other windows in front.** Leonida reads the window itself (X11 or XWayland) instead of the screen, which stayed black there, at up to 60 pictures per second. Asobi is found by itself. A picture that stays black now shows a warning instead of a green sign. Lists have an arrow again, a long model name ends in "…", and the window has Leonida's icon.
- **Shooting ranges: an officer right behind a robber holds back the shot (not in the app yet).** When any piece of an officer's outline looks out behind a robber, he is no longer a sure target, and the doubt lasts half a second. In pictures pasted together from real ones, about 95 % of the officers two or more half heads to the side are now noticed; hidden further or far away, many are still missed. The price: in 455 real pictures the loop fires in 162 instead of 177 ([docs/shooting-range.md](docs/shooting-range.md)).
- **Shooting ranges: the aiming loop reads how many bullets are left (not in the app yet).** It always believed in 33, but the recorded weapons hold 5 or 6, 20 or 33. The digits are now read correctly in all pictures looked at, before in half of them. In the simulation a weapon with 6 bullets now brings about as many points as one with 33. "Only heads at x5" was tried too; it costs points there, so it stays off.
- **Shooting ranges: fewer robbers are let go without a shot (not in the app yet).** In 455 real pictures the loop now fires at 177 of 184 sure robbers instead of 148 of 175. Light walls are no longer taken for officers, a far robber stays "sure" while the view moves, and a single wrong glimpse blocks the shots for half a second instead of three. A crash when a followed figure turned out of the picture is repaired.
- **Shooting ranges: the aiming loop tried on 1,228 real pictures, looking only (not in the app yet).** A new tool turns a pretended camera in a recorded picture and marks where each shot would land. Every shot was aimed at a real target, none at an officer. It showed three faults, all corrected: head shots too low on small figures, some shots fired while still turning, and a body point too low for aliens and zombies.
- **Shooting ranges: robbers and officers are read faster on a hot, slowed-down laptop (not in the app yet).** With one thread at about 60 % of the clock, a whole picture takes 43 instead of 108 milliseconds, and 15 instead of 34 around a known robber. In 455 real pictures every officer and every sure robber stayed the same ([docs/shooting-range.md](docs/shooting-range.md)).
- **Shooting ranges: readers and aiming loop work together in a simulation (not in the app yet).** The loop now plays whole rounds knowing only what it reads in drawn camera pictures. That showed two faults, both corrected: head shots fired too early, and an officer beside a robber's chest who did not hold back the shot ([docs/shooting-range.md](docs/shooting-range.md)).
- **Shooting ranges: aliens, zombies and saloon robots are found faster too, and followed (not in the app yet).** Zombies take 10 instead of 49 milliseconds a picture, aliens 22 instead of 39, and 3 to 9 around a known figure, with the same results as before ([docs/shooting-range.md](docs/shooting-range.md)).
- **Shooting ranges: robbers are found several times faster, and followed (not in the app yet).** The whole picture takes 0.03 instead of 0.11 seconds, a known robber about 0.015, so sliding robbers become possible. Officers half hidden behind a robber now hold back the shot too ([docs/shooting-range.md](docs/shooting-range.md)).
- **Shooting ranges: zombies, robbers and saloon robots are recognised (not in the app yet).** Zombies by their green skin, robbers by their striped shirt, robots by scarf and jacket. Police officers between the robbers are friends, and a robber right beside one is never a sure target. Tried on private pictures of six real rounds; the saloon at night does not work ([docs/shooting-range.md](docs/shooting-range.md)).
- **Hunting: the whole hunt in steps (GTA VI, not in the app yet).** Save, drive to the edge of the area, walk in, one shot, then D-pad up for a large animal, or carry a small one to the car and deliver it. A missed shot, a ruined animal, an attack or the police end it at once, so the save can be loaded. Tried in 2,000 hunts of a pretended world; walking, finding animals and reading the game's signs are still missing.
- **Hunting: finding the red spots, and one bullet or none (GTA VI, not in the app yet).** A spot counts only when it was not there before focus, so red plants, signs and blood are none. Leonida fires once, when even the worst of its last forecasts would have hit, and never with somebody near the line. In 500 simulated tries it ruined 1 animal instead of 51 and let 218 go. Everything is tried with drawn pictures and guessed numbers only; [docs/hunting.md](docs/hunting.md) lists the pictures from the game that are needed.
- **Hunting: the facts (GTA VI, not in the app yet).** All 16 missions of Bret Vogel that 100 % needs, with 38 animals, areas, weapons, and which animals attack, from public guides. Every line names its source and says how certain it is; what nobody knows says "unknown". The guides advise smaller rifles for small animals; Leonida keeps to the player's rule, sniper rifles only, and warns where that may ruin an animal.
- **Shooting ranges: one aiming loop that learns the stick and checks every shot (not in the app yet).** It measures how the view answers the stick in the first seconds, corrects with every picture, fires only when it is certain, and sees from the score whether it hit. In 200 simulated rounds of "Alien Beginner" the median is 9262 points and 80 % reach gold; the way the real rounds were played brings 2100 there. With a picture that is 0.5 s late only 12 % reach gold. Nothing of it has been tried in the game.
- **Shooting ranges: standing in the same place every round (not in the app yet).** Over several rounds the character creeps forward. Leonida compares fixed landmarks with a start picture, turns and steps back, looks again, and refuses to start when it does not fit. Tried with drawn walls; in real pictures it only works with a start picture from the same visit.
- **Shooting ranges: Leonida sees the real targets and reads the score (not in the app yet).** The reader until now had been made for a guessed target and found none in 1,941 real pictures. The new one knows the aliens and the red spots of the hunting range from drawings of its own, in light, shadow and slow motion. Points, multiplier, clock and bullets are read from the display. Zombies, cowboys and the others are still missing.
- **Shooting ranges: where the points go, measured in real rounds** ([docs/shooting-range.md](docs/shooting-range.md)). More than half are lost with targets that are not shot at all, a quarter with body hits left out, the rest with misses nobody noticed. The same page ranks why the code so far would fail in the game and says how others aim with late pictures. One rule was wrong and is corrected: a miss takes one step of the multiplier away, not all of it. `python range_losses.py` makes such a table from the diary of a round.
- **Saving understands the real menu, and tells "(75%)" from "(76%)"** (GTA VI). Compared with pictures from a PS5: the percent in brackets was not looked at, so another save with the same name could have been taken for yours. It never came to that, because Leonida also refused the game's real question ("... overwritten with your new save"). Now every digit counts, the question and its YES and NO are understood, the game's own autosave is never chosen, and when a digit is not clear, nothing is saved. Refuelling waits up to 9 seconds for the sign to begin.
- **README and pictures match the app again**: the tabs, the list of goals, what works without AI. The pictures show the real window with a drawn road; none shows the game any more.
- **A quicker start.** The library of the AI provider is loaded after the window is there, and only with a key: before, every start waited for it. Reading distances on the map takes a quarter of the time. The tests can share the processors (`pytest -n auto`).
- **The whole app by keyboard and with a screen reader.** Tab reaches every control and never gets stuck, and you can see where it is. Every control has a name. In the minimap calibration the arrows move a cross and Space presses, so the box can be drawn without a mouse. Small text and the edges of check boxes and fields have more contrast.
- **Repairs for the first start.** The window fits on a laptop whose display is enlarged to 125, 150 or 175 % (before, it needed 1360 rows and Start and Emergency release could lie below the edge). Keeping distance works when the folder or the Windows user name has Greek, Cyrillic or other such letters in it. A capture card that is missing or in use no longer freezes the window; it stays chosen when it is unplugged, and one that is plugged in later appears in the list. A key with a foreign letter or text around it is refused at once.
- **A page about the criminal profile** (GTA VI): the button **Criminal profile** in the Goals tab. Choose the current profile, write how often you would do something, and see what that brings, with a warning before "irredeemable", which cannot be undone. The numbers are unofficial and the page says so. Leonida can also count the game's pop-ups (psycho, violent, hardened, professional); that is off until it has been compared with real pictures. It never commits a crime because of this page.
- **Shooting range: targets are found from noon to night (not in the app yet).** Fixed colour limits work at noon and find nothing at dusk. The new reader looks for the pattern of a target instead, checks each part of it, and calls everything it is not sure about "cannot tell", where Leonida never shoots. Tried only with drawn pictures: how the real targets look has to be compared with pictures from the game first. Compared since: it finds none of the real targets (docs/shooting-range.md).
- **Shooting range: the groups are learned by watching a round once (not in the app yet).** Leonida then waits already aimed where the next target comes up, shoots twice at the body and then at the head, chooses the order by points per second, reloads in the gaps, and pushes the stick further in slow motion. In 200 simulated rounds with misses, late groups and ducking targets it scored 7143 points on average, today's version 2256 aiming at the body and 3507 aiming at the head. It also became more careful: no shot where somebody who must not be hit has just ducked or is about to come up. Nothing of it was tried in the game. That simulated range has turned out to be far too easy, so the number says nothing about the game (docs/shooting-range.md).
- **Driving in the dark, in rain and with a bad stream.** Leonida notices when the road is hard to see (little light, cars that it recognises only now and then, a late or broken stream), then drives more slowly, brakes earlier and remembers people for longer. In 648 simulated drives, 108 in each of six conditions, 1 person was hit instead of 23, and there were 47 other crashes instead of 103; at night a drive takes 54 s instead of 44 s. Only simulated: how badly the real game is recognised in the dark is a guess.
- **Three quick reactions without asking the AI first** (GTA VI). Thrown off the bike: Leonida lets go of gas and steering at once, because on foot they mean something else. Off by default until real pictures have shown that they work: pressing the button beside "GET UP" once (never Square, that is a punch), and at "Wasted" or "Busted" letting go of everything, forgetting the route and waiting for the game, without loading a save. Each has to be seen in at least three pictures over 0.1 s, and then the AI is asked. Tried only with drawn pictures (issue #82).
- **Eight simulated hours of the list of goals, with troubles on purpose** (`tools/long_list.py`): picture gone or black, a menu that opens late, phone calls, a blocked road, police, the controller gone. It found two faults, both repaired: a button press that arrived very late could move the mark just before Cross in the pause menu (Leonida now waits until nothing can still be on its way), and after a stop because of the police, Resume stopped again at once.
- **A morning report for the list of goals**: one page and a small log that say what was done when, what failed and why, what it cost (no AI, so nothing; cabs in the game are added up), and how many repetitions and breaths there were. It is written anew after every goal and opens with **Morning report** in the Goals tab. One picture at the end of each goal, only on this PC, the oldest deleted beyond a size you choose. Leonida does not know when it is near the nudist camp, so every picture whose place it does not know is so coarse that no person can be made out. Medals are not read yet.
- **Goals without AI stop by themselves when something goes wrong** (GTA VI): after an arrest, a death or a wanted star, when the picture or the virtual controller is gone, and when nothing has changed on the screen for two minutes (Goals tab). Leonida lets go of everything, and pauses the game as soon as a live picture shows the minimap; otherwise it presses nothing. It never loads a save. As soon as you press something on your own controller it stops at once, also with the co-pilot off, if that controller is connected to this PC. Tried only in a drawn town.
- **A list of goals that runs by itself, without any AI** (GTA VI): the new tab **Goals**. Put goals like "Go to the nearest gym", "Work out" and "Save my game" one below the other, sort them, repeat the list, and set a time to stop at. The next goal only begins when the picture shows that the one before is done and the game is on the screen as usual. A goal that fails is tried once more, then the list goes on or stops, as you choose. The list and your place in it survive a restart. It takes only goals that need no AI, so it cannot cost AI money. Tried only in a drawn town, not in the game.
- **Repairs after a strict review of everything new together.** Keeping distance no longer lets go of the brake too early when you or the game drove before, waits for a person in a tight turn instead of standing there for ever, and never pushes a person aside after a long wait. Saving notices a second save with the same name also when it is far away in the list, says "saved" only when the list is back, and Square works again right afterwards. A cab is not booked when its price goes up while it is read. Meditating goes on after a short gap in the picture. Refuelling notices a rolling vehicle at night too. Saving a label in the Lab works again.
- **How the criminal profile works, as data (not used by the app yet)**: `assets/gta_vi_criminal_profile.json` lists what moves Jason and Lucia towards psycho or professional, by how many points, and how sure each number is. The numbers are unofficial: they come from a video by TheXclusiveAce (data mining and tests), not from Rockstar.
- **Shooting range, groundwork (not in the app yet)**: a shooter that learns while playing how fast the view turns and how old the picture is, leads walking targets and never fires close to people who must not be hit. Tried only at a pretended range: `python tools/range_sim.py` plays 50 rounds and prints a table.
- **Check my setup**: a new button at the top, and shown once at the very first start. It looks at the controller program and its driver, the Remote Play app, the picture, the minimap, other controllers and the AI, and says in one sentence how to fix what is missing, with a Copy button for commands. It presses nothing, installs nothing and costs nothing. Tested with made-up answers, not yet on a PC with VIIPER and a console.
- **VIIPER is now the standard virtual controller on Windows**: a DualSense for the PlayStation, an Xbox 360 one for PC games. ViGEmBus was archived in 2023, so it is now an older option at the end of the list. It keeps working, and a controller you chose before stays chosen. Linux still uses uinput.
- **VIIPER controllers on Linux**: checked on real Linux kernels (Ubuntu 24.04 and 26.04): every button, stick and trigger of the DualSense, DualShock 4 and Xbox 360 arrives, and Leonida feels the vibration. The README has the setup steps. If VIIPER cannot plug a controller in, Leonida now names the Linux command that fixes it instead of the Windows one. uinput stays the default. Not tried yet with chiaki-ng and a PlayStation.
- **Simple goals without any AI** (GTA VI): "Go to my marker", "Work out" and "Scan this place" run by fixed rules, without a key and without costs. "no AI needed" appears beside such a goal. When something is unclear or takes too long, Leonida stops, lets go of everything and says why. Not tried in the game yet.
- **Go to a place without any AI** (GTA VI): "Go to the nearest gym", "gas station" or "food place", or "Go to Muscle Sands" and other places by name. Leonida opens the map, goes through its Index, reads how far each place is, sets the destination and goes there. It only finds places that your character has discovered. Built from public pictures and guides, not tried in the game yet.
- **Leonida brakes for people in turns too**, and no longer forgets somebody who is crossing because a car drives between them. In a turn it goes slowly past people near its way. In 108 simulated drives it hit 9 people before and none now. The cab without AI no longer gives up when some pictures of the phone are bad, or when the cab stops right beside the camera. Leonida also lets go of the brake once it stands, so it no longer rolls backwards behind a parked car. Not tried in the game yet.
- **Meditate without any AI** (GTA VI): stand at a meditation spot and write "Meditate". Leonida breathes with L2 and R2 as the rings show it, holds the two dots with the sticks, and stops when it is over. Tried only with drawn pictures so far.
- **Save the game without any AI** (GTA VI): "Save my game", and **Save after arriving** in the Controls tab. Leonida overwrites only the save whose name you wrote there, and only when the game's own question names it. Square, which deletes saves, is blocked meanwhile. Tried only with drawn menus so far.
- **Refuel without any AI** (GTA VI): "Refuel" beside a pump, or "Go to the nearest gas station and refuel". Leonida holds R2 only while the game asks for it, checks the fuel ring and tries once more when the game ended it early. Tried only with a pretended pump so far.
- **Take a cab without any AI** (GTA VI): "Take a cab to my marker" or "to the nearest gym". It reads the price first and books only up to **Most a cab may cost** (Controls tab, $50 at first); when the price cannot be read, it books none. "Go to my marker" and "Go to the nearest ..." take a cab by themselves only when you tick **Take a cab when it is too far to walk**. It books on the phone with RydeMe, walks to the cab, gets in and waits until it is there. The fare is paid with the game's money; nothing else is bought. If it is not clear which car is the cab, Leonida stops. Built from public pictures and guides, not tried in the game yet.
- **The destination is also found when it has an icon of its own** (GTA VI, goals without AI, on foot): the game then draws a ring round that icon instead of the usual pin.
- **WAiNK scans: Leonida feels its way closer** (GTA VI). Near a place you have not scanned yet, the game makes the controller vibrate about every 4 seconds, stronger the closer you are and the better you look towards it. If a scan finds nothing, Leonida now stands still, listens on all four sides, walks towards the strongest and scans again. It also does so when vehicles near by took the scan. Bumps, footsteps and passing trains are left out. It needs a VIIPER controller, and vibration switched on in the Remote Play app (in Asobi it was off). Tried on a PS5: from about 30 m, facing the wrong way, it walked right up to a monument in 56 seconds and then scanned it. The AI in the app has not used it yet.
- **GTA VI: the character really runs.** Leonida tapped the cross button, which only makes the character jump. It now clicks the left stick once for a steady run, and twice for full speed when the police are after you, because full speed uses up stamina.
- **How quick Leonida reacts is measured.** The Action tile shows how long a picture takes to become a controller command, and the session's log file says it every 10 seconds, with the time from a picture of the road to the brake. `python tools/bench_reflex.py` measures your computer in about 40 seconds. What the console and the stream add before the picture reaches your PC is not in these numbers.
- **Steering no longer depends on how many pictures come per second.** Smoothing, the check whether the minimap and compass are hidden, following a target on foot and the police check counted pictures; they now count time. At 24 pictures/s nothing changes, at 60 the car would have steered more nervously and given up on targets sooner.
- **Leonida reacts to every new picture at once** instead of looking 24 times a second, and takes up to 60 pictures/s from the window instead of 30. **React to** in the Controls tab lowers that limit on a slow PC. On Linux (X11) nothing tells of a new picture, so it still looks 24 times a second.
- **A test plan for the real game** ([docs/game-test-plan.md](docs/game-test-plan.md)): 13 steps of about 5 minutes for everything new that was only simulated so far. The first seven need no AI.
- **Less load on the processor.** The picture recognition used every core of the PC, mostly for waiting. It now uses four at most and is quicker for it.
- **Leonida brakes sooner for cars and people.** It looks at the road about 20 times a second while driving instead of 8, and uses each answer the moment it is there. In a simulation it brakes 0.1 s sooner, for a car that cuts in and when the car in front brakes hard. Something the recognition sees only for a moment no longer counts.
- **Leonida steers and brakes for where the car will be**, because the picture is always a little late (Capture tab, "Picture is": 100 ms for Remote Play, 0 for a game on this PC, where it is off). In a simulation with 50 to 150 ms delay it stays 5 to 28 % closer to the route in bends and corners.
- **Less work per picture.** Reading the minimap with a route on it takes less than half the time, with the same results. The compass is read every second picture while the minimap shows the route. The window shows 15 pictures a second, and none while it is minimised.
- **A driving simulator** for developers (`python tools/sim/drive.py`): Leonida's own steering and braking drive a simple car over curves, junctions and roundabouts, with other cars and people, without the game.
- **Leonida lets go of everything when the picture is lost.** A capture card that stops no longer leaves the last picture standing, and is opened again by itself when it is back. A black picture, or one that stands still while driving, releases the controller too, and the log says what is wrong. Tested with made-up pictures and a pretended capture card. The video area is found again when the viewer's window changes its size.
- **Your progress is not lost when its file is damaged.** Until now Leonida started empty and wrote over it. Now it keeps a copy, reads what it can, and says so in the log. The same goes for the Lab's labels. An API key that could not be deleted is reported.
- **Scanning with WAiNK: bushes should no longer end the search** (simulated only). When something shakes the controller all the time, Leonida goes a few steps on and listens again. When it gives up it says why.
- **Leonida brakes for people who step off the kerb.** It used to brake only once they were in its way. Now it follows people beside the road and brakes when their way will cross its own. In sharp bends it still brakes later. Tried in a simulation only.
- Tools to train a small recognition model of our own for button prompts, phone, hearts, padlocks, wanted stars and health (`tools/model`): drawn practice pictures, a window to mark your own recordings, training and a check. The app does not use a model from it yet.
- **GTA VI: Jason and Lucia as a couple.** Leonida can use the partner menu (send a message, meet up, let the partner drive, split up, change character), and kiss, chat and hold hands. It opens the menu and holds L2 without having seen a sign, but presses a button only when it recognises its sign, above all Square, which would be a punch. The signs are drawn from a description and not yet checked in the game.
- **"Meet up" no longer splits Jason and Lucia up by mistake** (GTA VI). The same button means both, depending on where the partner is. Leonida now reads the words in the partner menu and presses only when the right ones stand beside the right button and are not grey. It puts a weapon away before "Meet up", looks at the menu again afterwards, and holds R1 long enough to change the character. The words come from a PS5; the new reading was tried on drawn menus only.
- **GTA VI: workouts.** Leonida is meant to start the bench press or the kettlebell, lift at the right pace, read "REPS 8/14", stop when it is full and rest when the stamina bar is nearly empty. Buttons and pace were tried by hand; reading the screen was only tried on drawn pictures.
- **Reading the phone's Fitness app** (GTA VI): level, ring, goal and workout window from a tilted phone, without an AI call, and which exercise is due. Tried on drawn pictures only and not switched on yet.
- **Washed-out HDR pictures, ultrawide PC pictures and a minimap that stays north up are read better.** When Leonida cannot tell, it now says "no route" instead of steering by a wrong one, and it no longer brakes because the cinematic camera's black bars look grey. Tried on drawn pictures only.
- **Eight hours without a break**, simulated. Buttons are let go even when the controller's driver fails and comes back, a VIIPER that hangs no longer blocks Stop, and nothing is pressed late after a pause or a lost picture. After failed AI calls Leonida asks less and less often. Log files have a size limit. New: **Spend at most** (AI tab, 10 per run) pauses Leonida when the AI has cost that much; 0 = no limit.
- **A strict second look at all of the above** found and fixed these, each with a test, none tried in the game yet:
  - Buttons: an AI answer is no longer pressed while the picture is black or frozen, or when it is from before a pause. The rest of an autodrive sequence is no longer pressed after the AI decided something else. A Square prompt in a frozen picture is pressed for half a second at most, not 15. `talk` presses its button only when L2 has been held for a second. Fighting ends when the police come. A wheelie, a scan, a workout or a partner action ends after 1 second without a new picture. **F12 now also ends "Test sequence"**; before, the rest of it was still pressed.
  - Driving: with "Picture is" above 0, Leonida could steer the wrong way when the camera looked more than 90° away from the route. It no longer brakes for people who stand at the outer kerb of a bend. An impossible box from the recognition no longer switches keeping distance off.
  - Settings: **Spend at most**, **Picture is** and **Keep distance** now count at once, also after Resume. "Picture is" is remembered for each platform. **React to** now also works for screen copies on Linux. Leonida says when it does not know a model's price, because then it cannot stop at your limit. AI answers that were cut off are counted.
  - A capture card comes back also when opening it fails once. The video area is right after the window was resized quickly. Signs are found on ultrawide pictures. Goals named in Cyrillic, Japanese and other scripts can be finished. A progress file that cannot be read for a moment is not overwritten, and a damaged memory file no longer stops the start.
  - Other games get shorter AI instructions, without GTA VI's partner and gym actions. Partner and gym actions are refused in a dry run.
- For developers: `app.py` and `agent.py` are split into eight files each. Nothing in the window or in how Leonida plays has changed.

## 0.7.0-beta.1 - 2026-12-27 (test build)

A test build: only offered to people who tick **Include test builds (pre-releases)** in About.

- **GTA VI: the AI knows how to get around without trouble.** It checks that the nearest vehicle is its own before getting in, gets back on the bike after a fall, and can call a RydeMe cab from the phone to the location set on the map (tried on a PS5: the AI booked the cab, found it, got in, waited and got out at the destination by itself, with 31 AI calls for $0.25). Destinations go on a road, not on grass or water.
- **GTA VI: the AI knows its way around the house.** Eating from the fridge (one thing, because overeating makes the character gain weight), sleeping until morning on the character's own side of the bed, getting dressed again, gym exercises, and calling a car from the Sky Garage panel, which puts you straight in the driver's seat. Tried by hand on a PS5; not yet tried by the AI.
- **The AI can talk to people and order food** (new `talk` action: holds L2, then presses the button). GTA VI: it knows how to buy a meal at a restaurant. The steps were tried by hand on a PS5, the new action not yet.
- **A cab ride needs fewer AI calls**: when the AI decides to wait 10 seconds, it is asked again after 10 seconds, not after 6. Anything that happens still ends the wait at once.
- **The AI can hold a button** where the game asks for it (leaving the wardrobe, calling your car), and lift weights with L2 + R2 (new `reps` action).
- **The AI looks after its action has reached the screen.** It took the next picture too early, while the stream still showed the old screen, so it pushed the map cursor too far and pressed buttons twice.
- The AI can walk in any direction on foot (to a cab or a door), not only towards the map pin, and turns the camera faster. Slow steps and small camera turns are now strong enough for the game to react.
- PlayStation controllers: the AI is told that the cross symbol is button A, not button X.
- New: [a list of every GTA VI setting](docs/gta-vi-settings.md) on the PS5, what each one does, and which ones matter for Leonida.
- **WAiNK scans** (GTA VI). Leonida can scan landmarks, curiosities and sculptures with the phone by itself, without AI calls: it opens the scan camera, looks round for the small white marker, brings it into the frame, holds R1 and checks that the game shows the place's name. It also finds the marker when it lies half on something bright, half on something dark, and stops after one look round when nothing near enough can be scanned. Tried on a PS5 in two saves: 14 scans, 7 to 26 seconds each. Some needed a second try from closer or from another side, because the game only shows the marker with a clear view of it. The AI in the app has not started a scan yet.
- **Faster autodrive** (GTA VI). Once the game drives, Leonida presses R2 once for its highest speed (3 of 3).

## 0.6.2-beta.9 - 2026-12-27 (test build)

A test build: only offered to people who tick **Include test builds (pre-releases)** in About.

- **Wheelies** (GTA VI). Leonida can ride a motorbike on its back wheel by itself, without AI calls: it watches the number plate to see how high the front wheel is and corrects the gas many times a second. On a PS5 it completed the game's WHEELIE challenge (0.4 km) on an SFB 1000, started from a test script; the AI in the app has not started one yet. New action `wheelie`, used only when your objective asks for it.
- **Long trips with the game's own autodrive** (GTA VI). Leonida hands a long route to the game, which stops at junctions and keeps its lane, and takes over again on arrival, without AI calls on the way. Switch it off with **Let the game drive long trips** in the Controls tab. Driven on a PS5: 1.4 km through town traffic, from the first metre to the arrival. When the cinematic camera ends on the way, the game lets go of the rolling vehicle; Leonida then brakes and looks what happened.
- Fixed: **autodrive never started** in GTA VI. The vehicle has to be moving, and Options is pressed while D-pad down is held. Button sequences can now say that with a `+`: `DPAD_DOWN:0.7+START, B:1.5`. The old default is replaced in your settings; a sequence you changed yourself stays.
- **Keeps its distance**. While Leonida steers a vehicle, a small recognition model on your PC (YOLOX-Nano, 4 MB, included) looks for cars, bikes and people in the way, without AI calls: gas off, brake, wait behind them, and ask the AI when it lasts. Switch it off with **Keep distance to cars and people in front** in the Controls tab. Driven on a PS5 through town traffic: it brakes, follows and queues at red lights, but still bumps into something now and then. For things the model does not know, such as trucks with an odd load or walls, it also brakes when something straight ahead grows quickly in the picture (tried on a PS5: it braked for a truck and for trees beside the road that the pickup was heading for). When it waits behind something that only reaches into the way from one side, such as a motorhome at the kerb, it steers round it (tested without the game only).
- **Leonida defends itself** (GTA VI). When somebody pulls the character out of the vehicle or holds them down, it presses Square quickly at once, without an AI call: in the game that shook off a police officer. It notices a wanted level and tells the AI to get out of sight. New action `fight` and option **Fight back when attacked** (Behaviour tab): bare hands, only while a person attacks, never against the police.
- **First start**: the objective is empty instead of a guide item you did not choose, labels and hints are no longer cut off, and the README has a short list of first steps.
- VIIPER 0.10.3 also checked on a PS5 (DualSense).

## 0.6.2-beta.8 - 2026-12-25 (test build)

A test build: only offered to people who tick **Include test builds (pre-releases)** in About.

- **Fewer AI calls.**
  - While the route is followed without trouble, Leonida drives on by itself and shows the AI a picture every 30 s instead of every 6 s. It still asks at once when the route ends or it is stuck again after reversing.
  - When the AI said to wait and the screen does not change, it is asked again after 6, 12, 24, then 30 s.
  - **Repeat what worked**: menu and map steps that led to a finished objective are kept on your PC and repeated without the AI when the same screen comes back for the same objective. A step that has no effect, or that was part of a failed attempt, loses its credit. The AI still decides when an objective is finished.
  - The AI's answers are asked to be shorter. The AI tile and the reports show how many calls were saved. Both options are in the AI tab.
- **Slower into sharp turns.** Leonida sees the next sharp turn on the minimap's route line, eases off the gas before it and brakes for half a second when it comes closer quickly. Driven in GTA VI on one short route at night, with two left turns.
- Fixed: **a parked car did not start with gentle gas**, for example with a turn right ahead. In GTA VI its engine is off and starts only with a firm press, so Leonida now gives one for half a second when the vehicle stands.
- Fixed: **Leonida headed for the player's own home or car instead of the destination** in GTA VI, because it took the biggest teal icon on the compass bar. It now looks for the destination's own shape. Close to the destination the game takes the marker off the bar and shows it in the picture with the distance; Leonida reads it there too.
- **Keeps to the road in bends**: Leonida aims only as far ahead as the straight way there stays on the route, and its small corrections now reach the car in GTA VI.
- Fixed: **the route was lost on pale streets** in GTA VI. On light sand or concrete Leonida took the minimap for hidden although it was on screen, and then steered straight at the destination, through gardens and fences.
- Fixed: **Leonida did not notice that it was stuck** when a motorbike kept rocking against a fence or a garage door in GTA VI. It now measures on the minimap whether the vehicle gets anywhere, and reverses about 2 seconds after it stopped.
- **Turns round when the route starts behind the vehicle** (GTA VI). The minimap then shows no route line, so Leonida stopped or drove on straight ahead. It now turns towards the side where the destination's marker is until the line is back, reversing when a kerb or fence is in the way. If the destination is right beside the vehicle, or turning takes more than 25 seconds, the AI is asked.
- **Wrong or missing guide.** Before the first AI call, Leonida checks that something says where a numbered item (`Letter Scrap #12`) is, and asks before it starts without. A guide page that never mentions the item is no longer sent to the AI with every call.
- **No endless map searches.** After 6 map moves in a row without a destination the AI is told to settle for a known place. After 12 (24 when it is known where the target is) Leonida gives up on the target and goes on with the next one; a dry run pauses. One earlier run scanned the map 26 times for an item that its guide did not list.
- **Notes**: write your own tips for the AI (AI tab, **Notes…**). Leonida also notes how it finished a goal, or that it did not find something there, and reads that the next time.
- Fixed: after an autodrive of more than 6 seconds, the AI was not told that the minimap was back, so Leonida could stand still at the destination.
- **PC games: the right window, the whole picture, and no blind driving.**
  - The game is told apart from browser tabs, chats and folders with its name in the title. Before, a "GTA VI" video could be captured instead of the game.
  - The whole game picture is used at any shape. Before, a 16:10 game lost 5% at the top and bottom, and a window's title bar could stay in the picture.
  - While the game is not in front, the controls are released and the AI is not called.
- **GTA VI places without a guide.** Leonida now has a built-in list of about 3,300 places (shops, services, buildings and areas). "Go to the nearest gym" or a place's name works in **Plan it** without a guide search or an AI call, and the AI gets the matching places with every objective that mentions one. Data: gtadb.org and contributors, CC BY 4.0. Collectibles and missions still come from guides. A weekly GitHub job looks for newer place data and opens a pull request when there is some.
- **Leonida guides from E-Arena.** [E-Arena](https://e-arena.eu/leonida) publishes ordered target lists written for this app. They fill the queue directly, with locations, completion signals and characters, and without an AI call.
  - **Fetch** takes the guide's page address or its `/leonida.json` address, on any site that serves the format.
  - **Find guides** and **Plan it** check E-Arena for the selected game first, for free, and only then search the web. "GTA VI", "GTA 6" and "Grand Theft Auto VI" count as the same game.
  - **Plan it** can take part of a guide: `Letter Scrap #12`, `Letter Scraps 5-12`, `first 10 Letter Scraps`, `all missions`.
  - Progress is stored by guide address and target id, so it survives renamed or reordered targets.
- The AI is now told to treat guide text as reference data and to ignore instructions in it. Leonida guides are also checked and size-limited before use.
- After a restart, a guide shared by several queued targets is loaded once instead of once per target.
- Fixed: items with Greek names were recorded by their number only, so different items could count as the same one.
- **VIIPER 0.10.1 checked** on Windows (DualSense, DualShock 4, Xbox 360) and on a PS5 (DualSense); VIIPER 0.10.3 on Windows (DualSense, DualShock 4).
- Newer minimum versions for the AI packages: anthropic 2.25.0, openai 3.76.1, google-genai 3.12.0.
- **Newer AI models**: Claude Sonnet 5.6 (the new default) and Opus 5.6, GPT-6.3 Astra, and Gemini Helium. The Claude models cost the same as before. The previous ones stay in the list, and a model you already chose is kept.
- Fixed: the cost of a Claude answer that was cut off or did not fit the expected format was missing from the Spend estimate.
- For contributors: a contributing guide, issue forms, and a weekly check on GitHub with the newest version of every package.
- **VIIPER 0.10 support confirmed.** Its controller input format is unchanged, so Leonida's DualSense, DualShock 4 and Xbox 360 controllers work as before. 0.10's breaking changes only affect the DualSense feedback (rumble, lights, adaptive triggers), which Leonida does not use.
- **README screenshots now show real footage**: GTA VI on a PS5, captured from the Asobi window while Leonida's own steering rode the bike with a virtual DualSense (VIIPER 0.10). `docs/make_screenshots.py --frames DIR` builds them from your own captures.
- Fixed: the updater could fail on Windows set to a non-English language (for example Greek), because git's output was read with the Windows code page instead of UTF-8.
- **GTA VI: both minimap settings work.** The always-visible minimap and the smaller dynamic one are told apart by the player arrow, with nothing to set. Before, only the larger one was read correctly; with the dynamic one, steering came from the wrong spot.
- **Far fewer imaginary routes.** Map icons, the ring around the destination, grass and leaves no longer count as a route, and nothing is read while the game hides its HUD (dynamic minimap, autodrive, cutscenes). This also stops Leonida from thinking autodrive ended when it had not.
- Steering follows the route line from the player instead of averaging everything visible, which pointed across blocks when the route loops round.
- The compass pin is read from the middle of its ring (it could be up to 12 px off).
- **Driving is steadier (GTA VI).** Leonida reads which way the arrow on the minimap points and steers by the vehicle's own direction. The minimap turns with the camera, which lags behind in turns, so it used to keep steering after the vehicle had already turned, and weaved.
- **It stays in its lane.** Leonida aims at a closer point on the route, so it no longer cuts bends over the pavement; small corrections are strong enough for the game to notice; and it eases off while the vehicle is still turning. Tested with a motorbike on a PS5: 800 m through traffic, with a right turn, without crashing.
- Fixed: on dark roads, Leonida kept thinking it was stuck and reversed while it was driving normally. It now compares the picture over a full second and also checks whether the minimap moves, which finds a vehicle spinning its wheels against a wall too.
- Fixed: a parked vehicle with the route behind it never set off, because Leonida held the brake for as long as the turn was sharp.
- Fixed: in dark scenes, Leonida could mistake the night for a black border when it started watching a full-screen window, and cut the minimap out of the picture.
- VIIPER now has a winget package: install or update it with `winget install Alia5.VIIPER`. The app's hint and the README say so; VIIPER's own installer still works.

## 0.6.2-beta.7 - 2026-12-11 (test build)

A test build: only offered to people who tick **Include test builds (pre-releases)** in About.

- **Crash and freeze log** (`crash.log` in the log folder): records native crashes, uncaught errors on any thread, and — if the window stops responding for 10 s — what every thread was doing at that moment. Added after a beta.6 report of the About button not responding and then a crash to desktop.
- The VIIPER connection can no longer hang the app: sending to the virtual pad times out after 2 s and reports the connection as lost, instead of waiting forever while holding the pad's lock.
- Co-pilot only reads controllers: SDL no longer writes lights, player LEDs or rumble mode to PlayStation pads, including Leonida's own virtual DualSense.

## 0.6.2-beta.6 - 2026-12-11 (test build)

A test build: only offered to people who tick **Include test builds (pre-releases)** in About.

- **Co-pilot** (Controls tab): Leonida reads your own controller and sends it through its virtual pad, so the console sees one controller.
  - Touch your controller to take over; the AI pauses.
  - Control goes back to the AI after an idle time (default 5 s) or when you hold L3+R3, and it looks at the screen again first.
  - With the agent stopped, you can play through it.
  - Needs your controller hidden from the Remote Play app (HidHide) and the new SDL2 dependency (`pysdl2`, `pysdl2-dll`). Leonida's own virtual pad is never read back.
- **The virtual controller stays connected between tests and runs.** Beta.4 unplugged it after every test and run, so Windows played its connect and disconnect sounds and the console saw a "new" controller each time. Now **Controls → Unplug controller** hands control back when you want to play. Tick **Unplug it after every run** for the beta.4 behaviour. Without Co-pilot, keep your own controller off while Leonida drives: a PS5 game only listens to player 1.

## 0.6.2-beta.5 - 2026-12-11 (test build)

A test build: only offered to people who tick **Include test builds (pre-releases)** in About.

- **Paste guide** (Mission tab, next to Fetch), for sites that block scripts and AI fetchers, such as IGN. Open the guide in your own browser, press Ctrl+A then Ctrl+C, then press Paste guide. The browser's headings are kept, so the right entry ("#12") is picked later.
- **Find guides** works when your Anthropic organization limits web-search domains. It used to fail with "`allowed_domains` contains domains that are not allowed by the organization's policy". Now it retries without the site list and still keeps only known guide sites.
- The `url_not_allowed` fetch error now suggests Paste guide.

## 0.6.2-beta.4 - 2026-12-11 (test build)

A test build: only offered to people who tick **Include test builds (pre-releases)** in About.

- **The virtual controller is unplugged when the agent stops and after Test input**, so your own controller is the only one again. Before, it stayed plugged in until Leonida closed: the console saw two controllers ("Add player", "Press L1+R1 to join in") and yours could not open the map.
- **Clear log** button under the log: empties the on-screen log for a fresh retry or a clean screenshot. The log file keeps everything.
- A warning at Start when the objective mentions a guide but none is loaded (the AI can then only search the map blindly).
- Clearer guide-fetch errors: the page address and what the error means. For example, IGN does not let AI fetchers read its pages (`url_not_allowed`).
- Corrected the VIIPER install instructions (in the app and the README): VIIPER has no winget package yet. Use its official installer, `irm https://alia5.github.io/VIIPER/stable/install.ps1 | iex` in PowerShell, then restart Windows to finish the USBIP driver. Or run the release's `viiper-windows-amd64.exe install`.
- VIIPER: the device stream now ends cleanly, so the last packet is never dropped (fixes a flaky test on Windows).

## 0.6.2-beta.3 - 2026-12-11 (test build)

A test build: only offered to people who tick **Include test builds (pre-releases)** in About.

- **VIIPER controllers, including a DualSense** (Controls → Controller): DualSense, DualShock 4 or Xbox 360 through [VIIPER](https://github.com/Alia5/VIIPER), a separate free program (install it with its official installer; see the README). It emulates a real USB controller, so Remote Play apps should see it like real hardware. ViGEmBus stays available. If VIIPER is not running, Start and Test input say how to install and start it.
- **Test input and Start bring the input window to the front** (Asobi, PS Remote Play, chiaki-ng, or the PC game), because many apps ignore a controller while in the background. The log names the window, or says to click it.

## 0.6.2-beta.2 - 2026-12-11 (test build)

A test build: only offered to people who tick **Include test builds (pre-releases)** in About.

- **Missing controller driver is no longer silent.** With Dry run unticked and no ViGEmBus driver (Windows) or uinput access (Linux), **Start** now explains what is missing and how to install it, and asks whether to start as a dry run or cancel. Before, it quietly ran a dry run while the AI kept pressing buttons that never arrived. The log and **Test input** show the same fix.
- In a dry run, the AI is told that its presses are not sent. It no longer concludes the game is ignoring input and retries the map button over and over.
- No "stuck" detection or automatic reverse in a dry run, where the character cannot move anyway.

## 0.6.2-beta.1 - 2026-12-11 (test build)

A test build: only offered to people who tick **Include test builds (pre-releases)** in About.

- **Test builds (beta update channel)**: tick **Include test builds (pre-releases)** in About to be offered GitHub pre-releases such as `0.6.2-beta.1` as well as normal releases. Everyone else stays on normal releases. Versions now order test builds correctly (alpha < beta < rc < final), so a tester moves on to the final release when it is out. The update box marks test builds. `updater.py --beta` checks from the command line.
- **On-foot precision** for the last metres to a collectible:
  - New **walk** action: no sprint button, gentler stick and camera, for the final 20-30 metres.
  - New **approach** action: the AI points at the item in the frame (`target_x`, `target_y`). A local template tracker follows it every frame, turns the camera to keep it centred, walks up while easing off, and stops at the character's feet. Reaching it or losing it asks the AI right away, with the reason in the telemetry. The video marks the tracked spot.
  - New **look** action: turns the camera in place to search the guide's spot before reporting not_here.
  - The AI's rules cover the last metres: sprint far, walk near, approach what you can see, look around before giving up.
  - On foot, "stuck" re-plans instead of using the vehicle's automatic reverse. Stuck detection also covers walking.

## 0.6.1 - 2026-12-11

- **Your own games**, with no code change (Capture tab, next to Game):
  - **Add…** a game: name, window title, PC and/or PlayStation, map button, autodrive and compass, and notes for the AI. Then calibrate its minimap with **Calibrate…**.
  - **Edit…** and **Delete** games you added or imported. They are saved as files in Leonida's data folder (`games/`).
  - **Export…** any game, built-in or yours, with your calibration baked in (minimap box, player arrow, route colours, including sampled ones) as a `.leonida-game.json` file to share.
  - **Import…** someone else's file. Every field is checked and capped, unknown fields are dropped, and an import never replaces a built-in game. You see the game's notes for the AI before importing, because they become part of the AI's instructions.
- Calibration can switch a game's own sampled colours on and off like the built-in ones.

## 0.6.0 - 2026-12-10

- **Local PC games**:
  - New game profiles for **GTA V (Enhanced / Legacy)** and **Cyberpunk 2077**, played in their own window with a virtual Xbox pad. Picking a PC-only game switches the platform for you.
  - Each game has its own HUD settings: minimap box, player-arrow position, route colours, and whether it has a compass bar or autodrive.
  - The minimap box is remembered per game. The preview and the Lab draw the selected game's overlay.
  - The new profiles start uncalibrated; the Capture tab says so.
- Route colours are named presets (teal, purple, yellow) in `vision_gps.ROUTE_COLORS`.
- **HUD calibration assistant** (Capture tab -> **Calibrate…**):
  - Drag the minimap box on the live picture or on a Lab frame, click the player arrow, and click the route line to sample its colour.
  - The route tracker runs on every change, with a "Route found" / "No route" status and an enlarged view of the minimap.
  - Sampled colours handle hues that wrap around red and white/grey routes. Built-in colours can be switched off, and the look-ahead radius is adjustable.
  - Saved per game as overrides on top of the built-in profile, used by the preview, the Lab and the agent; recordings store them with the footage.

## 0.5.0 - 2026-12-10

- **Linux support**:
  - Window capture through X11, which also works for XWayland windows; capture cards through V4L2 (MJPG at 1080p60).
  - A virtual Xbox or DualShock 4 pad through uinput, the global F12 through pynput, and API keys in the Secret Service keyring.
  - Data is kept in `~/.local/share/Leonida`, and the PlayStation profile defaults to chiaki-ng with an Xbox pad.
- **Linux package** `Leonida-<version>-linux-x64.tar.gz`, built on Ubuntu 22.04 for wide compatibility; the updater updates it too.
- **CI**: GitHub Actions builds and self-tests the Windows and Linux packages and attaches them to each release.
- **Platform and game are separate settings** (design from PR #4): Platform picks how video and input travel, and Game picks the window, map/autodrive controls, HUD notes for the AI and the guide-search name. GTA VI is the built-in game.
- **Local AI models** (design from PR #7): **Ollama** (native API with structured outputs) and **LM Studio** as providers. They need no key, cost nothing and accept loopback addresses only. **Vision check** sends a random test image and passes a model only if it reads it correctly and answers in valid JSON. Local models also work for achievement planning and in the footage lab.
- **Behaviour tab** (all optional and configurable):
  - Greet NPCs politely, and de-escalate conflicts (never fight; leave trouble).
  - Care detours (sleep when tired, eat when hungry, gym) that trigger when the game shows the need or on a timer, then resume the paused guide step.
  - Playable characters with switch sequences, and auto-switching when a planned step needs a specific character.
- **Collision awareness** (PR #8): the AI watches for traffic, pedestrians, animals and hostile NPCs. It waits briefly and slows down in busy areas rather than stopping.
- **Hazard evaluation in the footage lab** (PR #10): label the hazards on the path (vehicle, pedestrian, animal, hostile NPC, other) and compare models on hazard precision and recall. The AI now reports what it sees in `hazards_seen`.
- **README screenshots**, generated from the app with a demo frame (`docs/make_screenshots.py`).
- The log names the AI that answered (`[OpenAI]`, `[Ollama]`, …) instead of always `[Claude]` (PR #11).
- F12 also works inside Leonida when the global hotkey is unavailable.
- The self-test checks that the gamepad library is bundled and reports whether the ViGEmBus driver is installed, instead of requiring it.
- Fix: the Windows updater now copies every file, even when robocopy considers it unchanged (same size and time).

## 0.4.1 - 2026-12-10

- **Packaged Windows app**: `Leonida-<version>-windows-x64.zip` on each release. Unzip it and run `Leonida.exe`; no Python install is needed. Built with `build.py` (PyInstaller), which self-tests the build before packaging.
- **The updater updates the packaged app**: it downloads the matching build and backs up the current folder. A console window then swaps the files and restarts Leonida, restoring the backup if anything fails.
- `Leonida.exe --self-test` checks that every bundled part loads (AI SDKs, OpenCV, gamepad driver library, capture, key vault, parser) and writes a report to `%LOCALAPPDATA%\Leonida\logs\self-test.json`.

## 0.4.0 - 2026-12-10

- **About box** (header → About): version, author ([comfuzio](https://comfuzio.eu), [github.com/comfuzio](https://github.com/comfuzio)), license and source link.
- **Updater**: checks GitHub Releases at start-up (once a day, can be turned off) or on demand. It offers to update and does so only after you confirm: it closes Leonida, updates it in a console window and starts it again. Git clones fast-forward to the release tag (refused with local changes or another branch). Downloaded copies get the release files, with every replaced file backed up to `%LOCALAPPDATA%\Leonida\update-backup\`. Requirements are installed automatically. "Skip this version" is available.

## 0.3.0 - 2026-12-10

- **Footage lab**: record what the AI saw and answered, label frames, replay recordings against any provider/model, and compare accuracy and cost in an HTML report. Also a `lab.py` command-line tool.

## 0.2.0 - 2026-12-10

- **Guides**: 17 guide sites, guide search, and fetching sites that block scripts through Claude's web_fetch.
- **Achievements**: "Get me this achievement" plans a queue of steps from guides.
- **Progress**: skips items you already have, records chance pickups and trophies, and writes session and all-time reports.
- **AI providers**: Claude (default), OpenAI, Google Gemini, Hetzner Inference and any OpenAI-compatible server, with priced model lists.
- All dependencies on their latest versions; tests added.

## 0.1.0

- Initial release: vision-guided controller agent with the GPS reflex loop, Claude planner, capture-card and window capture, DualShock 4 / Xbox 360 virtual pad, autodrive and dry run.
