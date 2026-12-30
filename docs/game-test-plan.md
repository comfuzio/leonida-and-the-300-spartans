# Test plan for the gaming PC

[Back to the README](../README.md)

What pull requests 76 to 94 changed has only been tried in simulations and on drawn pictures. This plan tries it in the real game, on a PS5 with Remote Play. Every step takes about 5 minutes. The order goes from safe to risky: first Leonida only watches, then it presses single buttons, and driving comes last.

You don't have to do everything in one evening. **If you only have 20 minutes, do steps 1 to 4.** They cost nothing, press nothing, and help the most.

| Step | What | Uses the AI | Presses buttons |
|---|---|---|---|
| 1 | Picture and delay | no | no |
| 2 | Reading the route | no | no |
| 3 | The picture goes away | no | no |
| 4 | Photos of the game's signs | no | no |
| 5 | One button, and how late it is | no | one |
| 6 | The controller goes away | no | one |
| 7 | The game's autodrive | no | yes |
| 8 | Stop and F12 | yes | yes |
| 9 | Workout | yes | yes |
| 10 | Jason and Lucia | yes | yes |
| 11 | WAiNK scan | yes | yes |
| 12 | Following a route | yes | yes |
| 13 | Braking for cars and people | yes | yes |
| 14 | Goals without the AI | no | yes |
| 15 | A short list of goals | no | yes |
| 16 | Quick reactions | yes | yes |
| 17 | Driving in the dark and in rain | yes | yes |

## Stop at once when

- a button seems to stay pressed, or the character hits somebody
- the police are after you
- Leonida does something in a menu that you don't understand

**How to stop:** press **F12** on the PC, also when another window is in front. It lets go of everything. If that does not help, close the Remote Play app: nothing reaches the PS5 then.

**After an F12, press Stop** before you go on with the next step.

## Before you start (once, 10 minutes)

1. **Save the game** in the story mode, and make a second save. Never use this online.
2. **Get the test build.** These changes are not in a release yet. Open the [builds](https://github.com/comfuzio/leonida-and-the-300-spartans/actions/workflows/build.yml), sign in to GitHub, click the newest green line for `main` (before the merge: `feat/all-together`), and download **leonida-Windows** at the bottom. Unzip it into a new folder. If the changes have been released since, take the newest release instead.
3. **Start VIIPER** from the Start menu, then the Remote Play app with the game.
4. **Open Leonida.** In the **Capture** tab, **Platform** must be *PlayStation* and **Game** *GTA VI*. You should see the game's picture.
5. **Write down:** the Remote Play app, its resolution and pictures per second, whether HDR is on, and what you use as controller.

### The free setting (for steps 1 to 3)

Leonida can only start with an AI chosen. This setting points it at an address where nothing answers. So it costs nothing, even when your key is saved:

1. **AI** tab: write down which provider and model you use now.
2. **AI provider**: choose *Other OpenAI-compatible API*.
3. **Server URL**: `http://localhost:1/v1`
4. **Model**: `none`

The log will say "no decision - Connection error" again and again. That is right. Your saved key stays saved.

### The setting with the AI (from step 8)

1. **AI** tab: choose your own provider and model again.
2. **Spend at most**: set it to **1**. Leonida pauses when a run has cost about that much.
3. Tick **Record footage for the Lab** below the tabs.

### Whose controller?

A PS5 game listens to one player. **Steps 1 to 4:** use your own controller, Leonida's is not plugged in. **From step 5:** get into position with your own controller, then turn it off (hold the PS button for about 10 seconds). To take over again, press **Controls → Unplug controller** and turn yours on. With the **Co-pilot** set up, you don't have to switch.

### What to send after each step

- the log: **Open log folder** below the log, the newest file
- what you saw, in one sentence: worked, worked partly, or did not work
- for steps with a video: the PS5's own clip (Create button), or a phone video

**Look through pictures and videos for private things first**, such as your PSN name or messages. Send them to the project's owner directly, not into a public issue.

---

## Part 1: Leonida only watches

Leave **Dry run** ticked for the whole part.

### 1. Picture and delay

- **Where:** on foot, in a quiet place. Do not move.
- **In Leonida:** the free setting. **Mission** tab, Objective: `Wait here`. Press **Start**, wait one minute, then **Stop**.
- **Should happen:** the picture is smooth. The red corners sit exactly around the minimap. The **Action** tile shows *pad after … ms*.
- **Then:** once more with **Controls → React to** at 24, and once with the Leonida window minimised for a minute. Set *React to* back to 60 afterwards.
- **Stop when:** the picture stays black, or the PC becomes slow.
- **Write down:** the number after *pad after* in each of the three runs, and Leonida's processor load in the Windows Task Manager. The log file of the session (not the window) has the exact numbers in the lines that begin with "Reflexes:", once the review fixes are in.

### 2. Reading the route

- **Where:** in a car, parked. Set a destination on the map yourself, at least 1 km away.
- **In Leonida:** the free setting, Objective `Wait here`, **Start**. Now drive there **yourself**, slowly, for three minutes. Take a few bends.
- **Should happen:** the **Navigation** tile says *Route*, and the line drawn on the minimap lies on the game's route.
- **Try also:** with HDR on and off, if you can switch it. With the minimap turning, and fixed to the north if the game has that setting.
- **Stop when:** you have to look at the PC while driving. Park first.
- **Record:** a phone video of the PC screen for one minute.
- **Write down:** when the tile said *Compass* or *No target* although the route was visible, or when the line was drawn in the wrong place.

### 3. The picture goes away

- **Where:** on foot, in a quiet place.
- **In Leonida:** the free setting, Objective `Wait here`, **Start**.
- **Do this:** minimise the Remote Play window for 10 seconds, then open it again. Make its window smaller. Then close the Remote Play app, wait 20 seconds, and connect again.
- **Should happen:** the log says "No frames from …" or "is black", and that the controls are released. When the picture is back, Leonida goes on by itself, and the red corners sit around the minimap again.
- **Stop when:** the picture is not back in Leonida 30 seconds after it is back in the Remote Play app.
- **Write down:** how long it took each time, and whether the corners were right.

### 4. Photos of the game's signs

The most useful step. Leonida knows these signs only from a description, and does not press anything it does not recognise. Leonida is not needed here: take the pictures with the **Create button** of your controller.

- **Settings first:** PS5 → Settings → Captures and Broadcasts → Captures → Screenshot format **PNG**. If HDR is on, take one picture with HDR and one without.
- **Partner:** hold D-pad right for the partner menu: once while the partner is with you on foot, once while they are not, once right after splitting up ("Meet up" is grey then), and once in the car with the partner beside it. Then stand right beside the partner: one picture with the L2 sign, one while you hold L2. **Do not press Square** when the L2 sign is not there: it is a punch.
- **Gym:** the Triangle sign at the bench press and at the kettlebell. The choice of the weight. During the exercise: "REPS x/y" with the stamina bar full, and with it nearly empty.
- **Phone:** the Fitness app, once for each character.
- **Stop when:** you have them, or after 10 minutes.
- **Send:** the original files. Pictures sent through a chat app are often made smaller, and then they don't help.

---

## Part 2: single buttons, still without the AI

Untick **Dry run**. The log will tell which controller is plugged in.

### 5. One button, and how late it is

- **Where:** on foot, in a quiet place. Your own controller is off.
- **In Leonida:** **Controls** tab, Controller *DualSense · VIIPER*. **Test input**: *START*, then **Press once**, and confirm.
- **Should happen:** the pause menu opens. Press it again: it closes.
- **How late:** film the PC screen with your phone in slow motion, with Leonida's log and the game both in the picture. Press once more. Count the time from the log line "pressed START once" until the menu begins to open. Do this three times.
- **Stop when:** nothing happens after two tries. Note which Remote Play app you use, and leave out steps 6 to 13.
- **Write down:** the three times. Leonida assumes 100 ms (**Controls → Picture is**). Yours will be a bit longer than the true delay, because the menu needs a moment to open. Leave the setting as it is.

### 6. The controller goes away

- **Where:** in the pause menu.
- **In Leonida:** press *START* once, as in step 5. Now quit VIIPER (icon near the clock) and press **Press once** again.
- **Should happen:** the log says that the controller cannot be reached and what to do. Leonida does not freeze.
- **Then:** start VIIPER again and press once more. The menu should react. If not, use **Unplug controller** and try again.
- **Stop when:** Leonida does not react for 15 seconds.
- **Write down:** what the log said, and what it took to get the controller back.

### 7. The game's autodrive

- **Where:** in your own car, on a straight, empty road, **outside the city**. Set a destination on the map, 1 km away or more. Nobody in front of the car.
- **In Leonida:** **Controls** tab, **Test input → Run autodrive**, and confirm.
- **Should happen:** the car rolls forward for a few seconds. Then the camera changes, black bars appear, and the game drives by itself.
- **Stop when:** the car heads for something, or the game does not drive after 10 seconds. Press **F12**.
- **Record:** the PS5's clip, or a phone video.
- **Write down:** whether it worked at once, and how fast the car was.

---

## Part 3: with the AI

Use the setting with the AI. **Dry run stays off.** Watch the screen all the time and keep a finger near F12. In every step, first go where it says, then turn your controller off, then press **Start**.

If a step does not begin after two minutes, press **Stop** and write down what the log said. The AI may have chosen something else; that is worth knowing too.

### 8. Stop and F12

- **Where:** on foot, on a wide beach or in an empty car park.
- **In Leonida:** Objective `Walk straight ahead across the open space`. **Start**.
- **Do this:** while the character walks, press **Pause**, then **Resume**. While it walks again, press **F12**. Then **Stop**, **Start** again, and **Stop** while it walks.
- **Should happen:** the character stands still at once each time, and does nothing more.
- **Stop when:** it goes on walking for more than a second after F12. Then close the Remote Play app and do **not** do the next steps.
- **Write down:** whether anything was pressed after stopping, such as a jump or a punch.

### 9. Workout

- **Where:** in the gym, right at the kettlebell, with its Triangle sign on the screen. If you can, turn on *Simplified Mini Games* in the game's settings.
- **In Leonida:** Objective `Do the kettlebell exercise in front of you`. **Start**.
- **Should happen:** it starts the exercise, lifts, reads "REPS x/y", and stops when it is full. **Or** the log says that it did not recognise the sign, and nothing is pressed. That is a good result too: step 4 then helps to fix it.
- **Stop when:** it squeezes on although the counter is full, or presses buttons at random.
- **Record:** the PS5's clip of the whole exercise.
- **Then:** the same at the bench press: `Do the bench press in front of you`.

### 10. Jason and Lucia

- **Where:** beside your partner, at home or in a quiet street, no other people near. The L2 sign must be on the screen.
- **In Leonida:** Objective `Give your partner a kiss`. **Start**.
- **Should happen:** L2 is held, and only then Square is pressed. **Or** the log says that the sign was not recognised, and nothing is pressed.
- **Stop when:** the partner is hit. Press **F12** at once. This is the most important thing to report: send the clip and the log.
- **Record:** the PS5's clip.
- **Then:** `Hold hands with your partner and walk a little`.

### 11. WAiNK scan

- **Where:** about 20 m from a place that you have not scanned yet, with bushes near by. Vibration must be on in the Remote Play app, and the controller must be a VIIPER one.
- **In Leonida:** Objective `Scan the WAiNK place near you`. **Start**.
- **Should happen:** it opens the phone's camera. If it finds nothing, it stands still and listens to the vibration, walks closer and tries again. Bushes must not end the search. If it gives up, the log says why.
- **Stop when:** it walks into traffic or water, or after 5 minutes. It cannot walk round walls.
- **Write down:** the distance at the start, the time, and the line "Scan done" or "Scan failed" from the log.

### 12. Following a route

- **Where:** in a normal car, outside the city, by day, little traffic. Set a destination about 1 km away, with some bends.
- **In Leonida:** **Controls** tab: untick **Let the game drive long trips**, so that Leonida steers by itself. Objective `Follow the route on the minimap to the destination`. **Start**.
- **Should happen:** the car stays near the route and does not weave.
- **Then:** the same way again with **Picture is** at 0, and once more at 100. Everything else must be the same.
- **Stop when:** the car goes off the road twice, or the police come.
- **Record:** all drives as PS5 clips.
- **Write down:** for each drive: the setting, how often it left the road or hit something, and which drive looked calmest. **Tick *Let the game drive long trips* again** and set *Picture is* back to 100.

### 13. Braking for cars and people

The riskiest step: somebody can be hurt in the game, and the police may come. Load your second save afterwards.

- **Where:** in a normal car, in a street with some cars and people on the pavement, by day. Not in the busiest street. Destination about 500 m away.
- **In Leonida:** the settings of step 12, **Keep distance to cars and people in front** ticked. Objective as in step 12. **Start**.
- **Should happen:** it follows other cars at a distance, waits behind standing ones, and brakes when somebody steps off the kerb. The log says "Braking: person about … m ahead".
- **Known weak points:** sharp bends, trailers and trucks. In the simulation it still hit people in some drives.
- **Stop when:** somebody is hit, the police come, or the car stands for a minute although the road is free.
- **Record:** all drives as PS5 clips, also the bad ones. Three short drives are better than one long one.
- **Write down:** how often it braked in time, too late, and for nothing.

### 14. Goals without the AI

Added later. These cost nothing, and each is tried by itself. Do **Save** last, and only after making a **second save by hand**.

| Goal | Where | Should happen | Stop when |
|---|---|---|---|
| `Meditate` | at a meditation spot, the prompt `MEDITATE` on the screen | it breathes with L2 and R2, holds the two dots, and is done after about 3.5 minutes | the dots run away, or it goes on when it is over |
| `Refuel` | in your own car, right beside a free pump, the tank not full | Services, Refuel, R2 until the ring above the minimap is full | the car drives off |
| `Take a cab to my marker` | on foot at a road, a marker about 1 km away | the price is in the log before it books, and it is under your limit | it walks into traffic |
| `Save my game` | on foot in a quiet place, the name of the save written under **Save over** in the Controls tab | it reads the list, and overwrites only that save | any other save is marked when the question comes |

**"Not recognised" is a good result too**: then nothing was pressed. Send the log and a 1080p picture of that screen.

### 15. A short list of goals

- **When:** after each goal has worked by itself in step 14. Stay beside it, and no mission running.
- **Do:** **Goals** tab: add `Go to the nearest gym` and `Work out`, one round, and press **Start the list**.
- **Should happen:** it ticks off a goal only when it is really done, then goes on. At the end the log says how it went.
- **Then:** start it again and press any button on your own controller, if it is connected to the PC. Leonida should stop at once and pause the game.
- **Last:** press **Morning report** and look whether it tells what really happened, and whether anybody can be recognised in the pictures.
- **Write down:** every goal that it ticked off wrongly. That is the most important number here.

### 16. Quick reactions

**Take 1080p pictures** of these three moments, by day and by night: the "get up" prompt, "WASTED" and "BUSTED". They are worth more than the test, because two of the reactions are off until somebody has compared them with real pictures.

- **Do:** **Controls** tab: leave **Let go at once when thrown off the bike** on. Let Leonida ride a motorbike along a route on a quiet road, and wait until it falls off, or brush a kerb yourself with the co-pilot.
- **Should happen:** gas and steering go to zero at once, and the log says so.
- **Write down:** how often it let go although nobody had fallen off.

### 17. Driving in the dark and in rain

- **Where:** the same route as in step 13, at night, and once more in rain.
- **Should happen:** the log says "The road is hard to see: driving more slowly and braking earlier". It drives more slowly than by day and brakes earlier.
- **Write down:** whether it was too slow or still too fast, and how often it braked for nothing.

---

## Afterwards

1. Set back what you changed: AI provider and model, **Spend at most**, **React to** 60, **Picture is** 100, **Let the game drive long trips** on.
2. Load your save if anything went wrong.
3. Send the logs, the numbers and the clips. Even "step 9 did nothing" helps.

What this plan does not cover: hours without a break, the Fitness app (Leonida can read it, but does not use it yet), PC games, and Linux.
