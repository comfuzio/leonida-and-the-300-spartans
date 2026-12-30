# The shooting ranges: what costs the points, and what helps

None of this is in the app yet. Every number says where it comes from: **real** (rounds on a PS5, recorded with the owner's test scripts), **simulated** (`tools/range_hard.py`) or **guess**. The pictures of those rounds are private and are not in this repository.

## Where the points go

**Real.** 13 rounds of "Alien Beginner" (gold: 8,000) have both a log and a final score. Which log belongs to which score was worked out from order and time, so single rows can be swapped; the sums cannot. Each target is worth two hits on the body and then the head; 18 targets bring 11,125 points at most. With only one body hit wherever two targets stand together it is 9,525, with heads only 4,200.

| Score | Heads hit of 18 | Lost: target not shot | Lost: fewer body hits | Lost: thought it was a hit |
|---:|---:|---:|---:|---:|
| 7,525 | 17 | 750 | 2,650 | 200 |
| 7,400 | 17 | 750 | 2,775 | 200 |
| 5,400 | 17 | 750 | 3,125 | 1,850 |
| 5,075 | 13 | 3,750 | 2,375 | 0 |
| 4,675 | 15 | 2,250 | 2,275 | 1,925 |
| 4,275 | 16 | 1,500 | 3,000 | 2,350 |
| 3,350 | 17 | 750 | 3,050 | 3,975 |
| 2,800 | 13 | 3,750 | 2,625 | 1,950 |
| 1,650 | 12 | 4,500 | 2,050 | 2,925 |
| 750 | 6 | 8,950 | 900 | 525 |
| 475 | 4 | 10,000 | 350 | 300 |
| 300 | 4 | 10,000 | 150 | 675 |
| 125 | 0 | 11,125 | 0 | 50 |
| **Share** | | **58 %** | **25 %** | **17 %** |

- **Targets that are not shot** cost most, nearly all of it in the four rounds that collapsed. In all 41 logged rounds 155 targets were given up (79 were never seen), and 134 more never came up because the time ran out: the next group only comes when the last one is cleared.
- **In good rounds** the body hits are missing, and misses that nobody noticed. The script noticed 17 misses in 41 rounds.
- Reloading costs next to nothing. "Wrong position" cannot be told apart from "never seen" in these logs.

**The counting, read from the game's display (real):** 25 for a hit, 100 for a bullseye, times the multiplier. Five hits in a row raise it by one, up to x5. A miss takes **one step** away and empties the bar (x5 becomes x4, x3 becomes x2). It does not go back to x1, as was thought.

`range_losses.py` makes such a table, with seven reasons, from the diary that the new aiming loop writes.

## Why the code so far would fail (review, worst first)

| | What | Costs |
|---|---|---|
| 1 | `range_eyes.py` looks for a guessed kind of target. In 1,941 real pictures it found **none** and called only medals and button signs "cannot tell". It never shoots at something wrong, and never at all. | everything (real) |
| 2 | `shooting_range.py` and `range_plan.py` take the view to turn in proportion to the stick. Really 0.6 of the way gives about 11 % of the speed and 0.8 about 40 %, so small corrections do nothing. | nearly everything, even with perfect eyes: 75 points in the median (simulated) |
| 3 | Groups are expected by the clock. In the game they come when the last one is cleared, so after one slow target the plan is wrong for the rest of the round. | part of the 58 % |
| 4 | Nobody looks whether a shot was a hit. The plan goes on to the head, or to the next target. | 17 % (real, the test script had the same gap) |
| 5 | A picture is expected 0.17 s after the push. Measured: 0.22 s, in another setup 0.5 s. | turns too far, then to and fro |
| 6 | A miss was counted as "back to x1", so the order of the targets was chosen with wrong values. | small; corrected |
| 7 | No idea of the place: the character moves forward every few rounds and is not put back. | real, but not measured |
| 8 | `tools/range_sim.py` has none of this: its stick is proportional, its groups follow the clock. The 7,143 points in the change log come from there and **say nothing about the game**. | misleading |

## How others aim with late pictures (research)

**The game's own settings.** Public pages say that GTA VI has aim sensitivity, acceleration, a response curve, dead zones and aim assist: [games.gg](https://games.gg/grand-theft-auto-vi/guides/gta-6-best-controller-settings/) names ranges (sensitivity 0 to 14, assist 0 to 5, which slows the reticle on a target), [Beebom](https://beebom.com/gta-6-best-aim-settings/) suggests a linear curve with a small dead zone. **None says how many degrees per second a setting means, or anything about slow motion.** So it has to be measured in the round. A linear curve would make the stick easier to learn; that is a guess until it is tried.

**Steering by what the camera sees (visual servoing).** The aim is corrected from the error in the picture instead of being calculated once. That forgives wrong numbers, but with a late picture it swings to and fro unless the turning is slow.

**Smith predictor.** Keeps a small model of the thing it steers, and takes what was already ordered but is not visible yet into account. It allows quick turning in spite of the delay, but only as well as its model fits; the modified forms in robotics correct the model with every measurement ([Robotica 2002](https://www.cambridge.org/core/journals/robotica/article/modified-smith-predictor-with-dementhonhoraud-pose-estimation-algorithm-for-3d-dynamic-visual-servoing/822D5318473ECFB5A25852C1C8E07800); Sensors 2024, [PMC11398195](https://pmc.ncbi.nlm.nih.gov/articles/PMC11398195/)).

**Kalman and alpha-beta filters.** Smooth a noisy place and guess the speed of something that walks. With time stamps they cope with late and missing pictures (Lund 2002). For targets that mostly stand still, the average of the last pictures does the same with one number to choose instead of five.

**Learning the response while running.** Broyden updates (Jägersand; Hosoda) and recursive least squares (Piepmeier) learn how the picture answers a push, without calibration; Wang and others (JACIII 2016, 2021) add the delay. They expect a proportional answer. Ours has a dead zone and a steep curve, so its shape has to be learned as well.

**Recommendation: one closed loop with a predictor that is corrected by every picture.** Measure how far the background moved and take that for the truth; use a learned model of the stick (dead zone, curve, delay, one speed each for normal, aiming and focus) only for the time that no picture shows yet; relearn it at the start of every round and after two misses. Everything is our own code; only the ideas are from these works.

## Seeing the real targets and the score

`range_targets.py` replaces `range_eyes.py`. It looks for the real figures with patterns drawn in the code, and `range_hud.py` reads points, multiplier, bar, clock and bullets.

Tried on the private pictures (**real**; the limits were chosen on the same pictures, so new rounds can be worse):

| | Result |
|---|---|
| Alien heads | 324 sure heads in 263 of the 420 pictures of four rounds; 193 more in a fifth recording |
| Pictures with nothing found | about 1 in 5. In those looked at, most show no target; some show one in the bluish shadow by the UFO, in a cloud of dust, or half covered |
| Wrong "sure" heads | none seen among the least certain ones; none in 408 pictures of other ranges |
| Red spots of the hunting range | 289 sure spots in 408 pictures; the smallest animals stay "maybe" |
| Wrong "sure" red spots | 19 in 874 pictures of **other** ranges (a red lamp, a blanket in a car, an orange cone), so this reader is only for the hunting range |
| Display | read in about 9 of 10 pictures; the final scores agree with the written ones. 10 of 316 readings contradict the one before, and `plausible` refuses those. The bullets have their own digits and are read in every one of these pictures (see "Magazine and heads") |
| Time | 0.02 s for a whole picture on the laptop, less when only a part is searched |

### Zombies, robbers and robots

`range_figures.py` finds the heads of the other figures. Every reader is meant for its own range only; nothing uses them yet.

| Range | Sign | Real pictures (every sure hit was looked at) |
|---|---|---|
| Zombies | yellow-green skin with a light line around the head and more skin below | 74 sure heads in 46 of 78 pictures of one round by day, all right |
| Cops and robbers | the striped shirt; the head sits above it | 190 sure heads in 455 pictures of four rounds (dusk, night, day), all right |
| The officers there | dark uniform with a light line, hands at the belt | friends (`foe=False`): 14 marked, all right |
| Saloon | red scarf between the two halves of a blue jacket, grey face above | 78 sure heads in 52 of 94 pictures of one round by day, all right |

The limits were chosen on the same pictures, so new rounds can be worse. A robber whose head is on or right beside an officer is never sure, even when the officer is doubtful.

**Not possible yet:**

- The saloon at night: lanterns turn the blue jackets yellow, and nothing is found.
- Zombies in weak light are never sure, because there are no such pictures.
- Robbers are found through the scope. Without it the stripes are too fine. Robbers with folded arms are missed.
- An officer right behind a robber is seen only as far as something of them looks out: see [An officer right behind a robber](#an-officer-right-behind-a-robber).
- Friends in the higher zombie rounds, which have penalties, are unknown: pictures are missing. Those rounds must not be shot with this reader.

`Follower` is for a live picture, for aliens, zombies, robbers or robots. It looks around the figures it knows, for robbers always with a look for officers beside them, and at everything twice a second or as soon as one is lost.

| One picture, on the laptop | Whole, before | Whole, now | Around a known figure |
|---|---|---|---|
| Robbers and officers | 106 ms | 22 ms | about 12 ms |
| Aliens | 39 ms | 22 ms | 9 ms |
| Zombies | 49 ms | 10 ms | 5 ms |
| Robots | 13 ms | 11 ms | 3 ms |

- **Real:** the faster readers for aliens, zombies and robots give exactly the results of the slower ones (361 pictures compared). Following them never showed a figure that the whole search does not see. Around a known robber the follower finds the same heads as the whole search; in 7 of 143 cases the height of the head differed, by at most 4 points of 1024, still within the head.
- **Drawn:** a robber sliding at up to 900 points a second, 20 pictures a second, was found in 91 of 92 pictures, always at the right place. How fast real robbers slide has only been noted roughly (about 170 points).
- **On a hot laptop:** at about 60 % of its clock and with one thread, robbers take 43 ms instead of 108 for the whole picture and 15 instead of 34 around a known one (median; at worst 73 and 33 ms). With four such processes at once it was about 60 instead of 137. A small, rough picture now says where it is worth looking in full. In all 455 real pictures of that range the 517 officers are the same as before, and no robber gained or lost "sure"; two doubtful robbers differ. This was measured with recorded pictures, not beside a running stream.
- **Limit:** between two whole looks, a new figure or officer elsewhere in the picture is seen up to half a second late.

## Standing in the right place

`range_place.py` compares landmarks with a start picture and says how far the view is turned and whether the character stands closer. `Keeper` turns back, steps back, looks again, and refuses when it does not fit.

- **Real:** within one round, two independent ways of measuring how far the view turned agree within 0.1 degrees in 29 of 30 pairs of pictures; in one, after a quick turn, the simple one was 9 degrees wrong. Between rounds in other light it found **no** agreement (0 of 16 pairs), and said so. It therefore needs a start picture from the same visit, taken in the same view.
- **Drawn:** tried with drawn walls that are turned, tilted, darker, partly covered or a step closer.
- **Open:** how far one push of the stick walks in the game.

## One aiming loop for all ranges

`range_aim.Sharpshooter` does what the research recommends. It measures in every picture how far the view turned, learns dead zone, curve, delay and speeds with a few pushes to and fro in the first seconds, and fires only inside the target. After every shot it waits until the score says what happened. After a miss it aims at the body and more strictly; after two in a row it stops firing and measures the stick again.

**Everything here is simulated.** `tools/range_hard.py` uses the measured stick, delay, counting, places, order and time. Guessed: how much they change from round to round, how a shot spreads, how often the reader fails. As a check, it also plays the way the real rounds were played: that brings 2,100 points in the median and 5,350 at best. The real scores had a median of 3,350 and a best of 7,525, so the pretended range is, if anything, harder for that way of playing.

200 rounds that were not used for choosing any setting (`python tools/range_hard.py`, with `--slow-picture` and `--mixed`):

| | Median | Worst 10 % (mean) | Gold (8,000) | Misses a round | Friends hit |
|---|---:|---:|---:|---:|---:|
| **"Alien Beginner"**, picture 0.23 s late | | | | | |
| the way it was played | 2,100 | 622 | 0 % | 1.3 | 0 |
| code before (with perfect eyes) | 75 | 32 | 0 % | 0.5 | 0 |
| new loop | 10,125 | 6,952 | 90 % | 1.1 | 0 |
| new loop, position held | **10,175** | **7,919** | **94 %** | 1.1 | 0 |
| **The same, 0.5 s late** | | | | | |
| the way it was played | 125 | 48 | 0 % | 2.8 | 0 |
| new loop | 5,188 | 2,179 | 2 % | 2.4 | 0 |
| new loop, position held | 5,725 | 2,640 | 2 % | 2.4 | 0 |
| **Invented ranges with walking targets and friends** | | | | | |
| the way it was played | 575 | 169 | 0 % | 1.2 | 12 |
| new loop | 4,138 | 1,728 | 1 % | 1.6 | 0 |
| new loop, position held | 4,125 | 1,702 | 2 % | 1.7 | 0 |

- A miss is noticed after 0.33 s in the median (0.6 s with the later picture), always before the next shot.
- **The delay matters most.** With 0.5 s the gold is out of reach most of the time, so a quick stream is worth more than any setting.
- **Holding the position** helps in the worst rounds; in the median it makes little difference.
- No friend was hit in these 400 mixed rounds; before the last change (see "Tried on real pictures") it was two. With less room beside them it was 3 in 200.
- A head shot now waits until the pictures show most of the way from the chest to the head, because the game slows the view on a target. That brings about 1,000 points in the median and fewer misses; where targets walk it costs about 400.
- Slow motion is not used in these rounds. The loop learns its own speed for it, but **when** it is worth using is open.

## Magazine and heads

Two rules from a player's video guide by TheXclusiveAce (watched, nothing copied) that the loop did not have.

**1. How many bullets are left, from the display.** The loop always believed in 33.

- **Real:** the recorded weapons show up to 5 or 6 (the sniper), 20 or 33. The bullets are written in other, blocky digits than the rest, and the old reader got 65 of 126 right, 30 wrong and 31 not at all. The digits are now drawn in the code: all 126 right. The shapes were drawn after these same pictures, so eight other recordings were read as well: a number in all 846 pictures with a display, and the 201 of them looked at were all right.
- **Loop:** two pictures in a row have to show the same number. The most it has seen is what fits in. Numbers from while it reloads, or from the moment of a shot, are not used. When a number cannot be read, it counts by itself as before. When a reload did not work, it notices.
- **Simulated,** 20 rounds each without pictures, 70 s, median points:

| The weapon holds | Aliens: believes 33 | reads it | Zombies: believes 33 | reads it | Robbers: believes 33 | reads it |
|---:|---:|---:|---:|---:|---:|---:|
| 33 | 10,338 | 10,338 | 9,525 | 9,525 | 8,212 | 8,212 |
| 20 | 8,088 | 9,688 | 7,362 | 8,900 | 6,762 | 8,512 |
| 6 | 1,125 | 9,675 | 938 | 8,662 | 975 | 8,350 |
| 3 | 400 | 7,925 | 400 | 7,488 | 400 | 6,875 |

- The left columns are too dark: an empty weapon does nothing here, while the game may reload by itself. Reloading takes 1.6 s for every weapon here, and shooting is equally quick; a real sniper is slower. So this does not say which weapon is best.
- **Read from drawn pictures,** a weapon with 6: aliens 9,175 (5 rounds), robbers and officers 2,950 (15 rounds), no officer hit. The first try failed: in front of a bright sky the white digits were not read, and the loop stood there with an empty weapon. Two brighter levels repaired that. In front of a pure white cloud the number may still be missing; then the loop counts by itself.
- With officers, 300 rounds without pictures: 2,088 points with 6 bullets, 2,175 with 33, no officer hit.

**2. Only heads at x5.** In the simulation this **costs** points, so it is off (`Sharpshooter(heads_from=5)` turns it on). 30 rounds each, the same ones for every column, median points:

| Range | Body, body, head (as now) | Heads only at x5 | From x3 | Always |
|---|---:|---:|---:|---:|
| Aliens | 9,600 | 8,375 | 6,575 | 4,200 |
| Zombies | 9,800 | 7,975 | 5,838 | 2,925 |
| Robbers | 8,388 | 7,825 | 5,162 | 2,588 |
| Robots | 4,362 | 4,362 | 3,562 | 2,038 |
| Robbers and officers, invented, walking | 2,925 | 2,712 | 2,400 | 1,188 |
| Aliens, invented, walking | 4,800 | 4,888 | 4,088 | 2,775 |

- Why: a head ends the target after one shot. Two shots at the body before it bring 50 points more, times five, and two more steps for the multiplier. Here the targets run out, not the time.
- That is a **guess about the game**: it holds as long as the next group only comes when the last one is gone, and a third hit at the body ends a target. Real rounds would have to decide.

## Readers and loop together

`range_look.Look` joins the readers for the loop: a picture goes in; places in degrees, the turning of the view and the points come out. Where the chest is below the head was measured by eye on real pictures of each range.

**Everything here is simulated.** `tools/range_world.py` takes camera pictures of a drawn range, with smear while turning and compression, and the loop knows only what is read in them. A shot counts where the drawn figure is. The figures are as large as in the real pictures. New round numbers, 70 s each; "told" means that the loop gets the places without a picture, with a guessed error:

| Range | Rounds | Median, told | Median, pictures | Worst, pictures | Targets read | Friends hit |
|---|---:|---:|---:|---:|---:|---:|
| Aliens | 5 | 9,275 | 9,275 | 6,125 | 95 % | 0 |
| Zombies | 5 | 7,700 | 9,900 | 6,525 | 91 % | 0 |
| Robbers | 5 | 6,875 | 7,750 | 4,775 | 98 % | 0 |
| Robots | 5 | 3,275 | 4,025 | 2,125 | 79 % | 0 |
| Robbers and officers, invented, walking | 20 | 1,988 | 2,775 | 1,075 | 97 % | 0 |

- **What this shows:** the parts fit together, and reading pictures costs nothing compared with the guessed errors used before. **What it does not show:** points in the game. The figures are drawn, clean and in good light, and five rounds are few.
- **Lower than before the last change:** the loop now waits longer before it fires (see below). In these five rounds robbers and robots lost points by it; in the 50 rounds without pictures further down they gained. Five rounds cannot decide that.
- **The 20 rounds with officers** were played again with the look for officers right behind a robber (see below), and with robbers drawn with raised hands like the real ones. Before, they brought 3,075 (worst 1,200) with three doubtful readings, two of them a robber exactly in front of an officer. Now it is 2,775 with one doubtful reading. The drawing and the reader changed together, so how much each of them did is not known. No officer was hit, before or after.
- **Found this way:** head shots were fired too low (see above), and an officer standing beside a robber's *chest* did not hold back the shot, only one beside the head. In an earlier run one officer was hit because of that. Both are corrected; in a third of the real pictures of robbers no sure target was lost (66 before and after).
- **Limit:** an officer almost completely behind a robber is still often not seen: see the next section.
- **Time counts:** the rounds assume that a picture is ready 0.2 to 0.26 s after it was taken, reading included. When the laptop was hot, with one thread, a robber picture took 0.3 s in these runs, too slow for a live round. The reader has been made about two and a half times faster since (see the table further up).
- Not in the drawn pictures: muzzle flash, dust, texts such as "+75 HIT", slow motion, weak light.

**Not connected yet:** neither app nor controller uses any of this, and the chain has never run on a real picture stream.

## An officer right behind a robber

The rule is: when in doubt, do not shoot. Besides whole and half officers, the reader now looks for any piece of an officer's light line that comes out behind a sure robber. It lays the outline of an officer behind him in 2,673 places and sizes and leaves out what his own board hides. A piece of line counts only when it is about as bright as the robber's own line and has something as dark as his shirt inside. A doubt lasts half a second, also when the next picture does not show the officer. Cost: about 4 ms, only for robbers who would be shot at.

**Pasted together from real pictures** (real robbers put in front of 10 real officers, in the same light; 560 pictures in which the robber was still "sure" before). Share in which the shot is now held back, by how far the officer's head is to the side, in halves of a head's width:

| | 0 | 0.5 | 1 | 1.5 | 2 | 2.5 | 3 | 3.5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 7 officers, near or middling | 18 % | 50 % | 52 % | 78 % | 98 % | 94 % | 98 % | 95 % |

- **Up to about one step to the side the robber hides the officer** almost or completely: he holds his hands up and is wider. What cannot be seen cannot hold back a shot.
- **Far away it works badly:** with the three smallest, blurred officers (head about 6 points wide) only 32 %, all distances together.
- **Drawn:** robbers still called sure with an officer drawn behind them: 35 instead of 100 % at one step, 4 instead of 46 % at one and a half. All 18 robbers alone stay sure.
- **The price:** in the 455 real pictures 11 of 199 sure robbers lose it; beside three of them a real officer stands. The loop fires in 162 pictures instead of 177.
- The limits were chosen on these same pictures. No real picture shows an officer right behind a robber, so whether the game ever places them like that is still not known.

## Tried on real pictures

`tools/range_replay.py` holds one recorded picture still and lets the loop turn a pretended camera in it: the readers see the real figures in the real light, the loop aims and "fires", and the place of every shot is known. No game and no controller. The pictures are private; the tool contains none.

**Real:** the pictures, and what the readers see in them. **Pretended:** the stick, the delay, that nothing moves, and that every shot counts as a hit.

| Range | Pictures | With a sure target | Fired in | Shots | Beside what was aimed at |
|---|---:|---:|---:|---:|---:|
| Robbers and officers (4 rounds) | 455 | 177 | 162 | 467 | 13 |
| Zombies | 78 | 46 | 38 | 113 | 3 |
| Saloon robots by day | 94 | 52 | 50 | 143 | 2 |
| Aliens (5 rounds; of one, every second picture) | 601 | 343 | 340 | 1,016 | 19 |
| **Together** | **1,228** | **618** | **590** | **1,739** | **37 (2 %)** |

- **Every shot was aimed at a real target.** None went at an officer, a prop or the player's own character. This was judged by eye, by one viewer, on sheets with every shot marked, before the last change, which only takes shots away.
- Nearly all shots beside were at the body, fired while the view was still turning.
- **The saloon at night:** 125 pictures, no sure target, so no shot.
- The first shot comes after about 0.9 to 1.5 s.

**Three faults found this way, all corrected:**

| | Before | Now |
|---|---:|---:|
| Head shots beside the head (a selection of pictures) | 19 of 111 | 1 of 102 |
| Body shots beside the body (the same selection) | 6 of 240 | 0 of 236 |

1. Head shots landed too low, on small robots on the scarf: the smallest error allowed was wider than a small head.
2. Some first shots were fired while the view was still turning. The loop now trusts less in a turn that no picture shows yet.
3. The aiming point on the body was too low for aliens (sandbags) and zombies (between the legs of the bent one).

The new values were chosen on that selection, which is part of the table further up. They cost time: the first shot comes about 0.2 s later. In 50 new simulated rounds each, without pictures, the median went from 9,288 to 9,638 for aliens, 7,300 to 8,038 for zombies, 6,975 to 7,638 for robbers and 2,888 to 3,375 for robots; where aliens walk among friends it fell from 5,462 to 4,862. Fewer misses everywhere, no friend hit.

**A sure target, but no shot: 28 pictures.** 15 of them show robbers. Before the look for officers right behind a robber it was seven, and 27 of 175 before the corrections below. Of those seven, four times a real officer stands beside him, twice a second figure the reader is not sure of, once a van window is taken for an officer. The other 13 (zombies, robots, aliens) have not been traced.

**Why robbers were not shot at, and what changed**

1. **Walls taken for officers.** Of 517 "officers" in the 455 pictures only 34 are real, looked at one by one; the rest are light walls with a dark window. An officer now has to fit better, or have three quarters of the light outline, or one side of it completely. All 34 are still found and 55 false ones are left. With the real ones made worse on purpose (blurred, smeared, darker, brighter, smaller, compressed, legs hidden) at most one more is missed than before; with one side hidden 28 of 68 instead of 32, and the separate look for half officers beside a robber helps there.
2. **"Sure" came and went.** Far robbers lie right at the limit, and the smallest shift of the picture changed the answer. Who was sure now stays it for a slightly poorer fit, at the same place and in the same size only. All 33 figures in the real pictures with such a fit are robbers.
3. **A glimpse blocked the shots.** Somebody seen in one or two pictures and then no more counted as ducked for three seconds; now for half a second. In 600 simulated rounds with friends two were hit, before and after.

These officers stand in only six different places, in two of the four rounds. One that the reader never found would be missing in the 34. Whether the stricter rule holds in another light or on another level is not known.

**A crash found on the way:** when a followed robber or alien turned far enough out of the picture, the reader stopped with an error. Now it looks for the figure everywhere again.

**Not shown by this:** moving targets, muzzle flash and dust that change from picture to picture, the real stick, the real delay. The crosshair and the scope are part of the picture and turn along with it. The whole chain has never run on a live stream.
