# Hunting: one bullet, or none

None of this is in the app yet and **nothing has been tried in the game**. The facts about missions, animals and weapons are in `assets/gta_vi_hunting.json`, each with source and certainty.

## The red spots

`hunt_eyes.py` does not know how the spots really look, because no picture of a wild animal in focus was there. So it uses what the player knows: focus **shows** them. A spot was not there in the picture just before focus; plants, signs and blood were red already. It also has to be roundish, even, and visible in three pictures. Everything else is "cannot tell", and then nobody shoots.

| Drawn pictures | |
|---|---|
| Spots found by day, at dusk, at night, in low sun and in fog | 157 of 180; the very small ones are missed |
| Red flowers, signs, blood and lamps taken for a spot | 0 of 120 |
| **Real** pictures of the shooting range, without any spot | 0 false ones in 30 tries |

## The shot

`hunt_shot.py` looks through the scope, measures how the view answers the stick, presses focus and keeps the spot in the middle. It says where the spot will be when the bullet leaves, checks a moment later how wrong that was, and fires only when even its worst recent mistakes would have hit. After one shot it never fires again. Without a clear line, or without knowing, it does not fire; people, pets and vehicles within 2 degrees count as in the line.

500 simulated tries (`python tools/hunt_sim.py`):

| | Clean | Destroyed | Let go | Somebody in the line |
|---|---:|---:|---:|---:|
| fires as soon as the spot is in the middle | 371 | 51 | 78 | 85 |
| this one | 281 | **1** | 218 | **0** |

**Guessed** in that simulation: breathing sway, how fast animals walk, how the scope turns, how large the spots are. Only the delay and the shape of the stick come from real rounds, at the shooting range. A bullet that drops over a distance is not in it; the shot is only taken when the spot is large in the scope.

**A problem that is open:** the car and person recognition in the app knows no pets, and to such a model a coyote or fox may look like a dog. Until that is solved with real pictures, somebody has to say that there is no pet near.

## Pictures that are needed

From the PS5, full size, not cropped. Two or three of each are enough.

1. The same animal through the scope **just before** focus and **in** focus, without moving in between: once by day, once at dusk or night, once in the swamp.
2. Focus on a small animal (rabbit, iguana) and on a large one (boar, alligator), near and far.
3. Focus on an animal that stands in red or orange plants, and on one that has been hit.
4. Focus on a person, a dog and a car: do they get red spots as well?
5. A short video, about 20 seconds: scope up, stick released, so that the breathing can be measured; then the stick pushed fully to the right.
6. The question at a dead large animal (D-pad up), and at a small one (Triangle).
7. What the screen says at the car, and at the giver's place when handing over.
8. A ruined animal and what the game says about it.
9. The map with the cursor on a hunting icon.

## The whole hunt

`hunt_steps.py` puts it in order: save, drive to the edge of the area, walk in, look, one shot, see what became of the animal. Then for a large one: to the body, D-pad up **when the game asks**. For a small one: hold Triangle, carry it to the car, drive to the giver, hand it over.

- A missed shot, a ruined animal, an attack, death or the police end the hunt at once. Everything is let go and the report says to load the save.
- No save, no hunt. No button without the game's own sign. "Cannot tell" is never taken for yes.
- The car stays about 120 m outside the area, so it never gets into the swamp and does not scare the animals. If the ground cannot be judged, it stops earlier.
- It keeps 30 m away from animals that attack.
- Which button puts a carcass into the car is not certain (one guide says Square), so it presses only what the game names.

In 2,000 pretended hunts with 13 kinds of trouble none of what must never happen did: a second bullet, a hunt without a save, a car in the swamp, a button without a sign, going on after the end. **That tests the order of the steps, not the eyes and hands**: walking to the body, finding animals and reading the game's signs do not exist yet, and nothing is connected to the controller.
