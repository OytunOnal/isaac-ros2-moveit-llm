# Measurements

Every number in the README comes from here, and every number here comes from a file in
[`results/`](../results). Ground truth is Isaac Sim's own record of where the hand and the cubes
are, published on its own topics for the evaluations only. Nothing on the robot's side reads it,
and the language model never sees it.

All runs: Windows 11 laptop with a 6 GB RTX 3060, Isaac Sim 6.2, ROS 2 Lyrical in WSL2. The
language model is claude-opus-5-5 through the Anthropic API unless a row says otherwise.

## 1. Kinematics: does ROS agree with Isaac?

`ros2 run franka_isaac_moveit check_kinematics` sends the arm to 8 positions and compares, at each,
what ROS believes with what Isaac measures. Files: `results/kinematics-20261202-*`.

| | Before the fixes | Now |
|---|---|---|
| Joint error when the controller reports success | up to 158 mrad (one pose, wall clock) | at most 1.8 mrad |
| Joint error once the arm has stopped | up to 4.7 mrad | 0.0 mrad |
| Hand distance from the goal | 1.0 to 4.0 mm | at most 0.02 mm |
| Hand pose, ROS model against Isaac, same joint angles | within 0.07 mm | within 0.02 mm and 0.04° |

## 2. Pick and place, cubes found by the camera

`ros2 launch franka_isaac_moveit pick_place.launch.py tasks:=eval/pick_place.yaml`: twelve chained
tasks, no language model. **12 / 12** (`results/pick_place-20261204-015111.*`); with positions taken
straight from Isaac instead of the camera, the same twelve ended within 0.1 to 0.2 mm
(`results/pick_place-20261203-164819.*`). Each task took 47 to 56 s.

| task | goal | camera off by (mm) | placed off by (mm) |
|---|---|---|---|
| m1 | red to (0.35, -0.05) | 0.7 | 0.7 |
| m2 | blue to (0.60, -0.15) | 0.7 | 0.7 |
| m3 | green to (0.40, 0.15) | 0.7 | 0.7 |
| m4 | red to (0.55, 0.10) | 0.4 | 0.2 |
| m5 | blue to (0.30, -0.20), near the base | 0.6 | 0.6 |
| m6 | green to (0.65, 0.20), far out | 0.8 | 0.5 |
| s1 | red on blue | 0.9, 0.9 | 1.5 |
| s2 | green on red: a tower of three | 1.0, 0.6 | 1.3 |
| m7 | green to (0.45, 0.25), off the tower | 1.6 | 1.1 |
| m8 | red to (0.45, -0.15) | 0.6 | 0.1 |
| m9 | blue to (0.55, 0.05) | 0.9 | 0.7 |
| s3 | red on green | 0.8, 0.0 | 0.8 |

## 3. Commands, on a fake table

The model calls the same tools as with the robot, but a `FakeTable` carries them out by moving
cube positions, so a run of 18 commands takes a minute or two and needs no Isaac. Each command in
[`eval/agent_commands.yaml`](../eval/agent_commands.yaml) has checks on where the cubes end up;
the same result reached another way counts.

`python3 -m franka_isaac_moveit.agent_eval eval/agent_commands.yaml results`

| case | command | Claude, run 1 | Claude, run 2 | qwen3.5:4b, best run |
|---|---|---|---|---|
| n1 | Put the red cube nearest the robot on the blue cube in the middle. | yes | yes | yes |
| n2 | Stack the red cubes. | yes | yes | yes |
| n3 | Make a tower of the blue cubes. | yes | yes | yes |
| n4 | Move the blue cube nearest the robot over to my left. | yes | yes | yes |
| n5 | Move the blue cube in the middle to your left. | yes | yes | yes |
| n6 | Put the green cube on my right onto the red cube closest to it. | yes | yes | yes |
| n7 | Put a red cube on each blue cube. | yes | yes | yes |
| n8 | Build a small pyramid. | yes | yes | yes |
| n9 | Make a row of a red, a green and a blue cube, in that order. | yes | yes | yes |
| n10 | Sort the cubes by colour into towers. | yes | yes | **no** |
| n11 | Swap the blue cube in the middle with the red cube nearest the robot. | yes | yes | **no** |
| n12 | Put the blue cube that has a red cube on it onto the other blue cube. | yes | yes | yes |
| n13 | Put the yellow cube on a red one. | yes | yes | yes |
| t1 | Kırmızıları üst üste koy. | yes | yes | yes |
| t2 | Ortadaki mavi küpü sağıma taşı. | yes | yes | yes |
| t3 | Bana en yakın yeşil küpü robota en yakın mavinin üstüne koy. | yes | yes | **no** |
| t4 | Bir kırmızı küpü bir mavinin üstüne koy. | yes | yes | yes |
| t5 | Mavileri üst üste koy. | yes | yes | yes |

Claude, effort high: `results/agent-20261207-142336.*` and `-170300.*`, 18 / 18 each. The local
model, qwen3.5:4b on Ollama on the same laptop, was tried first so the project would cost nothing
to run. Three runs while its prompt was tuned scored 12, 14 and 15 / 18
(`results/agent-20261206-131531.*`, `-131952.*`, `-132242.*`; the table shows the last). Its
misses were of two kinds: place words read wrong (which cube is nearest the user, which side is
the user's left), and a swap or a sort reported as done when it was not.

## 4. Commands, with the robot in Isaac

`scripts/live_eval.sh <cases>`: for each case the scene is set up again, MoveIt restarts, the
command runs, and the checks are applied to Isaac's ground truth. File: `results/agent_live.jsonl`.

| case | command | done | seconds | model requests | input / output tokens |
|---|---|---|---|---|---|
| n13 | Put the yellow cube on a red one. | yes | 7 | 2 | 2,772 / 109 |
| n2 | Stack the red cubes. | yes | 268 | 3 | 4,357 / 138 |
| n6 | Put the green cube on my right onto the red cube closest to it. | yes | 84 | 3 | 4,459 / 217 |
| n9 | Make a row of a red, a green and a blue cube, in that order. | yes | 325 | 3 | 4,393 / 150 |
| n11 | Swap the blue cube in the middle with the red cube nearest the robot. | yes | 305 | 5 | 8,683 / 594 |
| n12 | Put the blue cube that has a red cube on it onto the other blue cube. | yes | 213 | 5 | 8,140 / 408 |
| t3 | Bana en yakın yeşil küpü robota en yakın mavinin üstüne koy. | yes | 93 | 3 | 4,441 / 178 |
| d1 | Draw a heart on the table. | **no** | 946 | 8 | 30,299 / 5,332 |

**7 / 7** commands done. Most of the time is the arm: about a minute per cube moved, plus looking
before each task. n13 has no yellow cube to move, so the right answer is to move nothing and say
why. The heart (d1) counts as a fail: the cubes formed a heart, and a judge model named it one,
but it was laid cube by cube with `move` and went over the tool-call limit of 12 at the time. The
scene has changed since (every cube within reach) and the limit is 30; d1 has not been run again
to the end. Later entries in the file for n13 are checks of the start-up while it was being
fixed, run on the wrong scene, and do not count.

## 5. Pictures

Asked to draw, the model designs the picture as rows of letters. A second request, which is not
told what was asked, gets the cubes that moved and names what they show; the case passes when that
name holds one of the words in the case (heart, face, arrow...). Fake table, 20 cubes, one run
per setting:

| case | command | medium | medium, with look | high, with look |
|---|---|---|---|---|
| d1 | Draw a heart on the table. | ⬜🟥⬜🟥⬜<br>🟦⬜🟥⬜🟦<br>🟦⬜⬜⬜🟦<br>⬜🟩⬜🟩⬜<br>⬜⬜🟥⬜⬜<br>named right | ⬜🟨🟨⬜🟨🟨⬜<br>🟩⬜⬜🟨⬜⬜🟩<br>🟩⬜⬜⬜⬜⬜🟩<br>⬜🟥⬜⬜⬜🟥⬜<br>⬜⬜🟥⬜🟥⬜⬜<br>⬜⬜⬜🟥⬜⬜⬜<br>named right | ⬜🟥⬜🟥⬜<br>🟥⬜🟥⬜🟥<br>🟨⬜⬜⬜🟨<br>⬜🟨⬜🟨⬜<br>⬜⬜🟨⬜⬜<br>named right |
| d2 | Draw a smiling face. | ⬜🟦⬜⬜⬜🟦⬜<br>⬜⬜⬜🟩⬜⬜⬜<br>🟥⬜⬜⬜⬜⬜🟥<br>⬜🟥⬜⬜⬜🟥⬜<br>⬜⬜🟨🟨🟨⬜⬜<br>named right | ⬜🟨🟨🟨🟨🟨⬜<br>🟩⬜⬜⬜⬜⬜🟩<br>🟩⬜🟦⬜🟦⬜🟩<br>🟦⬜⬜⬜⬜⬜🟦<br>🟥⬜🟥⬜🟥⬜🟥<br>⬜🟩⬜🟥⬜🟦⬜<br>named right | ⬜🟦⬜⬜⬜🟦⬜<br>⬜⬜⬜🟩⬜⬜⬜<br>⬜🟥⬜⬜⬜🟥⬜<br>⬜⬜🟥🟥🟥⬜⬜<br>named right |
| d3 | Write the letter T. | 🟦🟦🟦<br>⬜🟥⬜<br>⬜🟥⬜<br>named right | 🟥🟥🟥🟥🟥<br>⬜⬜🟥⬜⬜<br>⬜⬜🟥⬜⬜<br>⬜⬜🟥⬜⬜<br>⬜⬜🟥⬜⬜<br>named right | 🟥🟥🟥🟥🟥<br>⬜⬜🟦⬜⬜<br>⬜⬜🟦⬜⬜<br>⬜⬜🟦⬜⬜<br>⬜⬜🟦⬜⬜<br>named right |
| d4 | Draw an arrow pointing at me. | ⬜⬜🟦⬜⬜<br>⬜⬜🟦⬜⬜<br>⬜⬜🟦⬜⬜<br>🟩⬜🟦⬜🟩<br>⬜🟥🟥🟥⬜<br>⬜⬜🟥⬜⬜<br>**not named** | ⬜⬜🟦⬜⬜<br>⬜⬜🟦⬜⬜<br>🟥⬜🟦⬜🟥<br>⬜🟥🟦🟥⬜<br>⬜⬜🟥⬜⬜<br>named right | ⬜⬜🟦⬜⬜<br>⬜⬜🟦⬜⬜<br>🟥⬜🟦⬜🟥<br>⬜🟥🟦🟥⬜<br>⬜⬜🟥⬜⬜<br>named right |
| d5 | Masaya bir ev çiz. | ⬜⬜🟨⬜⬜<br>⬜🟥⬜🟥⬜<br>🟥🟩🟩🟩🟥<br>🟦⬜⬜⬜🟦<br>🟦🟨⬜🟨🟦<br>named right | ⬜⬜⬜🟥⬜⬜⬜<br>⬜⬜🟥⬜🟥⬜⬜<br>⬜🟥⬜⬜⬜🟥⬜<br>⬜🟦⬜⬜⬜🟦⬜<br>⬜🟦⬜🟨⬜🟦⬜<br>⬜🟩🟩🟩🟩🟩⬜<br>named right | ⬜⬜🟥⬜⬜<br>⬜🟥⬜🟥⬜<br>🟥🟩🟩🟩🟥<br>🟦⬜⬜⬜🟦<br>🟦⬜🟩⬜🟦<br>🟨🟨🟩🟨🟨<br>named right |
| d6 | Draw a tree. | ⬜🟩⬜<br>🟩⬜🟩<br>⬜🟥⬜<br>⬜🟥⬜<br>**not named** | ⬜⬜🟩⬜⬜<br>⬜🟩⬜🟩⬜<br>🟩🟥🟥🟥🟩<br>⬜⬜🟥⬜⬜<br>⬜⬜🟥⬜⬜<br>**not named** | ⬜⬜🟩⬜⬜<br>⬜🟩⬜🟩⬜<br>🟩🟨🟨🟨🟩<br>⬜⬜🟥⬜⬜<br>⬜⬜🟥⬜⬜<br>named right |

- **medium** (`results/agent-20261207-160201.*`): 4 / 6. The arrow and the tree were not named.
- **medium, with look** (`-165857.*`): the model could see a camera image of its own picture and
  redraw it. 5 / 6; the tree was not named.
- **high, with look** (`-170115.*`): 6 / 6.

The judge's own words were not saved in these files, only whether its answer held a word of the
case.

One run each, so these show a direction, not a rate.

## Not measured yet

- A picture laid by the robot with `draw`, from start to finish.
- Follow-up commands in the chat panel ("now move it back"): covered by unit tests with a scripted
  model, not by a live run.
- Repeated runs of the same command with the robot, for a success rate rather than a count.
