# isaac-ros2-moveit-llm

A Franka arm in NVIDIA Isaac Sim that does what you type: "stack the red cubes", "put the green cube
on my right onto the red one next to it", "draw a Christmas tree". Claude reads the request and calls
tools; a behaviour tree and MoveIt 2 move the arm; an overhead camera finds the cubes. Every result is
judged on where the cubes really are in Isaac Sim, not on what the robot or the model says.

![The chat panel in Isaac Sim](docs/chat_panel.jpg)

## What it does

- **Talk to it from inside Isaac Sim.** A chat panel (`isaac/chat_panel.py`) sends what you type to a
  ROS 2 node in WSL and shows what the robot is doing, cube by cube, and the model's answer. The
  conversation is kept, so a follow-up can refer to what was just done, and Stop halts the arm
  once the cube in hand is set down.
- **Plain language, any language.** You describe cubes by colour and place, as you see the table
  from your side ("the blue one nearest the robot", "on my left"). The model picks the cube from
  what the camera found; you never need its name.
- **Shapes and pictures.** Rows, towers, pyramids, sorting by colour, and pictures laid flat with
  cubes. What to draw and how is the model's own design; the code only checks that the gripper can
  lay it.
- **Measured.** Command sets with checks on Isaac's ground truth, run on a fake table (fast, no
  robot) and with the robot in Isaac Sim. For pictures, a separate model call that is not told
  the request names what the cubes show.

## How it fits together

```
 Windows: Isaac Sim 6.2                               WSL2: ROS 2 Lyrical
┌──────────────────────────────────┐                  ┌────────────────────────────────────┐
│ chat panel (omni.ui)             │─ what you type ─►│ agent_chat.py ◄──► Claude (API)    │
│                                  │◄─ status, reply ─│       │ tool calls                 │
│ overhead RGB-D camera            │──── images ────► │ cube_finder ──► cube positions     │
│                                  │                  │       ▼                            │
│ Franka + cubes (PhysX)           │◄─ joint targets ─│ behaviour tree (py_trees)          │
│                                  │── joint states ─►│       ▼                            │
│ ground truth (records only)      │─── poses ──────► │ MoveIt 2 + ros2_control            │
└──────────────────────────────────┘                  └────────────────────────────────────┘
        ROS 2 topics both ways, through a Zenoh router in WSL
```

The model calls six tools: `see` (the cubes the camera found), `move` (one cube onto others or to a
spot), `build` (a shape), `draw` (a picture of rows of letters), `look` (an image of the table, to
check a picture) and `clear` (take the last picture back). Each answers in a line of text: done, or
why not, as the robot knows it (a cube out of reach, a step that failed). Isaac's ground truth never goes
back to the model; it only goes into the records and the verdicts.

## Results

| What | Where | Result |
|---|---|---|
| Joint and hand tracking, ROS against Isaac | 8 poses | hand within 0.02 mm of the goal |
| Pick and place, cubes found by the camera | Isaac | 12 / 12, placed within 0.1 to 1.5 mm |
| Plain-language commands (13 English, 5 Turkish) | fake table | 18 / 18, in each of two runs |
| The same with a local model (qwen3.5:4b, Ollama) | fake table | 12, 14 and 15 / 18 in three runs |
| Plain-language commands with the robot | Isaac | 7 / 7 |
| Pictures named right by a blind judge | fake table | 6 / 6 |

Details and record files below; every number comes from a file in `results/`.

### Commands

`eval/agent_commands.yaml` holds the commands, said as a user would ("Move the blue cube in the
middle to your left", "Bana en yakın yeşil küpü robota en yakın mavinin üstüne koy"), each with
checks on where the cubes must end up: on another cube, in a tower, in a row in a given order, on
the user's left, swapped, or nothing moved when the request cannot be done ("put the yellow cube on
a red one" with no yellow cube). The same work done another way counts.

- **Fake table** (`agent_eval.py`, `results/agent-20261207-142336.*` and `-170300.*`): Claude
  (claude-opus-5-5, effort high) did 18 of 18 in both runs. A local 4-billion-parameter model,
  tried first to keep the project free to run, did 12 to 15 of 18 while its prompt was tuned
  (`results/agent-20261206-13*`): it mixed up the user's left and right and tried to swap cubes by
  stacking them.
- **Robot** (`scripts/live_eval.sh`, `results/agent_live.jsonl`): each command from a fresh scene,
  MoveIt restarted, judged on Isaac's truth. 7 of 7: n2, n6, n9, n11, n12, n13 and t3. From 7 s (no
  motion, the model saying why) to 325 s (a row of three cubes), 2 to 5 model requests and 2,800 to
  8,700 input tokens each.

Left and right needed the most care. The user stands across the table from the robot,
so "my left" is the robot's right. The prompt states the mapping once, in coordinates; `see` gives
coordinates only and the model works out the place words.

### Pictures

![Pictures designed by Claude, placed in Isaac Sim](docs/pictures.jpg)

Asked to draw something, the model designs the picture itself as rows of letters (`R`, `G`, `B`,
`Y`, `.` for empty) as the user sees the table, up to 6 by 7 cells. The prompt gives rules, never an
example picture. `drawing.py` checks the picture can be laid (no filled 2 by 2 block: the fingers need
room beside each cube), picks the nearest cube of each colour and an order in which every cube can
still be gripped, corners and crossings first. After drawing, the model looks at the camera image and
clears and redraws if it does not read as asked.

The images above are designs from the fake table, placed in Isaac directly to look at them before
the robot lays one. A judge model, told only "these cubes were moved; what do they show?", named 6
of 6 right with effort high (`results/agent-20261207-170115.*`); with effort medium 4 of 6, and 5
of 6 once the model could look at its own picture. One run each, so these are small numbers.

![Three Christmas trees, designed for the same request](docs/christmas_trees.jpg)

### Known limits

- **Reach.** Near the far corners of the table the arm can run out of postures: in one chat run,
  two cubes at x 0.68 m, y ±0.25 m had no posture with a straight line down to them.
- **Crowding.** The robot makes room by moving neighbours aside (up to three), but it cannot push.
  A cube boxed in on every side is left where it is.
- **One camera.** A cube under another is listed as `unknown` until the one on top is moved.
- **Speed.** Isaac runs at 0.3 to 0.85 of real time on a 6 GB laptop GPU, and each cube takes about
  a minute (47 to 56 s in the pick-and-place runs), so a 14-cube picture takes a quarter of an
  hour or more.
- **Stop** waits for the cube in the gripper to be set down.
- **Few runs.** Most commands ran once or twice; a live picture laid with `draw` from start to
  finish has not been measured yet. The one live heart was named a heart by the judge, but the
  model laid it cube by cube with `move` and went over the tool-call limit, so it counts as a fail.
- **Scene resets.** Setting up a scene again sends the sim clock back to zero, and MoveIt has to
  restart after it.

## Setup

- Windows 11, Isaac Sim 6.2 standalone in `C:\isaacsim`, on a 6 GB RTX 3060 laptop GPU. The compatibility
  checker reports too little VRAM, but a Franka scene uses about 1.7 GB and runs at 47 fps.
- ROS 2 Lyrical in WSL2 (Ubuntu 26.04). Isaac Sim ships its own ROS 2 Jazzy libraries and talks to ROS over
  Zenoh. Jazzy and Lyrical exchange `sensor_msgs/JointState` both ways without trouble.
- The Zenoh router runs in WSL and must listen on IPv4, or Windows cannot reach it through WSL's localhost
  forwarding: [`scripts/zenoh_router.sh`](scripts/zenoh_router.sh).

## Does ROS agree with Isaac?

`ros2 run franka_isaac_moveit check_kinematics` sends the arm to 8 positions through its trajectory
controller and compares, at each, what ROS believes with what Isaac measures. Isaac publishes the true hand
pose on its own topic (`isaac/setup_scene.py`).

| | Before the fixes | Now |
|---|---|---|
| Joint error when the controller reports success | up to 158 mrad (one pose, wall clock) | at most 1.8 mrad |
| Joint error once the arm has stopped | up to 4.7 mrad | 0.0 mrad |
| Hand distance from the goal | 1.0 to 4.0 mm | at most 0.02 mm |
| Hand pose, ROS model against Isaac, same joint angles | within 0.07 mm | within 0.02 mm and 0.04° |

The robot models agreed from the start. Three things did not:

1. **Clocks.** Isaac runs at 0.3 to 0.8 of real time on this laptop, while MoveIt and the controllers ran
   on the wall clock. A 4 s move ended for ROS while the arm in Isaac was still on its way. Every ROS node
   now runs on Isaac's `/clock`.
2. **"Done" meant "my trajectory ended".** The stock controller config sets no goal tolerance, so it
   reported success wherever the arm was. Now it waits until every joint is within 2 mrad and stopped.
3. **Gravity.** Isaac's joint drives hold the arm against its own weight like springs, so the shoulder and
   elbow sagged up to 5 mrad, 1 to 4 mm at the hand. The real Franka's controller cancels the arm's weight,
   so the arm's links run without gravity; everything else in the scene keeps it.

Files: `results/kinematics-20261202-150814.*` (first run, wall clock, measured before the arm had
stopped), `-153525.*` (sim time and goal tolerance, no gravity compensation: the "before" column apart
from the first row), `-154608.*` (now).

## Pick and place

`ros2 launch franka_isaac_moveit pick_place.launch.py tasks:=eval/pick_place.yaml` runs twelve chained
tasks: moves across the table (near the base, far out), a tower of three, taking it down, and one more
stack. The gripper holds a cube by friction; nothing glues it to the hand. The robot finds the cubes
with an overhead camera and decides from its fingers whether it holds one; Isaac's ground truth only
goes into the records and the verdict, given after every task.

**12 / 12 placed from the camera** (`results/pick_place-20261204-015111.*`): every cube within 0.1
to 1.5 mm of its target, resting on the table or on the cube below (height error 0.0 mm), and the
cube underneath a stack moved at most 0.1 mm. The camera saw the cubes 0.0 to 1.6 mm from where
they were, and that is most of the placing error: with positions taken straight from Isaac
(`source:=truth`, `results/pick_place-20261203-164819.*`) the same twelve ended within 0.1 to 0.2 mm.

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

47 to 56 s per task, with rviz running and the viewport off; clearing the arm out of the camera's
view before each task takes about 9 s of that. A first camera run took 60 to 72 s: four leftover
cube finders, each reading every frame, had taken some twelve CPU cores from Isaac. With them gone,
the camera's own rendering costs 2 to 6 %, and rviz about 19 %. Earlier result files:
`-20261203-190522.*` (that slow run, also 12 / 12), `-20261202-201037.*` (12 / 12 with the cubes
floating 17 mm above the table, see below) and `-20261202-234904.*` (the 6 / 12 that followed that
fix, before the inertia problem was found).

### The camera

`isaac/setup_scene.py` puts an RGB-D camera 1 m above the table, looking straight down (640x480,
about 1.6 mm a pixel), and publishes its images to ROS. `cube_finder` takes the largest patch of
each cube's colour, then the top face: what lies level with that patch's nearest pixel, by depth.
The face's centre and depth give the cube's position, its rotation the yaw (a cube turned 20
degrees read 20.0). Three things it took, each seen in a frame:

- **Near clip.** USD's default near clip is 1 stage unit, here 1 m, so nothing closer than the table
  was drawn and the cubes showed only as their shadows.
- **The robot's lights.** The arm carries small blue and green lights, nearer the camera than any
  cube, and they were taken for top faces until the largest patch of a colour counted as the cube.
- **Glare.** Under the lamp a top face showed almost white, and only the sides kept their colour;
  the top face is now found by depth, the colour only says which cube it is.

Pixel centres (index + 0.5) removed a 0.9 mm bias. Two saved frames, one with the glare, test the
finder without Isaac (`test/test_cube_finder.py`).

Each task runs as a behaviour tree (py_trees, `task_tree.py`): a sequence of steps (the first clears
the arm out of the camera's view and waits for fresh cube poses) with a check that the fingers hold
the cube after the lift, and a recovery branch that puts a held cube down before letting go. When a
task ends, the tree is printed with every node's outcome, here for a target out of reach:

```
{o} task [✓]
    {-} pick and place [✕]
        --> look [✓]  ...  --> lift [✓]
        --> holding? [✓]
        --> carry [✕]
        --> lower [-]  ...  --> withdraw [-]
    {-} recover [✓]
        {o} put down if held [✓]
            --> not held? [✕]
            --> put down [✓]
        --> let go [✓]
        --> to ready [✓]
```

Every task also records each step as it ends (planner, path, joint-limit margin, how far the hand is
from its goal, where Isaac has the hand and the cube), so a failure says where and why. The tree's
order and recovery are tested without Isaac (`test/test_task_tree.py`). Single steps can be
run with `cube:=red_cube x:=0.35 y:=-0.05` or `onto:=blue_cube`, and `until:=lift` halts after a step
to look at the robot in that state. Getting to 12 / 12 took these fixes, each found that way:

- **The fingers' mimic joint bent the wrist.** The asset ties the right finger to the left with a hard
  PhysX mimic joint. Squeezing a cube, it put a torque on the wrist (joint 5 off by 18 mrad at 7.2 N,
  5 mrad at 2 N), so every move with a cube was aborted. Each finger now has its own drive, the left
  target copied to the right before every physics step, and the fingers aim 1 cm inside the cube.
  Copied after the step, the right finger squeezed one step longer on release and pushed the cube
  0.9 mm sideways.
- **Link inertias.** The asset gives its 1 to 3 kg links inertias of about 1e-6 kg m^2, around
  1/10000 of the real arm's. After a carry, joint 1 slid up to 0.23 rad from a target that did not
  change. A recorded carry replayed inside Isaac, with ROS switched off and no cube, did the same, and
  moving joints 2 and 3 together was enough. PhysX now works the inertias out from mass and shape.
- **Floating cubes.** The table collided through a convex approximation about 17 mm above its top.
  It now collides with its own triangles, and a cube is set down on the surface before the fingers
  open instead of being dropped.
- **Finger commands.** ROS sent two finger names with one value, which Isaac ignored; arm and finger
  commands shared one topic and the finger ones got lost. The fingers have their own topic now.
- **Closing on a cube never finished.** Fingers resting on a cube report speed spikes (to 0.072 m/s,
  median 0), and the gripper's "stalled" check needs a full second without one.
- **Arm postures.** Inverse kinematics returned the first posture it found, once with a joint 0.065
  rad from its limit. Postures now come from seeds around "ready", clear of every limit.
- **Vertical moves.** Joint-space moves near the base strayed 19 mm from the vertical and knocked the
  cube. Moves to and from a cube are straight lines from move_group's Cartesian path service (Pilz LIN
  failed in tight postures), the approach posture is the one needing the least joint motion among
  those with a plannable straight descent, and a path straying more than 5 mm is refused.
- **Start-up.** A scene reset left the arm where it was, and MoveIt starting up swung it back to ready
  and shut the gripper controller down. The scene now starts at ready, and
  `scripts/start_moveit.sh` waits for Isaac's clock, checks that the controllers came up and waits
  until move_group is ready. MoveItPy's own wait for joint states ran on sim time from time 0 and gave
  up as soon as the first `/clock` arrived (6 of 16 starts); it is off.
- **Speed.** Drawing the viewport took most of each frame: the simulation runs at 0.34 of real time
  at 1280x720, 0.56 at 640x360 and 0.85 with the viewport off (`isaac/viewport.py` switches between
  off, dev and video). Straight lines ran at a tenth of full speed; swept from 0.1 to 1.0, every task
  stayed within 0.2 mm and the hand strayed at most 2.3 mm sideways at full speed, so they run at 1.0.
- **Lost messages.** As a Zenoh peer, Isaac announced itself at `[::1]`, which WSL cannot reach, and a
  new ROS process at times got nothing from it (2 of 5 tries). Started as a Zenoh client, everything
  goes through the router: 10 of 10.

## Run it

In WSL, with ROS 2 Lyrical:

```bash
sudo apt install ros-lyrical-moveit ros-lyrical-moveit-resources-panda-moveit-config \
  ros-lyrical-moveit-py ros-lyrical-rmw-zenoh-cpp ros-lyrical-joint-trajectory-controller \
  ros-lyrical-py-trees
mkdir -p ~/isaac_ws/src && cd ~/isaac_ws/src
git clone https://github.com/PickNikRobotics/topic_based_ros2_control.git   # no Lyrical package yet
ln -s /mnt/c/<this repo>/ros2_ws/src/franka_isaac_moveit franka_isaac_moveit
cd ~/isaac_ws && colcon build --symlink-install
```

The agent also needs the Anthropic Python SDK (`anthropic`) and credentials: an `ant auth login`
sign-in or `ANTHROPIC_API_KEY`.

Then, each session:

1. In WSL: `scripts/zenoh_router.sh`.
2. On Windows, in PowerShell, start Isaac Sim as a Zenoh client:

   ```powershell
   $env:ZENOH_CONFIG_OVERRIDE='mode="client"'
   C:\isaacsim\isaac-sim.bat --enable isaacsim.code_editor.python_server
   ```

   The ROS 2 bridge extension (`isaacsim.ros2.bridge`) must load at start-up (Autoload in the
   Extension Manager). Load Window > Examples > Robotics Examples > ROS2 > MoveIt > Franka MoveIt,
   press Play, and run `isaac/setup_scene.py` through the python_server
   (`--arg layout=palette` for twenty cubes along the sides, room for a picture in the middle).
   `isaac/viewport.py` with `--arg mode=off|dev|video` trades what you see for speed (0.85, 0.56,
   0.18 of real time).
3. To talk to the robot: open the panel (`isaac/chat_panel.py` through the python_server), then in
   WSL run `bash scripts/chat.sh`. It restarts MoveIt, opens rviz and runs the agent until Ctrl+C.
4. To measure: `python3 -m franka_isaac_moveit.agent_eval eval/agent_commands.yaml` in WSL for the
   fake table (no Isaac needed), or `scripts/live_eval.sh n2 n6 t3` from Git Bash for commands with
   the robot, each from a fresh scene.

For single pick-and-place runs without the model: `scripts/start_moveit.sh`, then
`ros2 launch franka_isaac_moveit pick_place.launch.py tasks:=eval/pick_place.yaml`. rviz costs
about 19 % of Isaac's speed; `RVIZ=false scripts/start_moveit.sh` leaves it out. For your own ROS
commands, set `RMW_IMPLEMENTATION=rmw_zenoh_cpp`.

## Licence

Apache 2.0, see [LICENSE](LICENSE). NVIDIA's Franka scene and assets come with Isaac Sim and are not
part of this repository.
