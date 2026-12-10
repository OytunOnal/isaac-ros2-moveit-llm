# Making ROS agree with Isaac Sim

The robot side of this project runs as it would on a real Franka: MoveIt 2 plans, ros2_control
drives the joints, a camera finds the cubes, a behaviour tree runs each task. Isaac Sim stands in
for the hardware. Most of the work went into making the two agree, link by link, each measured
against Isaac's ground truth:

```
Isaac physics -> joint states -> controllers -> MoveIt plan -> gripper and cube -> camera
```

| Link | What was wrong | Fix |
|---|---|---|
| Clocks | Isaac runs at 0.3 to 0.8 of real time; ROS ran on the wall clock, so a move ended for ROS while the arm was still on its way. | Every ROS node runs on Isaac's `/clock`. |
| Controllers | "Done" meant "my trajectory ended", wherever the arm was. | Goal tolerance: every joint within 2 mrad and stopped. |
| Gravity | Isaac's joint drives sagged under the arm's weight, 1 to 4 mm at the hand. | The arm's links run without gravity, as the real controller cancels it. |
| Fingers | The asset's mimic joint put a torque on the wrist while squeezing. Two free drives then let a held cube slide 12 mm and tip. | Each finger has its own drive, and the right one follows the left one's opening. |
| Fingertips | Taken as 128 mm from the hand; they are 112 mm. Every grip held a cube by its top edge. | The length from the fingers' collision shapes. |
| Inertia | Link inertias were about 1/10000 of the real arm's; joint 1 slid after a carry. | PhysX works them out from mass and shape. |
| Table | It collided through a hull 17 mm above its top, so cubes floated. | It collides with its own triangles. |
| Camera | Near clip of 1 m, the robot's own lights, glare on top faces. | Near clip fixed; largest patch per colour; top face found by depth. |
| Zenoh | As a peer, Isaac announced an address WSL cannot reach; 2 of 5 starts got nothing. | Isaac runs as a Zenoh client through the router: 10 of 10. |
| Scene reset | Setting the scene up again sends the sim clock back to zero, and ros2_control stops publishing joint states. | MoveIt restarts after every scene reset. |
| Camera renders | Each scene setup made a new render product and kept the old ones; after 36 setups Isaac ran at 0.08 of real time. | The camera's render node is made once and kept. |

The numbers are in [MEASUREMENTS.md](MEASUREMENTS.md). The sections below tell each part in order.

## 1. Does ROS agree with Isaac?

`ros2 run franka_isaac_moveit check_kinematics` sends the arm to 8 positions through its trajectory
controller and compares, at each, what ROS believes with what Isaac measures. Isaac publishes the true hand
pose on its own topic ([`isaac/setup_scene.py`](../isaac/setup_scene.py)).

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

## 2. Pick and place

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

## 3. The camera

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
- **Two free fingers.** With a drive each and one target, nothing kept the fingers equally open. On a
  cube held by friction to the one below, about half the time the pair settled at 37 and 15 mm: the
  cube was pushed 12 mm aside, tipped 4 degrees, and the gripper never answered. Contact reports
  showed nothing else touching the fingers. The real gripper drives both from one motor, so the right
  finger's target is now the left's plus how much further open the left finger is. Lifting the top
  cube off a three-high tower by the base failed in 2 of 4 runs before, 0 of 4 after.
- **Fingertip length.** `FINGERTIP` was 128 mm from the first commit. The fingers' collision shapes
  end 112.4 mm below the hand, as the URDF's do, so every grip held the cube by its top 19 mm instead
  of from 15 mm over its bottom. The middle cube of a tower by the base tipped as the fingers closed
  in 6 of 9 tries; with 112.4 mm, 10 of 10.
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
