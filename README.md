# isaac-ros2-moveit-llm

A Franka arm in NVIDIA Isaac Sim that rearranges objects on a table from plain-language commands: "put the
red cube on the blue one", "stack all the cubes". A language model picks which objects and which relation,
MoveIt 2 plans the motion, and every result is checked against the true object positions in Isaac Sim.

Work in progress. The plan:

1. Isaac Sim and ROS 2 talking both ways (done)
2. MoveIt 2 moving the arm to a pose, checked against Isaac (done)
3. Pick and place cubes, positions taken from Isaac: 12 / 12 (done)
4. Find the objects with the camera
5. Commands in plain language through a language model, up to shapes: "make a triangle", "build a
   pyramid". The model picks the shape and which cube goes where; the code works out positions.
6. Measurements, README, video

## Setup so far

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
stack. The gripper holds a cube by friction; nothing glues it to the hand. Cube positions come from
Isaac's ground truth for now; the camera comes later. Every task is judged in Isaac afterwards.

**12 / 12 placed** (`results/pick_place-20261203-164819.*`): every cube within 0.1 to 0.2 mm of its
target, resting on the table or on the cube below (height error 0.0 mm), and the cube underneath a
stack never moved (0.0 mm). 62 to 83 s per task there; with the viewport off and straight lines at
full speed (below), the same twelve run one by one took 28 to 35 s each, all placed within 0.2 mm. An earlier 12 / 12 (`-20261202-201037.*`) had the cubes floating 17 mm above the table, see
below; `-20261202-234904.*` is the 6 / 12 that followed the fix, before the inertia problem was found.

Each task runs as a behaviour tree (py_trees, `task_tree.py`): a sequence of steps with a check that
the cube rose with the hand, and a recovery branch that puts a held cube down before letting go. When
a task ends, the tree is printed with every node's outcome, here for a target out of reach:

```
{o} task [✓]
    {-} pick and place [✕]
        --> open [✓]  ...  --> lift [✓]
        --> rose with hand? [✓]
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

Then, each session:

1. In WSL: `scripts/zenoh_router.sh`.
2. On Windows, in PowerShell, start Isaac Sim as a Zenoh client:

   ```powershell
   $env:ZENOH_CONFIG_OVERRIDE='mode="client"'
   C:\isaacsim\isaac-sim.bat --enable isaacsim.code_editor.python_server
   ```

   The ROS 2 bridge extension (`isaacsim.ros2.bridge`) must load at start-up (Autoload in the
   Extension Manager). Load Window > Examples > Robotics Examples > ROS2 > MoveIt > Franka MoveIt,
   press Play, and run `isaac/setup_scene.py` through the python_server. `isaac/viewport.py` with
   `--arg mode=off|dev|video` trades what you see for speed (0.85, 0.56, 0.18 of real time).
3. In WSL: `scripts/start_moveit.sh`. For your own commands, set `RMW_IMPLEMENTATION=rmw_zenoh_cpp`.

## Licence

Apache 2.0, see [LICENSE](LICENSE).
