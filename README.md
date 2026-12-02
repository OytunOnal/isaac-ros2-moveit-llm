# isaac-ros2-moveit-llm

A Franka arm in NVIDIA Isaac Sim that rearranges objects on a table from plain-language commands: "put the
red cube on the blue one", "stack all the cubes". A language model picks which objects and which relation,
MoveIt 2 plans the motion, and every result is checked against the true object positions in Isaac Sim.

Work in progress. The plan:

1. Isaac Sim and ROS 2 talking both ways (done)
2. MoveIt 2 moving the arm to a pose, checked against Isaac (done)
3. Pick and place a known object
4. Find the objects with the camera
5. Commands in plain language through a language model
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
pose on its own topic (`isaac/setup_robot.py`).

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

## Run it

In WSL, with ROS 2 Lyrical:

```bash
sudo apt install ros-lyrical-moveit ros-lyrical-moveit-resources-panda-moveit-config \
  ros-lyrical-rmw-zenoh-cpp ros-lyrical-joint-trajectory-controller
mkdir -p ~/isaac_ws/src && cd ~/isaac_ws/src
git clone https://github.com/PickNikRobotics/topic_based_ros2_control.git   # no Lyrical package yet
ln -s /mnt/c/<this repo>/ros2_ws/src/franka_isaac_moveit franka_isaac_moveit
cd ~/isaac_ws && colcon build --symlink-install
```

Then, each session:

1. In WSL: `scripts/zenoh_router.sh`.
2. On Windows: start Isaac Sim with `isaac-sim.bat --enable isaacsim.code_editor.python_server`, load
   Window > Examples > Robotics Examples > ROS2 > MoveIt > Franka MoveIt, press Play, and run
   `isaac/setup_robot.py` through the python_server.
3. In WSL, with `RMW_IMPLEMENTATION=rmw_zenoh_cpp` (and `QT_QPA_PLATFORM=xcb` for RViz under WSLg):
   `ros2 launch franka_isaac_moveit moveit.launch.py`.

## Licence

Apache 2.0, see [LICENSE](LICENSE).
