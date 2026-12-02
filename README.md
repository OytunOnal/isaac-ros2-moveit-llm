# isaac-ros2-moveit-llm

A Franka arm in NVIDIA Isaac Sim that rearranges objects on a table from plain-language commands: "put the
red cube on the blue one", "stack all the cubes". A language model picks which objects and which relation,
MoveIt 2 plans the motion, and every result is checked against the true object positions in Isaac Sim.

Work in progress. The plan:

1. Isaac Sim and ROS 2 talking both ways (done)
2. MoveIt 2 moving the arm to a pose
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

## Licence

Apache 2.0, see [LICENSE](LICENSE).
