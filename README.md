<div align="center">
  <img src="docs/media/masthead.svg" alt="isaac-ros2-moveit-llm" width="880">
  <p>A Franka arm in NVIDIA Isaac Sim that moves, stacks and draws with cubes when you tell it to in plain words.</p>
  <p>
    <img src="https://img.shields.io/badge/Isaac%20Sim-6.2-2b8a80" alt="Isaac Sim 6.2">
    <img src="https://img.shields.io/badge/ROS%202-Lyrical-2b8a80" alt="ROS 2 Lyrical">
    <img src="https://img.shields.io/badge/MoveIt-2-2b8a80" alt="MoveIt 2">
    <img src="https://img.shields.io/badge/LLM-Claude%20Opus%205.5-2b8a80" alt="LLM: Claude Opus 5.5">
    <a href="LICENSE"><img src="https://img.shields.io/badge/licence-Apache%202.0-2b8a80" alt="Licence: Apache 2.0"></a>
  </p>
  <p>
    <a href="#results">Results</a> ·
    <a href="#how-it-works">How it works</a> ·
    <a href="#run-it">Run it</a> ·
    <a href="docs/MEASUREMENTS.md">Measurements</a> ·
    <a href="docs/ROS-ISAAC.md">Making ROS agree with Isaac</a>
  </p>
</div>

<p align="center">
  <a href="docs/media/demo.mp4"><img src="docs/media/demo.gif" alt="The arm sorts seven cubes into a tower per colour, then builds a pyramid from the red ones, while the chat panel shows the commands and progress" width="880"></a>
  <br>
  <sub>"Sort the cubes by colour into towers", then "Now make a pyramid with the red ones". Click for the 60 second video, which also has a Christmas tree.</sub>
</p>

Type "stack the red cubes" and the arm builds a tower. Ask for a Christmas tree and the model designs
one from the cubes on the table, and the arm lays it out. Ask for a yellow cube when there is none and
it moves nothing and says so.

**What it is.** Isaac Sim is the world: PhysX, the Franka arm, an overhead depth camera. ROS 2 is the
robot: MoveIt 2 plans, a behaviour tree runs each pick and place and recovers when a step fails, and
a camera node finds the cubes. A language model turns a sentence into calls to six tools. Every result is
checked against where the cubes really are in Isaac, which the robot itself never sees.

**Status.** Works end to end on one Windows laptop with a 6 GB GPU, with ROS 2 in WSL2. I built it in
December 2026, after [a Unity and Nav2 project](https://github.com/OytunOnal/unity-ros2-nav2-llm), as
the next step from game development into robotics simulation.

<details>
<summary>Contents</summary>

- [Results](#results)
- [How it works](#how-it-works)
- [Decisions](#decisions)
- [Pictures](#pictures)
- [Making ROS agree with Isaac](#making-ros-agree-with-isaac)
- [Known limits](#known-limits)
- [Run it](#run-it)
- [What is where](#what-is-where)
- [What I learned](#what-i-learned)
- [Credits and licence](#credits-and-licence)

</details>

## Results

| | |
|---|---|
| Hand position, ROS against Isaac, 8 poses | within 0.02 mm of the goal |
| Pick and place with cubes found by the camera, 12 tasks | 12 / 12, each cube within 0.1 to 0.6 mm |
| Commands done, fake table (18 commands, 5 of them in Turkish) | 18 / 18, in each of two runs |
| Commands done by the robot in Isaac, checked on ground truth | 7 / 7, and the 3 in the video |
| Pictures named right by a judge that is not told what was asked | 6 / 6 |

The picture numbers are one run per setting: 4 of 6 at medium effort, 5 of 6 once the model could look at its own picture,
6 of 6 at high effort. The Christmas tree in the video is the first picture the robot laid from
start to finish, and the same judge named it.
Every number, with the file it comes from, is in [MEASUREMENTS.md](docs/MEASUREMENTS.md).

## How it works

```mermaid
%%{init:{"theme":"base","themeVariables":{
"primaryColor":"#1f2631","primaryTextColor":"#f4f6f9","primaryBorderColor":"#3d4858",
"lineColor":"#3fd6c6","secondaryColor":"#1f2631","tertiaryColor":"#151a22",
"clusterBkg":"#151a22","clusterBorder":"#2c3541","edgeLabelBackground":"#151a22","titleColor":"#8b98a9"
},"flowchart":{"wrappingWidth":260,"curve":"basis"}}}%%
flowchart LR
  subgraph ISAAC["Isaac Sim 6.2 · the world"]
    ARM["<b>Franka arm</b><br/>PhysX, cubes"]
    CAM["<b>Overhead camera</b><br/>colour and depth"]
    CHAT["<b>Chat panel</b><br/>omni.ui"]
  end
  subgraph ROS["ROS 2 Lyrical in WSL2 · the robot"]
    FIND["<b>cube_finder</b><br/>cubes from depth"]
    AGENT["<b>agent_chat</b><br/>tools for the model"]
    TREE["<b>Behaviour tree</b><br/>look, make room, pick, place, recover"]
    MOVEIT["<b>MoveIt 2</b><br/>plans and straight lines"]
  end
  LLM["<b>Language model</b><br/>Anthropic API"]
  CAM -- "images" --> FIND
  FIND -- "cube poses" --> AGENT
  CHAT -- "command" --> AGENT
  AGENT -- "progress, answer" --> CHAT
  AGENT <-->|"tool calls"| LLM
  AGENT -- "task" --> TREE
  TREE --> MOVEIT
  MOVEIT -- "joint targets" --> ARM
  ARM -- "joint states" --> MOVEIT
  classDef key fill:#0e2b27,stroke:#3fd6c6,stroke-width:2px,color:#f4f6f9
  class ARM,AGENT,TREE key
```

<p align="center">
  <a href="docs/media/demo.mp4"><img src="docs/media/tree.gif" alt="Asked to draw a Christmas tree, the arm lays fourteen cubes from the rows at the table's sides into a tree, shown at the end from above" width="720"></a>
  <br>
  <sub>"Draw a Christmas tree". The model designed it and the robot laid it, 14 cubes in 22 minutes, shown here at 68 times speed.</sub>
</p>

The model has six tools: `see` lists the cubes the camera found, `move` puts one cube on others or
on a spot, `build` makes a row, tower, pyramid or sort, `draw` lays a picture, `look` returns a
camera image of the table, and `clear` takes the last picture back. Each answers in a line of text:
done, or why not, in the robot's own terms. The model decides which cubes and where. How to grip a
cube, in what order to lay a picture and what to move aside first is decided in code.

Place words are the user's. The user stands across the table from the robot, so "my left" is the
robot's right. `see` gives only coordinates, and the model works out "the one nearest me" itself.

## Decisions

| The decision | What forced it |
|---|---|
| **The model picks cubes and goals. Code decides how to grip.** | Whether a cube can be gripped depends on its neighbours, to within a few millimetres. The tree checks that against the camera's poses and makes room first. |
| **Every result is judged on Isaac's ground truth.** | The stock controller reported success wherever the arm was. The robot cannot grade itself, and neither can the model. |
| **The model designs the pictures. Code only checks they can be laid.** | With templates in the prompt, a recognisable picture would prove nothing. The judge is not told what was asked. |
| **No filled 2 by 2 blocks in a picture.** | The fingers need room beside each cube. Lines, outlines and corners can be laid; filled areas cannot. |
| **The arm's links run without gravity.** | Isaac's joint drives sagged under the arm's weight, 1 to 4 mm at the hand. The real Franka's controller cancels it. |
| **MoveIt restarts after every scene reset.** | Resetting sends the sim clock back to zero, and the controllers stop publishing joint states. Keeping MoveIt up across a reset failed in both tries. |

## Pictures

<p align="center">
  <img src="docs/pictures.jpg" alt="Nine pictures laid in cubes on the table, seen from above: a smiling face, a house, a tree, an arrow, the letter A, a star, a cat, a boat and a heart" width="720">
  <br>
  <sub>Nine designs from nine requests, one each. The cubes were placed in Isaac directly to look at them before the robot lays one.</sub>
</p>

Asked to draw something, the model designs the picture as rows of letters (`R`, `G`, `B`, `Y`, and `.`
for empty) as the user sees the table, up to 6 by 7 cells. The prompt gives rules, never an example.
`drawing.py` checks that the picture can be laid, picks the nearest cube of each colour, and finds an
order in which every cube can still be gripped, corners and crossings first. After drawing, the model
looks at the camera image, and clears and redraws a picture that does not read as asked.


## Making ROS agree with Isaac

The robot side runs as it would on a real arm, so most of the work was making ROS and Isaac agree. The
arm stopped where ROS said it had, but only after the clocks, the controllers' idea of "done", the
arm's weight, the fingers and the asset's link inertias were each found and fixed. Each one came to
light by measuring against Isaac's ground truth, not by watching.

The full chain, with the fixes: [Making ROS agree with Isaac](docs/ROS-ISAAC.md).

## Known limits

- **Reach.** Near the far corners of the table the arm can run out of postures: in one chat run, two
  cubes at x 0.68 m, y ±0.25 m had no posture with a straight line down to them.
- **Crowding.** The robot makes room by moving up to three neighbours aside, but it cannot push. A
  cube boxed in on every side is left where it is.
- **One camera.** A cube under another is listed as unknown until the one on top is moved.
- **Speed.** Isaac runs at 0.3 to 0.85 of real time on this laptop and each cube takes about a minute.
  The 14-cube tree in the video took 22 minutes.
- **Stop** waits for the cube in the gripper to be set down.
- **Few runs.** Most commands ran once or twice. These are counts, not rates.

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

## What is where

| Path | What |
|---|---|
| `isaac/` | scripts run inside Isaac Sim: the scene, cubes, camera and ground truth (`setup_scene.py`), the chat panel, viewport modes |
| `ros2_ws/src/franka_isaac_moveit/` | the ROS 2 package: launch files, MoveIt and controller settings, tests |
| `.../agent.py` | the model's tools and prompt, and the fake table for fast evaluation |
| `.../agent_chat.py`, `agent_robot.py` | the tools carried out by the robot: from the chat panel, or one command for the evaluations |
| `.../task_tree.py`, `pick_place.py`, `arm.py`, `grasp.py` | the behaviour tree, tasks and shapes, MoveIt calls, where the fingers can go |
| `.../drawing.py`, `shapes.py` | which cube goes where, and in what order |
| `.../cube_finder.py`, `cube_tracker.py` | cubes from the camera's colour and depth images |
| `eval/` | the command sets with their checks |
| `results/` | every result file the numbers come from |
| `scripts/` | Zenoh router, MoveIt start-up, the chat, the live evaluation |

## What I learned

1. **The robot cannot grade itself.** The controller said "done" with the arm 158 mrad away. Every
   number here is checked on Isaac's ground truth for that reason.
2. **Simulation assets are not ready for physics.** Link inertias 10,000 times too small and a mimic
   joint that bent the wrist both came with the stock scene.
3. **Give the model the judgement, keep the geometry in code.** It is good at "the cube nearest me"
   and at what a tree looks like. It is not the right place to decide whether fingers fit between
   two cubes.
4. **Test the judge's blindness too.** A judge told what was asked will find it. Not telling it is
   what makes "6 of 6" mean something.
5. **A clock that goes back to zero breaks things quietly.** After a scene reset nothing failed
   loudly; the controllers just stopped talking.
6. **Check the numbers written down as measured.** The fingertips were taken as 128 mm from the hand
   since the first commit. They are 112 mm, so every grip held a cube by its top edge, and cubes
   tipped over in the fingers near the robot's base.

## Credits and licence

The code and documents in this repository are under the [Apache License 2.0](LICENSE).

The Franka scene comes with NVIDIA Isaac Sim (Robotics Examples, ROS2 > MoveIt > Franka MoveIt) and is
not part of this repository. The MoveIt configuration builds on `moveit_resources_panda_moveit_config`,
and the ROS 2 control interface to Isaac uses
[topic_based_ros2_control](https://github.com/PickNikRobotics/topic_based_ros2_control) by PickNik.
Behaviour trees with [py_trees](https://github.com/splintered-reality/py_trees).
