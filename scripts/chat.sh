#!/bin/bash
# Talk to the robot from the chat panel in Isaac Sim, in WSL, once the scene is playing
# (isaac/setup_scene.py) and the panel is open (isaac/chat_panel.py). Restarts MoveIt (a scene
# set up again sends the sim clock back to zero, see live_eval.sh), opens rviz on its own if it
# is not up, then runs agent_chat.py until Ctrl+C. Its log: ~/isaac_test/chat.log.
#
#   bash scripts/chat.sh
#   RVIZ=false bash scripts/chat.sh        (no rviz: Isaac runs faster, for recording)
#
# The body is one function, read whole before it runs: bash reads a script as it goes, and an
# edit to this file while it ran once started a second agent, both moving the arm.
main() {
    cd "$(dirname "$0")/.."
    source /opt/ros/lyrical/setup.bash
    source ~/isaac_ws/install/setup.bash
    export RMW_IMPLEMENTATION=rmw_zenoh_cpp QT_QPA_PLATFORM=xcb
    mkdir -p ~/isaac_test
    # One agent at a time: two would each take the command and preempt each other's moves.
    pkill -INT -f "chat.launch.py"; sleep 2; pkill -9 -f "lib/franka_isaac_moveit/agent_chat"
    if [ "${RVIZ:-true}" = true ] && ! pgrep -f "rviz.launch.py" >/dev/null; then
        pkill -9 -f rviz2
        setsid nohup ros2 launch franka_isaac_moveit rviz.launch.py > ~/isaac_test/rviz.log 2>&1 < /dev/null &
    fi
    RVIZ=false bash scripts/start_moveit.sh | tail -1
    ros2 launch franka_isaac_moveit chat.launch.py 2>&1 | tee ~/isaac_test/chat.log
}
main "$@"
exit
