#!/bin/bash
# Start MoveIt for the Franka in Isaac Sim, in WSL, after isaac/setup_scene.py has run.
#
# Started right after the scene reset, the controller manager at times could not switch its
# controllers on ("Switch controller timed out") and none came up; started once Isaac's clock had
# been running a while, it always did. So this waits until /clock has advanced, starts MoveIt,
# checks that all three controllers are active, and tries once more if not.
#
#   scripts/start_moveit.sh [log file]     (default ~/isaac_test/moveit.log)
#   RVIZ=false scripts/start_moveit.sh     without rviz, for batch runs: Isaac ran at 0.57 of real
#                                          time instead of 0.48. Open it later with
#                                          ros2 launch franka_isaac_moveit rviz.launch.py
source /opt/ros/lyrical/setup.bash
source ~/isaac_ws/install/setup.bash
export RMW_IMPLEMENTATION=rmw_zenoh_cpp QT_QPA_PLATFORM=xcb
LOG=${1:-$HOME/isaac_test/moveit.log}
mkdir -p "$(dirname "$LOG")"
RVIZ=${RVIZ:-true}
CONTROLLERS=3
CLOCK_ADVANCE_S=3      # seconds of sim time /clock must advance before MoveIt starts

sim_seconds() {
    timeout -k 2 5 ros2 topic echo --no-daemon --once --field clock.sec /clock rosgraph_msgs/msg/Clock \
        2>/dev/null | head -1
}

wait_for_clock() {
    local first now
    for _ in $(seq 1 30); do first=$(sim_seconds); [ -n "$first" ] && break; sleep 1; done
    [ -z "$first" ] && { echo "no /clock from Isaac Sim: is it playing?"; return 1; }
    for _ in $(seq 1 60); do
        now=$(sim_seconds)
        [ -n "$now" ] && [ $((now - first)) -ge $CLOCK_ADVANCE_S ] && return 0
        sleep 1
    done
    echo "/clock is not advancing: is Isaac Sim paused?"; return 1
}

stop_moveit() {
    pkill -INT -f "moveit.launch.py"; sleep 5
    pkill -9 -f "move_group|ros2_control_node|robot_state_publisher|static_transform|spawner|cube_finder"
    # An rviz of its own (rviz.launch.py) stays open when this one starts none.
    [ "$RVIZ" = true ] && pkill -9 -f rviz2
}

start_moveit() {
    setsid nohup ros2 launch franka_isaac_moveit moveit.launch.py rviz:="$RVIZ" > "$LOG" 2>&1         < /dev/null &
    for _ in $(seq 1 60); do
        grep -qE "activated panda_arm_controller|Failed to activate" "$LOG" 2>/dev/null && break
        sleep 2
    done
    sleep 10           # the other two spawners finish within a few seconds of the arm's
    grep -c "Configured and activated" "$LOG"
}

# A task started before move_group was ready died with "Unable to configure planning scene monitor".
wait_for_move_group() {
    for _ in $(seq 1 30); do
        grep -q "You can start planning now" "$LOG" 2>/dev/null && return 0
        sleep 2
    done
    echo "move_group did not report ready; see $LOG"; return 1
}

wait_for_clock || exit 1
for attempt in 1 2; do
    stop_moveit
    active=$(start_moveit)
    echo "attempt $attempt: $active of $CONTROLLERS controllers active"
    [ "$active" -eq $CONTROLLERS ] && { wait_for_move_group; exit $?; }
done
echo "MoveIt did not bring its controllers up; see $LOG"
exit 1
