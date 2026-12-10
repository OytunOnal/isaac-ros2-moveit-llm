"""The Franka's frames, joints and planning group, as MoveIt names them."""
BASE, HAND = 'panda_link0', 'panda_hand'     # MoveIt's planning frame and the hand link it moves
FINGERS = ['panda_leftfinger', 'panda_rightfinger']     # links that may touch a cube
FINGER_JOINT = 'panda_finger_joint1'    # the gripper controller's one commanded joint
ARM_GROUP = 'panda_arm'     # the SRDF's planning group for the seven arm joints
READY = [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785]   # the SRDF's "ready" posture, rad
