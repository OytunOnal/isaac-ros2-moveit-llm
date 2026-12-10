"""A tool call the model got wrong comes back to it as text; the robot's own errors do not."""
from franka_isaac_moveit import agent
import pytest


class Table:

    def move(self, cube, onto, to):
        raise TypeError("'NoneType' object is not subscriptable")     # a bug in the robot's code


def test_a_call_with_a_wrong_argument_comes_back_as_text():
    answer = agent.carry_out(Table(), 'move', {'cube': 'red_1', 'x': 'left', 'y': 0.1})
    assert answer.startswith('the call was not understood')
    assert agent.carry_out(Table(), 'move', {'x': 0.5, 'y': 0.1}).startswith(
        'the call was not understood')


def test_an_error_in_the_robot_s_code_is_not_taken_for_a_wrong_call():
    # A crash after the lift leaves the cube in the hand. Told its call was not understood, the
    # model would go on as if nothing were held, so the error is raised instead.
    with pytest.raises(TypeError):
        agent.carry_out(Table(), 'move', {'cube': 'red_1', 'x': 0.5, 'y': 0.1})
