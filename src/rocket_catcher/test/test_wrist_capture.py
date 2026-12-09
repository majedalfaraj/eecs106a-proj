import numpy as np
import pytest

from rocket_catcher.estimator import EstimatorParams, RocketEstimator
from rocket_catcher.grasp_reference import GraspReference
from rocket_catcher.readiness import jaw_alignment
from rocket_catcher.fsm import CatcherFSM, FsmInputs, VERIFY, STOP


def test_dropout_has_one_prediction_budget():
    est = RocketEstimator(EstimatorParams(latency_tau=.25, lost_timeout=.45, max_extrapolation=.5))
    ref = GraspReference(blind_extrapolation=.5)
    for t in np.linspace(0, 1, 21):
        est.add_measurement(t, [.1*t, .5, .4])
    for now in (1., 1.4, 1.44):
        state = est.state(now)
        ref.update(now, 'APPROACH', state.as_dict())
    coast = ref._dead_reckon(1.94)
    assert coast['position'][0] == pytest.approx(.15)
    assert np.allclose(coast['velocity'], 0)


@pytest.mark.parametrize('error,age,jaw_speed,expected', [
    ([0, 0, .008], .01, 0, True), ([.03, 0, 0], .01, 0, False),
    ([0, .08, 0], .01, 0, False), ([0, 0, .08], .01, 0, False),
    ([0, 0, 0], .4, 0, False), ([0, 0, 0], .01, .1, False),
])
def test_correct_jaw_frame_and_motion(error, age, jaw_speed, expected):
    tcp = np.eye(4)
    tcp[:2, :2] = [[0, -1], [1, 0]]
    tcp[:3, 3] = [.2, .5, .4]
    target = tcp[:3, 3] + tcp[:3, :3] @ error
    aligned, _ = jaw_alignment(tcp, target, np.array([0, 0, 1]), 0, np.zeros(3),
                               np.array([0, jaw_speed, 0]), age, .001, 'z', '-x',
                               .02, .03, .04, .1, .002, .5)
    assert aligned is expected


def test_unseen_grasp_stops_without_open_or_close():
    fsm = CatcherFSM()
    fsm.step(0, FsmInputs())
    fsm.state = VERIFY
    acts = fsm.step(.2, FsmInputs(gripper='closed', grasp_result='unverified'))
    assert fsm.state == STOP and fsm.successes == 0
    assert all(a[0] != 'gripper' for a in acts)


def test_stop_on_first_tick_suppresses_startup_toggle():
    fsm = CatcherFSM()
    acts = fsm.step(0, FsmInputs(commands=['stop'], gripper='closed'))
    assert fsm.state == STOP
    assert all(a[0] != 'gripper' for a in acts)


def node_method(name, **dependencies):
    """Exercise the actual ROS wrapper's guards with mocked transport, without installing ROS."""
    import ast
    from pathlib import Path
    source = (Path(__file__).parents[1] / 'rocket_catcher/main.py').read_text()
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == 'RocketCatcher')
    method = next(n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(ast.get_source_segment(source, method), dependencies)
    return dependencies[name]


def test_failed_switch_prevents_control_loop():
    from unittest.mock import Mock
    node = Mock()
    node.args.dry_run = False
    switch = Mock(side_effect=RuntimeError('switch rejected'))
    with pytest.raises(RuntimeError, match='switch rejected'):
        node_method('run_catcher', switch_controllers=switch)(node)
    node.create_client.assert_not_called()
    node.toggle_gripper.assert_not_called()
    node.send_velocity.assert_not_called()


def test_dry_run_cleanup_never_publishes_zero_or_calls_toggle():
    from unittest.mock import Mock
    node = Mock()
    node.get_clock.return_value.now.return_value.nanoseconds = 1000000000
    node.args.dry_run = True
    node_method('send_zero')(node)
    node_method('toggle_gripper')(node)
    node._velocity_pub.publish.assert_not_called()
    node.gripper_cli.call_async.assert_not_called()


def test_home_outside_workspace_blocks_startup():
    from unittest.mock import Mock
    from rocket_catcher.grasp_reference import in_workspace
    node = Mock()
    node.find_g.return_value = np.eye(4)
    node.start_joints = None
    node.grasp_ref.wmin = [-.5, .1, 0]
    node.grasp_ref.wmax = [.5, 1, 1]
    node.grasp_ref.rmin = .25
    with pytest.raises(RuntimeError, match='outside'):
        node_method('record_start_pose', np=np, G_TCP=np.eye(4), in_workspace=in_workspace)(node)


def test_stale_joint_state_rejected_before_tf_lookup():
    from unittest.mock import Mock
    node = Mock()
    node.joint_state_time = 2.
    assert node_method('arm_state', JOINT_STATE_TIMEOUT=.1)(node, 2.5) is None
    node.tf_buffer.lookup_transform.assert_not_called()
