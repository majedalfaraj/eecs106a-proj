"""catch_supervisor (module 9): the catch state machine as a ROS 2 node.

Thin wrapper around supervisor_core.SupervisorCore:
  * subscriptions copy the latest message fields (and the receive time) into a
    SupervisorInputs snapshot,
  * a 50 Hz timer calls core.step(now, snapshot) and carries out the returned actions:
      - publish catcher_interfaces/CatcherMode on /catcher/mode (transient local) on every
        transition, and again at 2 Hz so late joiners and rqt always see it,
      - async std_srvs/Trigger calls to /catcher/gripper/open|close and /catcher/stop_reset
        (never blocking in a callback; re-sent while the service is not up yet),
      - std_msgs/Empty on /catcher/stop when entering SAFE_STOP,
      - one CSV row + one info log line per transition, and the running success rate.

Operator input:
  * std_msgs/String on /catcher/operator: 'g' (go), 'r' (release), 'x' (stop), 'reset'
      ros2 topic pub --once /catcher/operator std_msgs/msg/String "{data: g}"
  * keys g / r / x / c (c = reset) typed into this node's terminal when stdin is a TTY
    (`ros2 run rocket_catcher catch_supervisor`).
"""
import csv
import datetime
import os
import select
import sys
import threading

import rclpy
from rclpy.node import Node
from std_msgs.msg import Empty, String
from std_srvs.srv import Trigger

from catcher_interfaces.msg import CatcherMode, GripperReference, Readiness, RocketState
from rocket_catcher import topics
from rocket_catcher.ros_utils import MODE_QOS, sec_to_stamp
from rocket_catcher.supervisor_core import (
    OP_GO, OP_RELEASE, OP_RESET, OP_STOP, SupervisorCore, SupervisorInputs, SupervisorParams)

OPERATOR = topics.OPERATOR  # std_msgs/String operator commands

# Single-key terminal shortcuts -> operator command.
KEYS = {'g': OP_GO, 'r': OP_RELEASE, 'x': OP_STOP, 'c': OP_RESET}
KEY_HELP = "[catch_supervisor] keys: g = go/resume, r = release (HOLD), x = SAFE STOP, c = reset (leave SAFE_STOP)"


class TriggerChannel:
    """Sends std_srvs/Trigger requests without ever blocking.

    Only one request is in flight at a time; a newer request replaces one that has not been
    sent yet (e.g. 'close' replaces a queued 'open'), so the last command always wins and
    commands are never reordered. While the service is not available the request stays
    queued and poll() keeps trying every tick.

    Retries: if the call fails or the server answers success=false (e.g. the gripper toggle
    failed), the same request is re-sent after `retry_backoff` seconds, at most `max_retries`
    times, and only while `still_wanted(name)` is true (the supervisor is still in a state that
    wants that gripper action). still_wanted=None disables retrying refused requests.
    """

    def __init__(self, node, clients, label, still_wanted=None, retry_backoff=0.2, max_retries=5):
        self.node = node
        self.clients = clients          # name -> rclpy client
        self.label = label
        self.still_wanted = still_wanted
        self.retry_backoff = retry_backoff
        self.max_retries = max_retries
        self.pending = None             # name of the request waiting to be sent
        self.in_flight = None           # name of the request waiting for its response
        self.retries = 0                # re-sends of the current request so far
        self.not_before = 0.0           # node time before which a retry is not sent
        self._warned = False

    def request(self, name):
        """A new request from the supervisor (fresh retry budget)."""
        self.pending = name
        self.retries = 0
        self.not_before = 0.0
        self._warned = False

    def poll(self):
        if self.pending is None or self.in_flight is not None:
            return
        if self.node.now() < self.not_before:
            return
        if self.retries > 0 and not self._wanted(self.pending):
            self.node.get_logger().info(
                f'{self.label} {self.pending}: dropping retry, supervisor no longer wants it')
            self.pending = None
            return
        client = self.clients[self.pending]
        if not client.service_is_ready():
            if not self._warned:
                self.node.get_logger().warn(
                    f'{self.label} service {client.srv_name} not available yet; will keep retrying')
                self._warned = True
            return
        name, self.pending = self.pending, None
        self.in_flight = name
        future = client.call_async(Trigger.Request())
        future.add_done_callback(lambda fut, n=name: self._done(n, fut))

    def _wanted(self, name):
        return self.still_wanted is None or self.still_wanted(name)

    def _done(self, name, future):
        self.in_flight = None
        try:
            res = future.result()
            problem = None if (res is not None and res.success) else \
                f"refused: {'' if res is None else res.message}"
            refused = problem is not None
        except Exception as exc:  # noqa: BLE001 - any transport error
            problem, refused = f'call failed ({exc})', False
        if problem is None:
            if self.retries > 0:
                self.node.get_logger().info(f'{self.label} {name} succeeded after {self.retries} retries')
            return
        log = self.node.get_logger()
        if self.pending is not None:      # a newer request is queued: it replaces this one
            log.warn(f'{self.label} {name} {problem}; superseded by {self.pending}')
            return
        if refused and self.still_wanted is None:
            log.warn(f'{self.label} {name} {problem}')
            return
        if self.retries >= self.max_retries:
            log.error(f'{self.label} {name} {problem}; giving up after {self.retries} retries')
            return
        if not self._wanted(name):
            log.warn(f'{self.label} {name} {problem}; not retrying (supervisor moved on)')
            return
        self.retries += 1
        self.pending = name
        self.not_before = self.node.now() + self.retry_backoff
        log.warn(f'{self.label} {name} {problem}; retry {self.retries}/{self.max_retries} '
                 f'in {self.retry_backoff:.2f} s')


class KeyboardReader:
    """Background thread reading single keys from a TTY (no Enter needed).

    The terminal is switched to non-canonical, no-echo mode with termios (like `tty.setcbreak`:
    ISIG and output processing stay on, so Ctrl-C still works and log lines still print
    correctly). The original settings are restored when the thread stops or the node exits.
    """

    def __init__(self, on_command):
        import termios
        self.termios = termios
        self.on_command = on_command
        self.fd = sys.stdin.fileno()
        self.old = termios.tcgetattr(self.fd)
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        termios = self.termios
        new = termios.tcgetattr(self.fd)
        new[3] = new[3] & ~(termios.ICANON | termios.ECHO)   # lflags: no line buffering, no echo
        new[6][termios.VMIN] = 1
        new[6][termios.VTIME] = 0
        termios.tcsetattr(self.fd, termios.TCSADRAIN, new)
        self.thread.start()

    def _run(self):
        try:
            while not self.stop_event.is_set():
                ready, _, _ = select.select([sys.stdin], [], [], 0.2)
                if not ready:
                    continue
                ch = os.read(self.fd, 1).decode(errors='ignore').lower()
                if ch in KEYS:
                    self.on_command(KEYS[ch])
        finally:
            self.restore()

    def restore(self):
        try:
            self.termios.tcsetattr(self.fd, self.termios.TCSADRAIN, self.old)
        except Exception:  # noqa: BLE001 - terminal already gone at shutdown
            pass

    def stop(self):
        self.stop_event.set()
        if self.thread.is_alive():
            self.thread.join(timeout=1.0)
        self.restore()


class CatchSupervisor(Node):
    def __init__(self):
        super().__init__('catch_supervisor')
        d = SupervisorParams()
        # Every default equals config/catch_supervisor.yaml.
        self.declare_parameter('auto_start', d.auto_start)
        self.declare_parameter('tick_rate', 50.0)                                   # starting value
        self.declare_parameter('mode_publish_rate', 2.0)                            # starting value
        self.declare_parameter('keyboard', True)
        self.declare_parameter('log_dir', '~/.ros/catcher_logs')
        self.declare_parameter('search_min_detection', d.search_min_detection)      # starting value
        self.declare_parameter('search_confirm_time', d.search_confirm_time)        # starting value
        self.declare_parameter('lost_timeout', d.lost_timeout)                      # starting value
        self.declare_parameter('lost_timeout_approach', d.lost_timeout_approach)    # starting value
        self.declare_parameter('stale_timeout', d.stale_timeout)                    # starting value
        self.declare_parameter('standoff_eps', d.standoff_eps)                      # starting value
        self.declare_parameter('clamp_timeout', d.clamp_timeout)                    # starting value
        self.declare_parameter('verify_timeout', d.verify_timeout)                  # starting value
        self.declare_parameter('brake_done_speed', d.brake_done_speed)              # starting value
        self.declare_parameter('brake_min_time', d.brake_min_time)                  # starting value
        self.declare_parameter('retreat_done_standoff', d.retreat_done_standoff)    # starting value
        self.declare_parameter('retreat_timeout', d.retreat_timeout)                # starting value
        self.declare_parameter('max_retries', d.max_retries)                        # starting value
        self.declare_parameter('fault_statuses', list(d.fault_statuses))
        self.declare_parameter('safety_reset_grace', d.safety_reset_grace)          # starting value
        self.declare_parameter('gripper_retry_backoff', 0.2)                        # starting value
        self.declare_parameter('gripper_max_retries', 5)                            # starting value
        self.declare_parameter('blind_standoff', d.blind_standoff)                  # starting value (robot.yaml)

        gp = lambda name: self.get_parameter(name).value  # noqa: E731
        params = SupervisorParams(
            auto_start=bool(gp('auto_start')),
            search_min_detection=float(gp('search_min_detection')),
            search_confirm_time=float(gp('search_confirm_time')),
            lost_timeout=float(gp('lost_timeout')),
            lost_timeout_approach=float(gp('lost_timeout_approach')),
            standoff_eps=float(gp('standoff_eps')),
            clamp_timeout=float(gp('clamp_timeout')),
            verify_timeout=float(gp('verify_timeout')),
            brake_done_speed=float(gp('brake_done_speed')),
            brake_min_time=float(gp('brake_min_time')),
            retreat_done_standoff=float(gp('retreat_done_standoff')),
            retreat_timeout=float(gp('retreat_timeout')),
            max_retries=int(gp('max_retries')),
            stale_timeout=float(gp('stale_timeout')),
            fault_statuses=tuple(str(s) for s in gp('fault_statuses')),
            safety_reset_grace=float(gp('safety_reset_grace')),
            blind_standoff=float(gp('blind_standoff')),
        )
        self.core = SupervisorCore(params)
        self.inputs = SupervisorInputs()
        self._ops_lock = threading.Lock()   # the keyboard thread appends operator commands
        self._ops = []

        # --- publishers / clients
        self.mode_pub = self.create_publisher(CatcherMode, topics.MODE, MODE_QOS)
        self.stop_pub = self.create_publisher(Empty, topics.STOP, 10)
        self.gripper = TriggerChannel(self, {
            'open': self.create_client(Trigger, topics.GRIPPER_OPEN),
            'close': self.create_client(Trigger, topics.GRIPPER_CLOSE)}, 'gripper',
            still_wanted=self.core.wants_gripper,
            retry_backoff=float(gp('gripper_retry_backoff')),
            max_retries=int(gp('gripper_max_retries')))
        # stop_reset: transport errors are retried; a refusal is not (the safety filter keeps
        # reporting 'latched' and the core returns to SAFE_STOP after safety_reset_grace).
        self.stop_reset = TriggerChannel(
            self, {'reset': self.create_client(Trigger, topics.STOP_RESET)}, 'stop_reset',
            retry_backoff=float(gp('gripper_retry_backoff')),
            max_retries=int(gp('gripper_max_retries')))

        # --- subscriptions
        self.create_subscription(RocketState, topics.ROCKET_STATE, self.on_rocket, 10)
        self.create_subscription(Readiness, topics.READINESS, self.on_readiness, 10)
        self.create_subscription(GripperReference, topics.REFERENCE, self.on_reference, 10)
        self.create_subscription(String, topics.GRIPPER_STATE, self.on_gripper, 10)
        self.create_subscription(String, topics.SAFETY_STATUS, self.on_safety, 10)
        self.create_subscription(String, OPERATOR, self.on_operator, 10)

        # --- transition log
        self._csv_file = None
        self._csv = None
        self._open_log(os.path.expanduser(str(gp('log_dir'))))

        # --- operator keyboard
        self.keyboard = None
        print(KEY_HELP, flush=True)
        if gp('keyboard') and sys.stdin is not None and sys.stdin.isatty():
            try:
                self.keyboard = KeyboardReader(self.add_operator_command)
                self.keyboard.start()
            except Exception as exc:  # noqa: BLE001 - no usable terminal: topic still works
                self.get_logger().warn(f'keyboard input disabled ({exc}); use {OPERATOR}')
                self.keyboard = None
        else:
            self.get_logger().info(f'stdin is not a TTY: send operator commands on {OPERATOR}')

        self.create_timer(1.0 / float(gp('tick_rate')), self.tick)
        self.create_timer(1.0 / float(gp('mode_publish_rate')), self.publish_mode)

    # ------------------------------------------------------------------ helpers
    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def add_operator_command(self, cmd):
        with self._ops_lock:
            self._ops.append(cmd)

    def _open_log(self, log_dir):
        try:
            os.makedirs(log_dir, exist_ok=True)
            name = datetime.datetime.now().strftime('catch_log_%Y%m%d_%H%M%S.csv')
            path = os.path.join(log_dir, name)
            self._csv_file = open(path, 'a', newline='')
            self._csv = csv.writer(self._csv_file)
            self._csv.writerow(['wall_time', 'ros_time', 'from', 'to', 'reason', 'retry_count'])
            self._csv_file.flush()
            self.get_logger().info(f'transition log: {path}')
        except OSError as exc:
            self.get_logger().warn(f'cannot open transition log in {log_dir}: {exc}')

    # ------------------------------------------------------------------ subscriptions
    def on_rocket(self, msg):
        i = self.inputs
        i.rocket_rx = self.now()
        i.rocket_valid = bool(msg.valid)
        i.rocket_measurement_age = float(msg.measurement_age)
        i.rocket_detection_rate = float(msg.detection_rate)

    def on_readiness(self, msg):
        i = self.inputs
        i.readiness_rx = self.now()
        i.ready = bool(msg.ready)
        i.abort = bool(msg.abort)

    def on_reference(self, msg):
        i = self.inputs
        i.reference_rx = self.now()
        i.reference_mode = msg.mode
        i.standoff = float(msg.standoff)
        p, v, w = msg.pose.position, msg.twist_ff.linear, msg.twist_ff.angular
        i.reference_position = (p.x, p.y, p.z)
        i.reference_v_ff = (v.x, v.y, v.z)
        i.reference_w_ff = (w.x, w.y, w.z)

    def on_gripper(self, msg):
        self.inputs.gripper_rx = self.now()
        self.inputs.gripper_state = msg.data.strip()

    def on_safety(self, msg):
        self.inputs.safety_rx = self.now()
        self.inputs.safety_status = msg.data.strip()

    def on_operator(self, msg):
        self.add_operator_command(msg.data.strip().lower())

    # ------------------------------------------------------------------ timers
    def tick(self):
        with self._ops_lock:
            ops, self._ops = self._ops, []
        self.inputs.operator = ops
        actions = self.core.step(self.now(), self.inputs)
        self.inputs.operator = []
        for action in actions:
            self.execute(action)
        self.gripper.poll()
        self.stop_reset.poll()

    def execute(self, action):
        kind = action[0]
        if kind == 'transition':
            _, src, dst, reason = action
            self.get_logger().info(
                f'{src or "-"} -> {dst}: {reason} (retry_count {self.core.retry_count})')
            self._log_row(src, dst, reason)
            self.publish_mode()
        elif kind == 'gripper':
            self.gripper.request(action[1])
        elif kind == 'stop':
            self.stop_pub.publish(Empty())
            self.get_logger().warn('SAFE_STOP: published stop to the safety filter')
        elif kind == 'stop_reset':
            self.stop_reset.request('reset')
        elif kind == 'info':
            self.get_logger().info(action[1])

    def _log_row(self, src, dst, reason):
        if self._csv is None:
            return
        wall = datetime.datetime.now().isoformat(timespec='milliseconds')
        self._csv.writerow([wall, f'{self.now():.3f}', src, dst, reason, self.core.retry_count])
        self._csv_file.flush()

    def publish_mode(self):
        msg = CatcherMode()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = topics.BASE_FRAME
        msg.state = self.core.state
        msg.retry_count = int(self.core.retry_count)
        msg.entered = sec_to_stamp(self.core.entered)
        self.mode_pub.publish(msg)

    def shutdown(self):
        if self.keyboard is not None:
            self.keyboard.stop()
        if self._csv_file is not None:
            self._csv_file.close()
            self._csv_file = None
            self._csv = None
        self.get_logger().info(f'final {self.core.stats_text()}')


def main(args=None):
    rclpy.init(args=args)
    node = CatchSupervisor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
