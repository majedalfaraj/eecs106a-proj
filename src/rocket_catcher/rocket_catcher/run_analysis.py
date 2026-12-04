"""Measure the delays of a recorded run (lab, 2026-12-04: latency and the swing were guessed until now).

Record while `main` runs (any state; a few gentle swings and some tracking):
    ros2 bag record -o catch_run /rocket_pose /catcher/goal /catcher/tcp /catcher/state
Then:
    ros2 run rocket_catcher analyze_run catch_run

It prints
  * detection delay: /rocket_pose camera stamp -> time the recorder got it. main already uses the camera
    stamp (--stamp camera), so this delay is compensated; it is shown to check perception keeps up;
  * arm lag: how far /catcher/tcp (where the jaws are) trails /catcher/goal (where main wanted them), found
    as the time shift that lines the two paths up best. --latency should be about this value: it makes main
    aim that far ahead of the rocket;
  * swing: line length fitted by the swing model on 1.5 s windows of /rocket_pose (median), for
    --swing_length if the fit is steady.

The numeric parts are plain functions (tested without ROS); only main() reads the bag (rosbag2_py).
"""
import sys

import numpy as np

from .estimator import EstimatorParams, fit_swing


def delay_stats(stamps, arrivals):
    """Mean / median / 90th percentile of arrival - stamp (s)."""
    d = np.asarray(arrivals, dtype=float) - np.asarray(stamps, dtype=float)
    if d.size == 0:
        return None
    return dict(mean=float(d.mean()), median=float(np.median(d)), p90=float(np.percentile(d, 90)), n=int(d.size))


def estimate_lag(t_ref, p_ref, t_act, p_act, max_lag=0.6, step=0.005):
    """Shift s (0..max_lag) minimising the RMS of p_act(t) - p_ref(t - s): how late the actual path follows
    the reference. Returns dict(lag, rms_at_lag, rms_at_zero) or None without overlap."""
    t_ref, t_act = np.asarray(t_ref, float), np.asarray(t_act, float)
    p_ref, p_act = np.asarray(p_ref, float), np.asarray(p_act, float)
    if len(t_ref) < 5 or len(t_act) < 5:
        return None

    def rms(s):
        tq = t_act - s
        m = (tq >= t_ref[0]) & (tq <= t_ref[-1])
        if m.sum() < 5:
            return np.inf
        ref = np.column_stack([np.interp(tq[m], t_ref, p_ref[:, k]) for k in range(3)])
        return float(np.sqrt(((p_act[m] - ref) ** 2).sum(axis=1).mean()))

    shifts = np.arange(0.0, max_lag + 1e-9, step)
    errs = np.array([rms(s) for s in shifts])
    if not np.isfinite(errs).any():
        return None
    k = int(np.argmin(errs))
    return dict(lag=float(shifts[k]), rms_at_lag=float(errs[k]), rms_at_zero=float(errs[0]))


def swing_lengths(times, positions, window=1.5, stride=0.25, min_amplitude=0.02, params=None):
    """Line lengths (m) fitted on sliding windows where the rocket actually swings."""
    p = params or EstimatorParams(swing_window=window)
    t = np.asarray(times, float)
    P = np.asarray(positions, float)
    out = []
    if len(t) == 0:
        return out
    start = t[0]
    while start + window <= t[-1]:
        m = (t >= start) & (t <= start + window)
        fit = fit_swing(t[m], P[m], p)
        if fit is not None and np.linalg.norm(fit.coef[2:]) > min_amplitude:
            out.append(p.gravity / fit.omega ** 2)
        start += stride
    return out


def _stamp(msg):
    return msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec


def read_bag(path):
    """{topic: [(t_recorded, msg), ...]} for the topics analyze_run uses."""
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=path, storage_id='sqlite3'),
                rosbag2_py.ConverterOptions('cdr', 'cdr'))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    wanted = {'/rocket_pose', '/catcher/goal', '/catcher/tcp'}
    out = {k: [] for k in wanted}
    while reader.has_next():
        topic, data, t_ns = reader.read_next()
        if topic in wanted:
            out[topic].append((t_ns * 1e-9, deserialize_message(data, get_message(types[topic]))))
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print(__doc__)
        return 1
    bag = read_bag(argv[0])
    rp = bag['/rocket_pose']
    print(f'{len(rp)} /rocket_pose, {len(bag["/catcher/goal"])} /catcher/goal, {len(bag["/catcher/tcp"])} /catcher/tcp')

    d = delay_stats([_stamp(m) for _, m in rp], [t for t, _ in rp])
    if d:
        print(f'Detection delay (camera -> recorder): mean {d["mean"]:.3f} s, median {d["median"]:.3f} s, '
              f'90% {d["p90"]:.3f} s  (already compensated by --stamp camera)')

    def poses(rows):
        return (np.array([_stamp(m) for _, m in rows]),
                np.array([[m.pose.position.x, m.pose.position.y, m.pose.position.z] for _, m in rows]))

    if bag['/catcher/goal'] and bag['/catcher/tcp']:
        lag = estimate_lag(*poses(bag['/catcher/goal']), *poses(bag['/catcher/tcp']))
        if lag:
            print(f'Arm lag behind the target: {lag["lag"]:.3f} s (path error {100 * lag["rms_at_zero"]:.1f} cm '
                  f'unshifted, {100 * lag["rms_at_lag"]:.1f} cm shifted)')
            print(f'  -> try --latency {lag["lag"]:.2f}')
    else:
        print('No /catcher/goal + /catcher/tcp: was main running during the recording?')

    if rp:
        t = np.array([_stamp(m) for _, m in rp])
        P = np.array([[m.point.x, m.point.y, m.point.z] for _, m in rp])
        Ls = swing_lengths(t, P)
        if Ls:
            print(f'Swing: line length median {np.median(Ls):.2f} m over {len(Ls)} windows '
                  f'(spread {np.percentile(Ls, 25):.2f}-{np.percentile(Ls, 75):.2f} m)')
            print(f'  -> if the spread is small, try --swing_length {np.median(Ls):.2f}')
        else:
            print('Swing: no clear swing found (rocket still, or the fit was poor)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
