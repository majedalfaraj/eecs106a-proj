"""Let the recorded data choose the motion model (review 2, point 5), and check the feedforward lag.

Record while `main` runs (TRACK is enough; a few approaches is better):
    ros2 bag record -o v5_run /catcher/grasp_point /catcher/debug /catcher/goal /catcher/tcp /catcher/state
Then:
    ros2 run rocket_catcher score_predictors v5_run

It prints
  * for each motion model (cv, pendulum with the config noise, pendulum quieter / noisier): the error of a
    prediction made at every wrist point, h = 0.3 / 0.4 / 0.5 s ahead (the blind end of a move-in), against
    the wrist point actually measured then: mean and 95th percentile in x, y, plus the tracker's own sigma
    for the same prediction (sigma much smaller than the error = the model is overconfident: raise
    accel_noise / pivot_speed; much larger = it is cautious and the close check will skip too often).
    The model with the smaller 95th percentile at 0.4 s wins; set motion_model and the noise in catcher.yaml.
  * the line length fitted from the swing (set line_length to it if the spread is small);
  * feedforward lag: how far the arm's measured velocity trails the commanded feedforward (fields ff*, tv*
    of /catcher/debug) and the position lag (/catcher/tcp behind /catcher/goal);
  * the tripod's x, y disagreement with the wrist estimate while hovering (offset and its scatter).
The measured points carry ~1.5 cm of camera noise, so errors under ~2 cm are at the noise floor.
"""
import sys

import numpy as np

from .catcher_core import DEBUG_FIELDS
from .kf_tracker import GraspTracker, TrackerParams
from .run_analysis import estimate_lag, swing_lengths

HORIZONS = (0.3, 0.4, 0.5)


def score_model(times, points, params, horizons=HORIZONS, warmup=1.0, match=0.02):
    """{h: dict(mean, p95, sigma, n)} of |x, y prediction error| for one tracker configuration."""
    times = np.asarray(times, dtype=float)
    points = np.asarray(points, dtype=float)
    tr = GraspTracker(params)
    preds = {h: [] for h in horizons}
    for t, p in zip(times, points):
        tr.add_wrist(t, p)
        if t - times[0] < warmup:
            continue
        for h in horizons:
            s = tr.state(t + h)
            preds[h].append((t + h, s.p[:2].copy(), float(np.sqrt(0.5 * (s.P[0, 0] + s.P[1, 1])))))
    out = {}
    for h, rows in preds.items():
        errs, sig = [], []
        for t_target, p_pred, sigma in rows:
            k = int(np.searchsorted(times, t_target))
            best = None
            for j in (k - 1, k):
                if 0 <= j < len(times) and abs(times[j] - t_target) <= match:
                    if best is None or abs(times[j] - t_target) < abs(times[best] - t_target):
                        best = j
            if best is not None:
                errs.append(np.linalg.norm(points[best, :2] - p_pred))
                sig.append(sigma)
        if errs:
            out[h] = dict(mean=float(np.mean(errs)), p95=float(np.percentile(errs, 95)),
                      sigma=float(np.mean(sig)), n=len(errs))
    return out


def model_variants(base=None):
    b = base or TrackerParams()
    kw = {k: getattr(b, k) for k in ('swing_amplitude', 'line_length', 'sigma_wrist', 'tau')}
    return {
        'cv': TrackerParams(motion_model='cv', **kw),
        f'pendulum (accel {b.accel_noise}, pivot {b.pivot_speed})':
            TrackerParams(motion_model='pendulum', accel_noise=b.accel_noise, pivot_speed=b.pivot_speed, **kw),
        'pendulum quieter (x0.5)': TrackerParams(motion_model='pendulum', accel_noise=0.5 * b.accel_noise,
                                                 pivot_speed=0.5 * b.pivot_speed, **kw),
        'pendulum noisier (x2)': TrackerParams(motion_model='pendulum', accel_noise=2 * b.accel_noise,
                                               pivot_speed=2 * b.pivot_speed, **kw),
    }


def debug_columns(rows):
    """/catcher/debug rows (lists) -> {field: array}."""
    A = np.array([r for r in rows if len(r) == len(DEBUG_FIELDS)], dtype=float)
    if A.size == 0:
        return {}
    return {name: A[:, i] for i, name in enumerate(DEBUG_FIELDS)}


def read_bag(path, topics):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=path, storage_id='sqlite3'), rosbag2_py.ConverterOptions('cdr', 'cdr'))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    out = {k: [] for k in topics}
    while reader.has_next():
        topic, data, t_ns = reader.read_next()
        if topic in out:
            out[topic].append((t_ns * 1e-9, deserialize_message(data, get_message(types[topic]))))
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print(__doc__)
        return 1
    bag = read_bag(argv[0], ('/catcher/grasp_point', '/catcher/debug', '/catcher/goal', '/catcher/tcp'))
    gp = bag['/catcher/grasp_point']
    if len(gp) < 60:
        print(f'Only {len(gp)} /catcher/grasp_point messages: record longer (main must be running)')
        return 1
    t = np.array([m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec for _, m in gp])
    P = np.array([[m.point.x, m.point.y, m.point.z] for _, m in gp])
    order = np.argsort(t)
    t, P = t[order], P[order]
    print(f'{len(t)} wrist grasp points over {t[-1] - t[0]:.1f} s')
    print('Prediction error in x, y (cm): mean / 95th percentile / tracker sigma')
    for name, params in model_variants().items():
        res = score_model(t, P, params)
        cells = '   '.join(f'h {h:.1f}s: {100 * r["mean"]:.1f} / {100 * r["p95"]:.1f} / {100 * r["sigma"]:.1f}'
                           for h, r in res.items())
        print(f'  {name:32s} {cells}')
    Ls = swing_lengths(t, P)
    if Ls:
        print(f'Line length from the swing: median {np.median(Ls):.2f} m (spread {np.percentile(Ls, 25):.2f}-'
              f'{np.percentile(Ls, 75):.2f} m) -> line_length in catcher.yaml if the spread is small')
    cols = debug_columns([list(m.data) for _, m in bag['/catcher/debug']])
    if cols:
        tt = cols['t']
        ff = np.column_stack([cols['ffx'], cols['ffy'], cols['ffz']])
        tv = np.column_stack([cols['tvx'], cols['tvy'], cols['tvz']])
        m = np.all(np.isfinite(ff), axis=1) & np.all(np.isfinite(tv), axis=1)
        lag = estimate_lag(tt[m], ff[m], tt[m], tv[m])
        if lag:
            print(f'Feedforward lag: arm velocity trails the commanded feedforward by {lag["lag"]:.3f} s '
                  f'(velocity error {lag["rms_at_zero"]:.3f} m/s unshifted, {lag["rms_at_lag"]:.3f} shifted)')
        track = cols['state'] == 1.0          # TRACK
        dxy = np.column_stack([cols['trip_dx'], cols['trip_dy']])[track]
        dxy = dxy[np.all(np.isfinite(dxy), axis=1)]
        if len(dxy) > 10:
            print(f'Tripod vs wrist while hovering: offset ({100 * dxy[:, 0].mean():+.1f}, {100 * dxy[:, 1].mean():+.1f}) '
                  f'cm, scatter {100 * dxy.std(axis=0).mean():.1f} cm over {len(dxy)} ticks')
    if bag['/catcher/goal'] and bag['/catcher/tcp']:
        def poses(rows):
            return (np.array([r.header.stamp.sec + 1e-9 * r.header.stamp.nanosec for _, r in rows]),
                    np.array([[r.pose.position.x, r.pose.position.y, r.pose.position.z] for _, r in rows]))
        lag = estimate_lag(*poses(bag['/catcher/goal']), *poses(bag['/catcher/tcp']))
        if lag:
            print(f'Position lag: jaws trail the reference by {lag["lag"]:.3f} s ({100 * lag["rms_at_zero"]:.1f} cm '
                  f'unshifted)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
