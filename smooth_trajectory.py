import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation

from helpers import filter_tra, velocity_modulator_pose


ROOT = Path(__file__).resolve().parent


def plan_trapezoidal(tra, t1, v_max, dt):
    if tra.ndim != 2 or not len(tra) or tra.shape[1] != 7 or not np.isfinite(tra).all():
        raise ValueError("Expected seven finite values per pose: x y z qx qy qz qw")
    poses = tra.astype(float, copy=True)
    quat = poses[:, 3:]
    norms = np.linalg.norm(quat, axis=1)
    if np.any(norms == 0):
        raise ValueError("A zero quaternion cannot represent an orientation")
    quat /= norms[:, None]

    # Keep equivalent quaternions in the same hemisphere along the path.
    align_quaternions(quat)
    poses = poses[np.r_[True, np.any(poses[1:] != poses[:-1], axis=1)]]
    if len(poses) == 1:
        return np.zeros(1), poses

    planner = velocity_modulator_pose(t1=t1, v_M=v_max)
    sampled = planner.get_modulated_trajectory(poses, sampling_period=dt)
    # The helper samples [0, te). Add the exact final pose at te.
    times = np.r_[np.arange(len(sampled)) * dt, planner.te]
    result = np.vstack((sampled, poses[-1]))
    align_quaternions(result[:, 3:])
    return times, result


def align_quaternions(quat):
    dots = np.sum(quat[1:] * quat[:-1], axis=1)
    quat[1:] *= np.cumprod(np.where(dots < 0, -1, 1))[:, None]


def filter_positions(planned, lambda1, lambda2):
    filtered = planned.copy()
    origin = planned[0, :3]
    filtered[:, :3] = origin + filter_tra(planned[:, :3] - origin, lambda1, lambda2)
    return filtered


def plan(tra, t1, v_max, dt, lambda1=1.0, lambda2=2.0):
    times, planned = plan_trapezoidal(tra, t1, v_max, dt)
    return times, filter_positions(planned, lambda1, lambda2)


def pose_velocities(times, poses):
    dt = np.diff(times)
    midpoints = times[:-1] + dt / 2
    linear = np.diff(poses[:, :3], axis=0) / dt[:, None]
    angular = np.empty((len(dt), 3))
    if dt.size:
        # Left relative rotation expresses the rotation vector in the world frame.
        rotations = Rotation.from_quat(poses[:, 3:])
        delta = rotations[1:] * rotations[:-1].inv()
        angular = delta.as_rotvec() / dt[:, None]

    return midpoints, linear, angular


def plot_trajectory(times, planned, filtered, raw_times, raw):
    raw_midpoints, raw_linear, raw_angular = pose_velocities(raw_times, raw)
    midpoints, linear, angular = pose_velocities(times, planned)
    positions = planned[:, :3]
    filtered_velocity = np.diff(filtered[:, :3], axis=0) / np.diff(times)[:, None]
    fig = plt.figure(figsize=(17, 11), constrained_layout=True)
    grid = fig.add_gridspec(4, 4, width_ratios=[1, 1, 1, 1.4])
    rows = (
        (raw_midpoints, raw_linear, midpoints, linear, ("vx (m/s)", "vy (m/s)", "vz (m/s)")),
        (raw_midpoints, raw_angular, midpoints, angular, ("ωx (rad/s)", "ωy (rad/s)", "ωz (rad/s)")),
        (times, positions, times, filtered[:, :3], ("x (m)", "y (m)", "z (m)")),
        (midpoints, linear, midpoints, filtered_velocity, ("vx (m/s)", "vy (m/s)", "vz (m/s)")),
    )
    for row, (before_times, before, after_times, after, labels) in enumerate(rows):
        before_label, after_label = ("Original", "Trapezoidal") if row < 2 else ("Trapezoidal", "Filtered")
        for col, label in enumerate(labels):
            ax = fig.add_subplot(grid[row, col])
            ax.plot(before_times, before[:, col], "b--", linewidth=1.3, label=before_label)
            ax.plot(after_times, after[:, col], "r-", linewidth=0.9, label=after_label)
            ax.legend(fontsize="small")
            ax.set(xlabel="Elapsed time (s)", ylabel=label)
            ax.grid(alpha=0.25)

    ax = fig.add_subplot(grid[:, 3], projection="3d")
    indices = np.linspace(0, len(times) - 1, min(12, len(times)), dtype=int)
    frames = Rotation.from_quat(planned[indices, 3:]).as_matrix()
    span = np.ptp(positions, axis=0).max()
    length = 0.06 * span if span > 0 else 0.01
    paths = ((positions, "Trapezoidal", "b", "--"),
             (filtered[:, :3], "Filtered", "r", "-"))
    for path, label, color, style in paths:
        ax.plot(*path.T, color=color, linestyle=style, linewidth=1.2, label=label)
        origins = path[indices]
        for i, axis_color in enumerate(("tab:red", "tab:green", "tab:blue")):
            directions = frames[:, :, i]
            ax.quiver(*origins.T, *directions.T, length=length, color=axis_color,
                      linestyles=style, linewidths=0.8)
            ax.auto_scale_xyz(*(origins + length * directions).T, had_data=True)
    ax.legend(fontsize="small")
    ax.set(xlabel="x (m)", ylabel="y (m)", zlabel="z (m)", title="Path and pose frames")
    ax.set_box_aspect([np.ptp(limits) for limits in (ax.get_xlim(), ax.get_ylim(), ax.get_zlim())])
    return fig


def main():
    parser = argparse.ArgumentParser(description="Apply the SE3 trapezoidal velocity planner.")
    parser.add_argument("filename", help="Trajectory filename in original_tras, e.g. tra1.txt")
    parser.add_argument("--t1", type=float, default=1.0, help="Acceleration time in seconds")
    parser.add_argument("--v-max", type=float, default=0.1, help="Peak weighted path speed")
    parser.add_argument("--dt", type=float, default=0.01, help="Sampling period in seconds")
    parser.add_argument("--lambda1", type=float, default=1.0, help="First-difference position weight")
    parser.add_argument("--lambda2", type=float, default=2.0, help="Second-difference position weight")
    parser.add_argument("--show", action="store_true", help="Also display the saved figure")
    args = parser.parse_args()
    if not all(np.isfinite(v) and v > 0 for v in (args.t1, args.v_max, args.dt)):
        parser.error("--t1, --v-max and --dt must be finite and positive")

    filename = Path(args.filename)
    if filename.name != args.filename or filename.suffix.lower() != ".txt":
        parser.error("Provide a .txt filename in original_tras, e.g. tra1.txt")
    path = ROOT / "original_tras" / filename
    try:
        data = np.loadtxt(path, ndmin=2)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if data.shape[1] != 8:
        parser.error(f"{filename} must have 8 columns: t_s x y z qx qy qz qw")
    raw_times, tra = data[:, 0], data[:, 1:]
    if not np.isfinite(raw_times).all() or np.any(np.diff(raw_times) <= 0):
        parser.error("The first column must contain finite, strictly increasing times in seconds")
    raw_times = raw_times - raw_times[0]
    times, planned = plan_trapezoidal(tra, args.t1, args.v_max, args.dt)
    filtered = filter_positions(planned, args.lambda1, args.lambda2)
    output = ROOT / "smooth_tras" / (filename.stem + "_smooth.txt")
    output.parent.mkdir(exist_ok=True)
    np.savetxt(output, np.column_stack((times, filtered)), fmt="%.17g")
    fig = plot_trajectory(times, planned, filtered, raw_times, tra)
    fig.savefig(output.with_suffix(".png"), dpi=150)
    print(f"{len(filtered)} poses, duration {times[-1]:.6f} s, saved to {output}")
    if args.show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
