# sim/realtime_viewer.py  (可选同步更新：演示“增量 Δ”动作如何让参数逐步变化)
from __future__ import annotations

import argparse
import math
import os
import sys
from collections import deque
from typing import Deque, Dict

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

if __package__ is None or __package__ == "":
    this_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.dirname(this_dir)
    if root_dir not in sys.path:
        sys.path.insert(0, root_dir)

from sim.ukf_sim_env import SimPoseGenerator, Pose  # noqa: E402


def init_base_params() -> Dict[str, float]:
    base_P = [0.15, 0.15, 1.0, math.pi, 1.0, 1.0]
    base_Q = [0.01, 0.01, 0.04, 0.01, 0.01, 0.1]
    base_R = [0.0004, 0.0004, 0.0003]
    return {
        **{f"P{i}": float(v) for i, v in enumerate(base_P)},
        **{f"Q{i}": float(v) for i, v in enumerate(base_Q)},
        **{f"R{i}": float(v) for i, v in enumerate(base_R)},
        "lambda": 2.0,
        "alpha": 0.001,
        "beta": 2.0,
        "adapt_gain": 0.1,
    }


def clip_params(p: Dict[str, float]) -> Dict[str, float]:
    out = dict(p)
    for i in range(6):
        out[f"P{i}"] = float(np.clip(out[f"P{i}"], 1e-3, 10.0))
        out[f"Q{i}"] = float(np.clip(out[f"Q{i}"], 1e-6, 1.0))
    for i in range(3):
        out[f"R{i}"] = float(np.clip(out[f"R{i}"], 1e-6, 0.1))
    out["lambda"] = float(np.clip(out["lambda"], 0.1, 10.0))
    out["alpha"] = float(np.clip(out["alpha"], 1e-4, 1.0))
    out["beta"] = float(np.clip(out["beta"], 0.0, 4.0))
    out["adapt_gain"] = float(np.clip(out["adapt_gain"], 0.01, 0.5))
    return out


def apply_delta(params: Dict[str, float], action: np.ndarray) -> Dict[str, float]:
    a = np.asarray(action, dtype=np.float64)
    a = np.clip(a, -2.0, 2.0)

    delta_scale_P = 0.12
    delta_scale_Q = 0.16
    delta_scale_R = 0.12
    delta_lambda = 0.15
    delta_beta = 0.10
    delta_adapt = 0.015
    delta_alpha_log = 0.08

    p = dict(params)
    idx = 0
    for i in range(6):
        p[f"P{i}"] *= float(math.exp(delta_scale_P * a[idx])); idx += 1
    for i in range(6):
        p[f"Q{i}"] *= float(math.exp(delta_scale_Q * a[idx])); idx += 1
    for i in range(3):
        p[f"R{i}"] *= float(math.exp(delta_scale_R * a[idx])); idx += 1

    p["lambda"] = float(p["lambda"] + delta_lambda * a[idx]); idx += 1
    p["alpha"] = float(p["alpha"] * math.exp(delta_alpha_log * a[idx])); idx += 1
    p["beta"] = float(p["beta"] + delta_beta * a[idx]); idx += 1
    p["adapt_gain"] = float(p["adapt_gain"] + delta_adapt * a[idx])

    return clip_params(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dt", type=float, default=0.02)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--points", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    sim = SimPoseGenerator(dt=args.dt, seed=args.seed)

    max_points = int(args.points)
    true_x: Deque[float] = deque(maxlen=max_points)
    true_y: Deque[float] = deque(maxlen=max_points)
    meas_x: Deque[float] = deque(maxlen=max_points)
    meas_y: Deque[float] = deque(maxlen=max_points)

    paused = False
    needs_reset = False

    params = init_base_params()

    def reset_all():
        nonlocal params
        sim.reset()
        true_x.clear(); true_y.clear()
        meas_x.clear(); meas_y.clear()
        params = init_base_params()

    reset_all()

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.set_title("Realtime Viewer (Δ-params)  True vs UKF Output")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(True)
    ax.axis("equal")
    (line_true,) = ax.plot([], [], label="true trajectory")
    (line_meas,) = ax.plot([], [], label="ukf output")
    ax.legend(loc="lower left")

    info_text = ax.text(
        0.99, 0.99, "", transform=ax.transAxes,
        ha="right", va="top",
        bbox=dict(boxstyle="round", alpha=0.2),
        fontsize=10,
    )

    def on_key(event):
        nonlocal paused, needs_reset
        if event.key == " ":
            paused = not paused
        elif event.key in ("r", "R"):
            needs_reset = True
        elif event.key == "escape":
            plt.close(fig)

    fig.canvas.mpl_connect("key_press_event", on_key)

    def autoscale():
        if len(true_x) < 5:
            return
        xs = np.array(list(true_x) + list(meas_x), dtype=np.float64)
        ys = np.array(list(true_y) + list(meas_y), dtype=np.float64)
        xmin, xmax = float(xs.min()), float(xs.max())
        ymin, ymax = float(ys.min()), float(ys.max())
        pad = 0.1 * max(1e-6, max(xmax - xmin, ymax - ymin))
        ax.set_xlim(xmin - pad, xmax + pad)
        ax.set_ylim(ymin - pad, ymax + pad)

    steps_per_frame = max(1, int((1.0 / args.fps) / args.dt))

    def update(_):
        nonlocal params, needs_reset, paused

        if needs_reset:
            reset_all()
            needs_reset = False

        if paused:
            info_text.set_text("[Paused] Space=resume, R=reset, Esc=quit")
            return line_true, line_meas, info_text

        # 随机Δ动作演示（你把这里替换成 SAC 输出即可）
        action = rng.uniform(-2.0, 2.0, size=(19,))
        params = apply_delta(params, action)

        last_true: Pose | None = None
        last_meas: Pose | None = None
        pos_err = 0.0

        for _ in range(steps_per_frame):
            tp = sim.step_true()
            mp = sim.measure(tp, params)
            true_x.append(tp.x); true_y.append(tp.y)
            meas_x.append(mp.x); meas_y.append(mp.y)
            last_true, last_meas = tp, mp
            dx = mp.x - tp.x
            dy = mp.y - tp.y
            pos_err = math.sqrt(dx * dx + dy * dy)

        line_true.set_data(list(true_x), list(true_y))
        line_meas.set_data(list(meas_x), list(meas_y))
        autoscale()

        if last_true and last_meas:
            thr = 0.005 if sim.is_static_segment else 0.02
            mult = sim._param_quality(params)
            info_text.set_text(
                f"t={last_true.t:.2f}s  static={int(sim.is_static_segment)}\n"
                f"pos_err={pos_err:.5f}  thr={thr:.3f}\n"
                f"quality_mult={mult:.3f}\n"
                f"lambda={params['lambda']:.3f} alpha={params['alpha']:.6f}\n"
                f"beta={params['beta']:.3f} adapt={params['adapt_gain']:.3f}\n"
                f"[Space]=pause  [R]=reset  [Esc]=quit"
            )

        return line_true, line_meas, info_text

    anim = FuncAnimation(fig, update, interval=int(1000 / max(1, args.fps)), blit=False)
    plt.show()


if __name__ == "__main__":
    main()
