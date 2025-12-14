# sim/online_viewer_infer.py
from __future__ import annotations
import argparse
import os
import sys
import time
from collections import deque
from typing import Deque

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

if __package__ is None or __package__ == "":
    this_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.dirname(this_dir)
    if root_dir not in sys.path:
        sys.path.insert(0, root_dir)

from sac.configuration_sac import SACConfig  # noqa: E402
from sac.trainer import SACAgent            # noqa: E402
from sim.ukf_sim_env import SimUKFEnvironment  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="sac_ukf_sim.pt")
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--steps_per_frame", type=int, default=2)
    ap.add_argument("--points", type=int, default=1200)
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--reset_on_done", action="store_true")

    # 新增：终端打印控制
    ap.add_argument("--print_every", type=int, default=10, help="print every N env steps (0=off)")
    ap.add_argument("--flush", action="store_true", help="flush stdout every print (useful on some terminals)")
    args = ap.parse_args()

    env = SimUKFEnvironment(window_size=50, update_interval=0.5, dt=0.02, seed=args.seed)

    cfg = SACConfig(
        state_dim=18,
        action_dim=19,
        action_low=-2.0,
        action_high=2.0,
        device=args.device,
        seed=args.seed,
    )
    agent = SACAgent(cfg)
    agent.load(args.model)

    s = env.reset()

    max_points = int(args.points)
    true_x: Deque[float] = deque(maxlen=max_points)
    true_y: Deque[float] = deque(maxlen=max_points)
    meas_x: Deque[float] = deque(maxlen=max_points)
    meas_y: Deque[float] = deque(maxlen=max_points)

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.set_title("Online Inference Viewer (SAC policy)")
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

    paused = False

    def on_key(event):
        nonlocal paused, s
        if event.key == " ":
            paused = not paused
            print(f"[viewer] paused={paused}", flush=args.flush)
        elif event.key in ("r", "R"):
            s = env.reset()
            print("[viewer] reset env", flush=args.flush)
        elif event.key == "escape":
            print("[viewer] exit", flush=args.flush)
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

    step_counter = 0
    t0 = time.time()
    last_print_step = 0
    last_info = {}

    def maybe_print(info: dict):
        nonlocal last_print_step
        if args.print_every <= 0:
            return
        if step_counter - last_print_step < args.print_every:
            return

        last_print_step = step_counter
        fps = step_counter / max(1e-6, (time.time() - t0))

        is_static = int(info.get("is_static", 0.0) > 0.5)
        pos_err = float(info.get("mean_pos_err", 0.0))
        thr = float(info.get("pos_thr", 0.0))
        success = int(info.get("success", False))
        qmult = float(info.get("quality_mult", 0.0))
        params = info.get("applied_params", {}) or {}

        # 打印关键信息（你也可以自行加更多参数）
        print(
            f"[step {step_counter:06d}] fps={fps:5.1f} "
            f"static={is_static} pos_err={pos_err:.5f} thr={thr:.3f} "
            f"qmult={qmult:.3f} success={success} "
            f"lambda={params.get('lambda', 0.0):.3f} alpha={params.get('alpha', 0.0):.6f}",
            flush=args.flush,
        )

    def update(_):
        nonlocal s, step_counter, last_info

        if paused:
            info_text.set_text("[Paused] Space=resume  R=reset  Esc=quit")
            return line_true, line_meas, info_text

        info = {}
        for _ in range(max(1, args.steps_per_frame)):
            step_counter += 1
            a = agent.act(s, deterministic=args.deterministic).astype(np.float32)
            ns, r, done, info = env.step(a)
            s = ns

            if done and args.reset_on_done:
                print("[env] done -> reset", flush=args.flush)
                s = env.reset()

            last_info = info
            maybe_print(info)

        # 从 env 的窗口buffer拿轨迹（需要你用的 env 是我之前改过的那版）
        if hasattr(env, "true_pose_buffer") and hasattr(env, "meas_pose_buffer"):
            true_x.clear(); true_y.clear(); meas_x.clear(); meas_y.clear()
            for p in list(env.true_pose_buffer):
                true_x.append(p.x); true_y.append(p.y)
            for p in list(env.meas_pose_buffer):
                meas_x.append(p.x); meas_y.append(p.y)

        line_true.set_data(list(true_x), list(true_y))
        line_meas.set_data(list(meas_x), list(meas_y))
        autoscale()

        fps = step_counter / max(1e-6, (time.time() - t0))
        is_static = int(last_info.get("is_static", 0.0) > 0.5)
        pos_err = float(last_info.get("mean_pos_err", 0.0))
        thr = float(last_info.get("pos_thr", 0.0))
        success = int(last_info.get("success", False))
        qmult = float(last_info.get("quality_mult", 0.0))

        info_text.set_text(
            f"step={step_counter}  sim_fps={fps:.1f}\n"
            f"static={is_static}  pos_err={pos_err:.5f}  thr={thr:.3f}\n"
            f"qmult={qmult:.3f}  success={success}\n"
            f"[Space]=pause  [R]=reset  [Esc]=quit"
        )

        return line_true, line_meas, info_text

    anim = FuncAnimation(fig, update, interval=int(1000 / max(1, args.fps)), blit=False)
    plt.show()


if __name__ == "__main__":
    main()
