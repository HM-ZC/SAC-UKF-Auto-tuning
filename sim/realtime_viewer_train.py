# sim/realtime_viewer_train.py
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

# 允许 python -m sim.realtime_viewer_train 或 python sim/realtime_viewer_train.py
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
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--fps", type=int, default=20, help="viewer fps")
    ap.add_argument("--points", type=int, default=1200, help="max points kept")
    ap.add_argument("--train_steps_per_frame", type=int, default=4, help="env steps per animation frame")
    ap.add_argument("--start_steps", type=int, default=2000)
    ap.add_argument("--update_after", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=256)
    args = ap.parse_args()

    env = SimUKFEnvironment(window_size=50, update_interval=0.5, dt=0.02, seed=args.seed)

    cfg = SACConfig(
        state_dim=18,
        action_dim=19,  # Δ action
        action_low=-2.0,
        action_high=2.0,
        device=args.device,
        seed=args.seed,
        batch_size=args.batch,
        replay_capacity=200_000,
        start_steps=args.start_steps,
        update_after=args.update_after,
        update_every=1,
        utd_ratio=1,
        discount=0.99,
        tau=0.005,
    )
    agent = SACAgent(cfg)

    # buffers for plotting (use last window from env buffers)
    max_points = int(args.points)
    true_x: Deque[float] = deque(maxlen=max_points)
    true_y: Deque[float] = deque(maxlen=max_points)
    meas_x: Deque[float] = deque(maxlen=max_points)
    meas_y: Deque[float] = deque(maxlen=max_points)

    # training state
    s = env.reset()
    global_step = 0
    last_losses = None
    ep_ret = 0.0
    paused = False

    # ---- matplotlib setup ----
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.set_title("Training Realtime Viewer (SAC Δ-params)")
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
        nonlocal paused
        if event.key == " ":
            paused = not paused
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

    t0 = time.time()

    def update(_frame_idx: int):
        nonlocal s, global_step, last_losses, ep_ret

        if paused:
            info_text.set_text("[Paused] Space=resume  Esc=quit")
            return line_true, line_meas, info_text

        # do a few env steps per frame so training actually progresses
        for _ in range(args.train_steps_per_frame):
            global_step += 1

            if global_step <= cfg.start_steps:
                a = np.random.uniform(cfg.action_low, cfg.action_high, size=(cfg.action_dim,)).astype(np.float32)
            else:
                a = agent.act(s, deterministic=False).astype(np.float32)

            ns, r, done, info = env.step(a)
            agent.add(s, a, float(r), ns, float(done))
            s = ns
            ep_ret += float(r)

            if global_step >= cfg.update_after and len(agent.replay) >= cfg.batch_size:
                last_losses = agent.update(cfg.batch_size)

            if done:
                # reset episode
                s = env.reset()
                ep_ret = 0.0

        # pull latest trajectories from env buffers (last window)
        # env.true_pose_buffer / env.meas_pose_buffer exist in the modified env
        if hasattr(env, "true_pose_buffer") and hasattr(env, "meas_pose_buffer"):
            true_x.clear(); true_y.clear(); meas_x.clear(); meas_y.clear()
            for p in list(env.true_pose_buffer):
                true_x.append(p.x); true_y.append(p.y)
            for p in list(env.meas_pose_buffer):
                meas_x.append(p.x); meas_y.append(p.y)

        line_true.set_data(list(true_x), list(true_y))
        line_meas.set_data(list(meas_x), list(meas_y))
        autoscale()

        fps = global_step / max(1e-6, (time.time() - t0))
        pos_err = info.get("mean_pos_err", 0.0)
        thr = info.get("pos_thr", 0.0)
        static_flag = int(info.get("is_static", 0.0) > 0.5)
        success = int(info.get("success", False))
        qmult = info.get("quality_mult", 0.0)

        txt = (
            f"step={global_step}  sim_fps={fps:.1f}\n"
            f"static={static_flag}  pos_err={pos_err:.5f}  thr={thr:.3f}\n"
            f"qmult={qmult:.3f}  success={success}\n"
        )
        if last_losses is not None:
            txt += (
                f"alpha={last_losses['alpha']:.3f}  ent={last_losses['entropy']:.3f}\n"
                f"Lc={last_losses['loss_critic']:.3f}  La={last_losses['loss_actor']:.3f}"
            )
        else:
            txt += "warming up / filling replay..."

        info_text.set_text(txt)
        return line_true, line_meas, info_text

    anim = FuncAnimation(fig, update, interval=int(1000 / max(1, args.fps)), blit=False)
    plt.show()


if __name__ == "__main__":
    main()
