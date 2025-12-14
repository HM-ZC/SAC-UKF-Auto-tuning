# sim/sim_data_output.py
from __future__ import annotations
import argparse
import csv
from dataclasses import asdict

import numpy as np

from .ukf_sim_env import SimPoseGenerator


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--dt", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--csv", type=str, default="sim_pose.csv")
    args = ap.parse_args()

    sim = SimPoseGenerator(dt=args.dt, seed=args.seed)

    # 用“较好”的默认参数输出一份仿真数据（你也可以改成从文件读参数）
    params = {
        **{f"P{i}": v for i, v in enumerate(sim.opt["P"])},
        **{f"Q{i}": v for i, v in enumerate(sim.opt["Q"])},
        **{f"R{i}": v for i, v in enumerate(sim.opt["R"])},
        "lambda": sim.opt["lambda"],
        "alpha": sim.opt["alpha"],
        "beta": sim.opt["beta"],
        "adapt_gain": sim.opt["adapt_gain"],
    }

    steps = int(args.seconds / args.dt)
    with open(args.csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "true_x", "true_y", "true_yaw", "meas_x", "meas_y", "meas_yaw"])
        for _ in range(steps):
            tp = sim.step_true()
            mp = sim.measure(tp, params)
            w.writerow([tp.t, tp.x, tp.y, tp.yaw, mp.x, mp.y, mp.yaw])

    print(f"saved: {args.csv}")


if __name__ == "__main__":
    main()
