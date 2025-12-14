# inference_sim.py
from __future__ import annotations
import argparse
import time
import csv

import numpy as np

from sac.configuration_sac import SACConfig
from sac.trainer import SACAgent
from sim.ukf_sim_env import SimUKFEnvironment


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="sac_ukf_sim.pt", help="trained model path")
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--max_steps", type=int, default=240)
    ap.add_argument("--csv", type=str, default="inference_rollout.csv", help="save rollout data")
    ap.add_argument("--render_log_every", type=int, default=10, help="print every N steps")
    args = ap.parse_args()

    # env (same as training)
    env = SimUKFEnvironment(window_size=50, update_interval=0.5, dt=0.02, seed=args.seed)

    # cfg must match training dimensions/ranges
    cfg = SACConfig(
        state_dim=18,
        action_dim=19,     # Δ-action
        action_low=-2.0,
        action_high=2.0,
        device=args.device,
        seed=args.seed,
    )

    agent = SACAgent(cfg)
    agent.load(args.model)

    # rollout + save data
    with open(args.csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "episode", "step", "is_static", "pos_err", "pos_thr", "success",
            "quality_mult", "reward",
            # optional: parameters snapshot (a bit long but useful)
            "lambda", "alpha", "beta", "adapt_gain"
        ])

        for ep in range(args.episodes):
            s = env.reset()
            ep_ret = 0.0

            for t in range(1, args.max_steps + 1):
                # 推理部署：用 deterministic=True（稳定可复现）
                a = agent.act(s, deterministic=True).astype(np.float32)

                ns, r, done, info = env.step(a)
                s = ns
                ep_ret += float(r)

                is_static = int(info.get("is_static", 0.0) > 0.5)
                pos_err = float(info.get("mean_pos_err", 0.0))
                pos_thr = float(info.get("pos_thr", 0.0))
                success = int(info.get("success", False))
                qmult = float(info.get("quality_mult", 0.0))
                params = info.get("applied_params", {})

                w.writerow([
                    ep, t, is_static, pos_err, pos_thr, success,
                    qmult, float(r),
                    float(params.get("lambda", 0.0)),
                    float(params.get("alpha", 0.0)),
                    float(params.get("beta", 0.0)),
                    float(params.get("adapt_gain", 0.0)),
                ])

                if t % args.render_log_every == 0:
                    print(
                        f"[ep {ep}] step={t} static={is_static} "
                        f"pos_err={pos_err:.5f} thr={pos_thr:.3f} "
                        f"qmult={qmult:.3f} success={success}"
                    )

                if done:
                    print(f"[ep {ep}] done at step={t}, return={ep_ret:.2f}, success={bool(info.get('success', False))}")
                    break

    print(f"saved rollout csv -> {args.csv}")


if __name__ == "__main__":
    main()
