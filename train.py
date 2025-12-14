# 1.py  (只需更新日志显示：把误差阈值/成功也打印出来；SAC 本身不用改)
from __future__ import annotations
import argparse
import time

import numpy as np

from sac.configuration_sac import SACConfig
from sac.trainer import SACAgent
from sim.ukf_sim_env import SimUKFEnvironment


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--save", type=str, default="sac_ukf_sim.pt")
    ap.add_argument("--log_every", type=int, default=200)
    args = ap.parse_args()

    env = SimUKFEnvironment(window_size=50, update_interval=0.5, dt=0.02, seed=args.seed)

    cfg = SACConfig(
        state_dim=18,
        action_dim=19,      # action 仍是 19维，但现在表示参数增量 Δ
        action_low=-2.0,
        action_high=2.0,
        device=args.device,
        seed=args.seed,
        batch_size=256,
        replay_capacity=200_000,
        start_steps=2000,
        update_after=2000,
        update_every=1,
        utd_ratio=1,
        discount=0.99,
        tau=0.005,
    )

    agent = SACAgent(cfg)

    s = env.reset()
    ep_ret = 0.0
    ep_len = 0

    t0 = time.time()
    last_losses = None

    step = 0
    while True:
        step += 1
        if args.steps > 0 and step > args.steps:
            break
        if step <= cfg.start_steps:
            a = np.random.uniform(cfg.action_low, cfg.action_high, size=(cfg.action_dim,)).astype(np.float32)
        else:
            a = agent.act(s, deterministic=False).astype(np.float32)

        ns, r, done, info = env.step(a)
        agent.add(s, a, float(r), ns, float(done))

        s = ns
        ep_ret += float(r)
        ep_len += 1

        if step >= cfg.update_after and (step % cfg.update_every == 0):
            for _ in range(cfg.utd_ratio):
                if len(agent.replay) >= cfg.batch_size:
                    last_losses = agent.update(cfg.batch_size)

        if step % args.log_every == 0:
            fps = step / max(1e-6, (time.time() - t0))
            msg = (
                f"step={step} fps={fps:.1f} "
                f"static={int(info['is_static']>0.5)} "
                f"pos_err={info['mean_pos_err']:.5f} thr={info['pos_thr']:.3f} "
                f"qmult={info['quality_mult']:.3f} "
                f"success={int(info['success'])} "
            )
            if last_losses is not None:
                msg += (
                    f"alpha={last_losses['alpha']:.3f} ent={last_losses['entropy']:.3f} "
                    f"Lc={last_losses['loss_critic']:.3f} La={last_losses['loss_actor']:.3f}"
                )
            print(msg)

        if done:
            # 可选：成功就额外打印一次参数
            if info.get("success", False):
                print("[SUCCESS] thresholds met. params snapshot:", info["applied_params"])
            s = env.reset()
            ep_ret = 0.0
            ep_len = 0

        if step % 5000 == 0:
            agent.save(args.save)
            print(f"[checkpoint] saved to {args.save}")

    agent.save(args.save)
    print(f"[done] saved final to {args.save}")


if __name__ == "__main__":
    main()
