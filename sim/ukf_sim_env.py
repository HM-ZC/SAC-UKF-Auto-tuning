# sim/ukf_sim_env.py
from __future__ import annotations
import math
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Tuple

import numpy as np


@dataclass
class Pose:
    x: float
    y: float
    yaw: float
    t: float


def angle_diff(a1: float, a2: float) -> float:
    diff = a1 - a2
    while diff > math.pi:
        diff -= 2 * math.pi
    while diff < -math.pi:
        diff += 2 * math.pi
    return diff


class SimPoseGenerator:
    """
    生成“真值轨迹”和“测量/滤波后轨迹”的简化仿真器：
    - 真值：随机切换静止/运动段，做平面运动（x,y,yaw）
    - 测量：叠加与(UKF参数)相关的噪声（用一个可学习的“隐式最优参数”来定义好坏）
    """
    def __init__(self, dt: float = 0.02, seed: int = 0):
        self.dt = float(dt)
        self.rng = np.random.default_rng(seed)
        self.reset()

        # 隐式“最优参数”（可按需要改）
        self.opt = {
            "P": np.array([0.15, 0.15, 1.0, math.pi, 1.0, 1.0], dtype=np.float64),
            "Q": np.array([0.01, 0.01, 0.04, 0.01, 0.01, 0.1], dtype=np.float64),
            "R": np.array([0.0004, 0.0004, 0.0003], dtype=np.float64),
            "lambda": 2.0,
            "alpha": 0.001,
            "beta": 2.0,
            "adapt_gain": 0.1,
        }

    def reset(self):
        self.t = 0.0
        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0
        self.v = 0.0
        self.w = 0.0

        # 段状态
        self.segment_left = 0
        self.is_static_segment = True
        self._new_segment()

    def _new_segment(self):
        # 每段持续 1~5秒
        self.segment_left = int(self.rng.integers(50, 250))
        self.is_static_segment = bool(self.rng.random() < 0.5)

        if self.is_static_segment:
            self.v = float(self.rng.normal(0.0, 0.01))
            self.w = float(self.rng.normal(0.0, 0.01))
        else:
            self.v = float(np.clip(self.rng.normal(0.25, 0.10), 0.05, 0.6))
            self.w = float(np.clip(self.rng.normal(0.0, 0.4), -1.2, 1.2))

    def step_true(self) -> Pose:
        if self.segment_left <= 0:
            self._new_segment()
        self.segment_left -= 1

        dt = self.dt
        self.t += dt

        self.yaw = float(self.yaw + self.w * dt)
        while self.yaw > math.pi:
            self.yaw -= 2 * math.pi
        while self.yaw < -math.pi:
            self.yaw += 2 * math.pi

        self.x = float(self.x + self.v * math.cos(self.yaw) * dt)
        self.y = float(self.y + self.v * math.sin(self.yaw) * dt)
        return Pose(self.x, self.y, self.yaw, self.t)

    def _param_quality(self, params: Dict[str, float]) -> float:
        """
        返回一个“误差倍率”：越接近 opt 越小；偏离越大 -> 倍率变大。
        用 log-ratio 的 L2 来做形状平滑。
        """
        def l2_log_ratio(x, ref):
            x = np.asarray(x, dtype=np.float64)
            ref = np.asarray(ref, dtype=np.float64)
            return float(np.mean((np.log(x + 1e-12) - np.log(ref + 1e-12)) ** 2))

        P = np.array([params[f"P{i}"] for i in range(6)], dtype=np.float64)
        Q = np.array([params[f"Q{i}"] for i in range(6)], dtype=np.float64)
        R = np.array([params[f"R{i}"] for i in range(3)], dtype=np.float64)

        score = 0.0
        score += 1.2 * l2_log_ratio(P, self.opt["P"])
        score += 1.0 * l2_log_ratio(Q, self.opt["Q"])
        score += 1.4 * l2_log_ratio(R, self.opt["R"])
        score += 0.2 * float((params["lambda"] - self.opt["lambda"]) ** 2) / 9.0
        score += 0.5 * float((math.log(params["alpha"] + 1e-12) - math.log(self.opt["alpha"])) ** 2)
        score += 0.2 * float((params["beta"] - self.opt["beta"]) ** 2) / 4.0
        score += 0.3 * float((params["adapt_gain"] - self.opt["adapt_gain"]) ** 2) / 0.25

        return float(1.0 + 6.0 * score)

    def measure(self, true_pose: Pose, params: Dict[str, float]) -> Pose:
        """
        “滤波后输出”= 真值 + 噪声(与参数相关)
        """
        mult = self._param_quality(params)

        sigma_xy = 0.0025 * mult
        sigma_yaw = 0.0018 * mult

        if not self.is_static_segment:
            sigma_xy *= 1.6
            sigma_yaw *= 1.4

        x = float(true_pose.x + self.rng.normal(0.0, sigma_xy))
        y = float(true_pose.y + self.rng.normal(0.0, sigma_xy))
        yaw = float(true_pose.yaw + self.rng.normal(0.0, sigma_yaw))
        while yaw > math.pi:
            yaw -= 2 * math.pi
        while yaw < -math.pi:
            yaw += 2 * math.pi
        return Pose(x, y, yaw, true_pose.t)


class SimUKFEnvironment:
    """
    仿真版 UKF 参数调参环境（不需要 ROS）。
    关键改动：
      - SAC action(19维) 不再代表“绝对参数”，而代表“参数增量(ΔP ΔQ ΔR …)”：
        * 对 P/Q/R：用 log 域增量（乘法更新）保证正数：param *= exp(k * Δ)
        * 对 lambda/alpha/beta/adapt：用加法增量（alpha 用乘法更稳）
      - 目标约束（用于 reward/成功终止）：
        * 静止：|position_error| < 0.005 m
        * 运动：|position_error| < 0.02  m
    state 仍保持 18 维，但将原本的 prediction_error/innovation_proxy 替换为：
      state[15] = mean_pos_error (m)   # 当前窗口平均位置误差
      state[16] = mean_yaw_error (rad) # 当前窗口平均角度误差
    """
    def __init__(self, window_size: int = 50, update_interval: float = 0.5, dt: float = 0.02, seed: int = 0):
        self.window_size = int(window_size)
        self.update_interval = float(update_interval)
        self.dt = float(dt)
        self.rng = np.random.default_rng(seed)

        self.meas_pose_buffer: Deque[Pose] = deque(maxlen=self.window_size)
        self.true_pose_buffer: Deque[Pose] = deque(maxlen=self.window_size)

        self.velocity_buffer: Deque[dict] = deque(maxlen=10)

        # 基础值/范围
        self.base_P = np.array([0.15, 0.15, 1.0, math.pi, 1.0, 1.0], dtype=np.float64)
        self.base_Q = np.array([0.01, 0.01, 0.04, 0.01, 0.01, 0.1], dtype=np.float64)
        self.base_R = np.array([0.0004, 0.0004, 0.0003], dtype=np.float64)
        self.base_ukf = np.array([2.0, 0.001, 2.0], dtype=np.float64)
        self.base_adapt = 0.1

        self.param_ranges = {
            "P": (0.001, 10.0),
            "Q": (1e-6, 1.0),
            "R": (1e-6, 0.1),
            "lambda": (0.1, 10.0),
            "alpha": (1e-4, 1.0),
            "beta": (0.0, 4.0),
            "adapt": (0.01, 0.5),
        }

        # “增量更新”的步长（动作Δ在[-2,2]）
        # 越小越稳定，学习更容易（建议先小后大）
        self.delta_scale_P = 0.01   # exp(±0.24) ≈ [0.79, 1.27]
        self.delta_scale_Q = 0.01
        self.delta_scale_R = 0.01

        self.delta_lambda = 0.01     # 加法
        self.delta_beta = 0.01      # 加法
        self.delta_adapt = 0.001     # 加法
        self.delta_alpha_log = 0.01  # 乘法：alpha *= exp(Δ * scale)

        # 状态/性能
        self.static_threshold = 0.03
        self.static_duration = 0.0
        self.convergence_history: Deque[float] = deque(maxlen=20)

        # 误差历史（用于均值与稳定判定）
        self.pos_err_hist: Deque[float] = deque(maxlen=self.window_size)
        self.yaw_err_hist: Deque[float] = deque(maxlen=self.window_size)

        self.sim = SimPoseGenerator(dt=self.dt, seed=seed)

        # episode control
        self.episode_step = 0
        self.max_episode_steps = 240

        # 成功阈值与连续成功计数
        self.static_pos_thr = 0.005
        self.moving_pos_thr = 0.02
        self.success_need = 12
        self.success_count = 0

        # 当前参数（从 base 初始化；也可改成 sim.opt 作为更好的起点）
        self.current_params: Dict[str, float] = {}

    # -------------------- params (Δ-action) --------------------
    def _init_params(self):
        p = {
            **{f"P{i}": float(self.base_P[i]) for i in range(6)},
            **{f"Q{i}": float(self.base_Q[i]) for i in range(6)},
            **{f"R{i}": float(self.base_R[i]) for i in range(3)},
            "lambda": float(self.base_ukf[0]),
            "alpha": float(self.base_ukf[1]),
            "beta": float(self.base_ukf[2]),
            "adapt_gain": float(self.base_adapt),
        }
        self.current_params = p

    def apply_action_delta(self, action: np.ndarray) -> Dict[str, float]:
        """
        action 解释为参数增量（ΔP ΔQ ΔR ...）。
        - P/Q/R：乘法增量（log 域）：param *= exp(scale * Δ)
        - lambda/beta/adapt：加法增量：param += k * Δ
        - alpha：乘法增量：alpha *= exp(scale * Δ)
        """
        a = np.asarray(action, dtype=np.float64)
        a = np.clip(a, -2.0, 2.0)

        idx = 0

        # P
        for i in range(6):
            self.current_params[f"P{i}"] *= float(math.exp(self.delta_scale_P * a[idx]))
            lo, hi = self.param_ranges["P"]
            self.current_params[f"P{i}"] = float(np.clip(self.current_params[f"P{i}"], lo, hi))
            idx += 1

        # Q
        for i in range(6):
            self.current_params[f"Q{i}"] *= float(math.exp(self.delta_scale_Q * a[idx]))
            lo, hi = self.param_ranges["Q"]
            self.current_params[f"Q{i}"] = float(np.clip(self.current_params[f"Q{i}"], lo, hi))
            idx += 1

        # R
        for i in range(3):
            self.current_params[f"R{i}"] *= float(math.exp(self.delta_scale_R * a[idx]))
            lo, hi = self.param_ranges["R"]
            self.current_params[f"R{i}"] = float(np.clip(self.current_params[f"R{i}"], lo, hi))
            idx += 1

        # lambda
        self.current_params["lambda"] = float(
            np.clip(
                self.current_params["lambda"] + self.delta_lambda * a[idx],
                *self.param_ranges["lambda"],
            )
        )
        idx += 1

        # alpha (multiplicative in log)
        self.current_params["alpha"] = float(
            np.clip(
                self.current_params["alpha"] * math.exp(self.delta_alpha_log * a[idx]),
                *self.param_ranges["alpha"],
            )
        )
        idx += 1

        # beta
        self.current_params["beta"] = float(
            np.clip(
                self.current_params["beta"] + self.delta_beta * a[idx],
                *self.param_ranges["beta"],
            )
        )
        idx += 1

        # adapt
        self.current_params["adapt_gain"] = float(
            np.clip(
                self.current_params["adapt_gain"] + self.delta_adapt * a[idx],
                *self.param_ranges["adapt"],
            )
        )

        return dict(self.current_params)

    # -------------------- buffers / state --------------------
    def _push_pair(self, true_p: Pose, meas_p: Pose):
        # velocity estimate (based on measured; OK)
        if len(self.meas_pose_buffer) > 0:
            prev = self.meas_pose_buffer[-1]
            dt = meas_p.t - prev.t
            if dt > 1e-9:
                vx = (meas_p.x - prev.x) / dt
                vy = (meas_p.y - prev.y) / dt
                vyaw = angle_diff(meas_p.yaw, prev.yaw) / dt
                v = float(math.sqrt(vx * vx + vy * vy))
                self.velocity_buffer.append({"vx": vx, "vy": vy, "vyaw": vyaw, "speed": v, "t": meas_p.t})

        self.true_pose_buffer.append(true_p)
        self.meas_pose_buffer.append(meas_p)

        # instantaneous error
        dx = meas_p.x - true_p.x
        dy = meas_p.y - true_p.y
        pos_e = float(math.sqrt(dx * dx + dy * dy))
        yaw_e = float(abs(angle_diff(meas_p.yaw, true_p.yaw)))
        self.pos_err_hist.append(pos_e)
        self.yaw_err_hist.append(yaw_e)

    def _get_state(self) -> np.ndarray:
        if len(self.meas_pose_buffer) < 10:
            return np.zeros((18,), dtype=np.float32)

        poses = list(self.meas_pose_buffer)
        xs = np.array([p.x for p in poses], dtype=np.float64)
        ys = np.array([p.y for p in poses], dtype=np.float64)
        yaws = np.array([p.yaw for p in poses], dtype=np.float64)
        ts = np.array([p.t for p in poses], dtype=np.float64)

        x_mean, y_mean = float(xs.mean()), float(ys.mean())
        x_std, y_std = float(xs.std()), float(ys.std())
        x_range, y_range = float(xs.max() - xs.min()), float(ys.max() - ys.min())

        yaw_sin = float(np.sin(yaws).mean())
        yaw_cos = float(np.cos(yaws).mean())
        yaw_mean = float(math.atan2(yaw_sin, yaw_cos))
        yaw_diffs = np.array([angle_diff(float(y), yaw_mean) for y in yaws], dtype=np.float64)
        yaw_std = float(yaw_diffs.std())
        yaw_range = float(yaw_diffs.max() - yaw_diffs.min())

        if len(self.velocity_buffer) >= 3:
            vels = list(self.velocity_buffer)
            speeds = np.array([v["speed"] for v in vels], dtype=np.float64)
            angs = np.array([abs(v["vyaw"]) for v in vels], dtype=np.float64)

            velocity_mean = float(speeds.mean())
            velocity_std = float(speeds.std())
            angular_velocity_mean = float(angs.mean())
            angular_velocity_std = float(angs.std())
        else:
            velocity_mean = velocity_std = 0.0
            angular_velocity_mean = angular_velocity_std = 0.0

        # static ground-truth (更可靠)
        is_static = 1.0 if self.sim.is_static_segment else 0.0
        if is_static > 0.5 and len(ts) >= 2:
            self.static_duration += float(ts[-1] - ts[-2])
        else:
            self.static_duration = 0.0

        time_static = float(min(self.static_duration / 5.0, 1.0))

        # convergence proxy (position std)
        position_std = float(x_std + y_std + yaw_std)
        self.convergence_history.append(position_std)
        convergence_rate = float(self._convergence_rate())

        # IMPORTANT: replace original proxies with true errors
        mean_pos_err = float(np.mean(self.pos_err_hist)) if self.pos_err_hist else 0.0
        mean_yaw_err = float(np.mean(self.yaw_err_hist)) if self.yaw_err_hist else 0.0

        return np.array(
            [
                x_mean, y_mean, yaw_mean,
                x_std, y_std, yaw_std,
                x_range, y_range, yaw_range,
                is_static, time_static,
                velocity_mean, velocity_std,
                angular_velocity_mean, angular_velocity_std,
                mean_pos_err, mean_yaw_err, convergence_rate
            ],
            dtype=np.float32,
        )

    def _convergence_rate(self) -> float:
        if len(self.convergence_history) < 5:
            return 0.0
        recent = list(self.convergence_history)[-10:]
        if len(recent) < 2:
            return 0.0
        changes = np.diff(np.array(recent, dtype=np.float64))
        rate = -float(changes.mean())
        return float(np.clip(rate, -1.0, 1.0))

    # -------------------- reward / success --------------------
    def _reward(self, state: np.ndarray, action: np.ndarray) -> float:
        is_static = float(state[9])
        mean_pos_err = float(state[15])
        mean_yaw_err = float(state[16])
        conv = float(state[17])

        # hard targets
        pos_thr = self.static_pos_thr if is_static > 0.5 else self.moving_pos_thr

        # main objective: keep position error below threshold
        if mean_pos_err <= pos_thr:
            # big positive when under target, stronger near zero
            r_main = 8.0 + (pos_thr - mean_pos_err) * (1200.0 if is_static > 0.5 else 250.0)
            # yaw small bonus
            r_yaw = 0.5 * float(max(0.0, 0.02 - mean_yaw_err)) / 0.02
        else:
            # strong penalty above target
            over = mean_pos_err - pos_thr
            r_main = -10.0 - over * (2200.0 if is_static > 0.5 else 600.0)
            r_yaw = -0.5 * float(min(1.0, mean_yaw_err / 0.1))

        # smoothness: penalize large increments (action is Δ)
        a = np.asarray(action, dtype=np.float32)
        delta_penalty = -0.06 * float(np.sum(np.abs(a)))  # L1
        delta_penalty += -0.01 * float(np.sum(a * a))     # L2

        # encourage convergence (light)
        r_conv = 0.8 * conv

        return 0.001 * float(r_main + r_yaw + delta_penalty + r_conv)

    def _update_success(self, state: np.ndarray) -> bool:
        is_static = float(state[9]) > 0.5
        mean_pos_err = float(state[15])

        thr = self.static_pos_thr if is_static else self.moving_pos_thr
        if mean_pos_err <= thr:
            self.success_count += 1
        else:
            self.success_count = 0
        return self.success_count >= self.success_need

    # -------------------- API --------------------
    def reset(self) -> np.ndarray:
        self.meas_pose_buffer.clear()
        self.true_pose_buffer.clear()
        self.velocity_buffer.clear()
        self.convergence_history.clear()
        self.pos_err_hist.clear()
        self.yaw_err_hist.clear()

        self.static_duration = 0.0
        self.success_count = 0

        self.sim.reset()
        self.episode_step = 0

        self._init_params()

        # warmup fill using current params (base)
        params = dict(self.current_params)
        for _ in range(max(10, self.window_size // 2)):
            tp = self.sim.step_true()
            mp = self.sim.measure(tp, params)
            self._push_pair(tp, mp)

        return self._get_state()

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, dict]:
        action = np.asarray(action, dtype=np.float32)

        # apply Δ action => update current params
        params = self.apply_action_delta(action)

        # push simulation for update_interval
        n = max(1, int(self.update_interval / self.dt))
        for _ in range(n):
            tp = self.sim.step_true()
            mp = self.sim.measure(tp, params)
            self._push_pair(tp, mp)

        state = self._get_state()
        reward = self._reward(state, action)

        self.episode_step += 1

        # success termination (meeting thresholds for consecutive steps)
        success = self._update_success(state)
        done = success or (self.episode_step >= self.max_episode_steps)

        info = {
            "success": bool(success),
            "mean_pos_err": float(state[15]),
            "mean_yaw_err": float(state[16]),
            "is_static": float(state[9]),
            "pos_thr": float(self.static_pos_thr if state[9] > 0.5 else self.moving_pos_thr),
            "applied_params": params,
            "quality_mult": float(self.sim._param_quality(params)),
        }
        return state, float(reward), bool(done), info
