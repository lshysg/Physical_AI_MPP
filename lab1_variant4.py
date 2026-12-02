"""Лабораторная работа №1, вариант 4.

Cart-pole с изменяемой массой маятника и адаптивным PD-регулятором.
Архитектура: Perception -> Planning -> Control + Fail-Operational.

Запуск всех экспериментов и генерация графиков:
    python lab1_variant4.py
"""

from __future__ import annotations

import json
import math
from collections import deque
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent
XML_PATH = ROOT / "cartpole.xml"
FIG_DIR = ROOT / "figures"
RES_DIR = ROOT / "results"

# --- Параметры установки -----------------------------------------------------
CART_MASS = 0.5          # масса тележки, кг (из cartpole.xml)
POLE_MASS_NOM = 0.2      # номинальная масса маятника, кг
POLE_HALF_LENGTH = 0.25  # расстояние от шарнира до центра масс, м
GRAVITY = 9.81
SLIDER_DAMPING = 0.05    # демпфирование слайдера, Н*с/м (из cartpole.xml)

THETA0 = 0.08            # начальное отклонение маятника, рад (~4.6 град)
FALL_ANGLE = math.pi / 2 # порог падения

# Номинальные коэффициенты PD (методичка: Kp=20, Kd=5)
KP0, KD0 = 20.0, 5.0
KX0, KV0 = 1.0, 2.0      # слабая стабилизация тележки по позиции

# Шум сенсоров (1 сигма)
NOISE = {"theta": 0.01, "theta_dot": 0.01, "x": 0.003, "x_dot": 0.005}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.dpi": 140,
    "savefig.bbox": "tight",
})


# --- Модель -----------------------------------------------------------------
def make_model(pole_mass: float = POLE_MASS_NOM):
    """Создаёт модель и данные; масса маятника масштабируется вместе с инерцией."""
    model = mujoco.MjModel.from_xml_path(str(XML_PATH))
    data = mujoco.MjData(model)
    set_pole_mass(model, pole_mass)
    return model, data


def pole_body_id(model) -> int:
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pole")


def set_pole_mass(model, mass: float) -> None:
    """Меняет массу маятника на лету.

    Инерция капсулы пропорциональна массе, поэтому масштабируем и body_inertia.
    """
    bid = pole_body_id(model)
    ratio = mass / model.body_mass[bid]
    model.body_mass[bid] *= ratio
    model.body_inertia[bid] *= ratio


# --- Perception -------------------------------------------------------------
class DelayedSensor:
    """Сенсор с шумом и транспортной задержкой (буфер FIFO)."""

    def __init__(self, rng, delay_steps: int = 0, noise: dict | None = None):
        self.rng = rng
        self.delay_steps = int(delay_steps)
        self.noise = dict(NOISE if noise is None else noise)
        self.buffer: deque = deque(maxlen=self.delay_steps + 1 if self.delay_steps else 0)

    def read(self, data) -> dict:
        th = data.qpos[1] + self.rng.normal(0, self.noise["theta"])
        thd = data.qvel[1] + self.rng.normal(0, self.noise["theta_dot"])
        x = data.qpos[0] + self.rng.normal(0, self.noise["x"])
        xd = data.qvel[0] + self.rng.normal(0, self.noise["x_dot"])
        raw = {"theta": th, "theta_dot": thd, "x": x, "x_dot": xd}
        if self.delay_steps == 0:
            return raw
        self.buffer.append(raw)
        if len(self.buffer) < self.delay_steps + 1:
            # пока буфер не заполнен, отдаём самое раннее доступное измерение
            return self.buffer[0]
        return self.buffer[0]


# --- Planning ---------------------------------------------------------------
class AdaptivePD:
    """PD-регулятор угла + центрирование тележки с онлайн-оценкой массы.

    Оценка массы основана на балансе горизонтального импульса системы.
    Для двух моментов времени t_i, t_j:
        integral(u - b*x_dot)dt = M*d(x_dot) + m*(d(x_dot)
                                  + l*(th_dot_j*cos(th_j) - th_dot_i*cos(th_i)))
    Отсюда m = Y / Phi; оценки усредняются рекурсивным МНК по скользящему окну.
    Метод не требует дифференцирования сигналов (только скорости и интеграл
    силы), поэтому устойчив к шуму энкодеров.

    Коэффициенты масштабируются как (M+m_hat)/(M+m_nom): условие устойчивости
    контура по углу имеет вид Kp > g*(M+m), поэтому такой масштаб сохраняет
    относительный запас устойчивости при изменении массы.
    """

    def __init__(self, ctrl_hz: float, adaptive: bool = True,
                 m_nom: float = POLE_MASS_NOM, dither_amp: float = 3.0):
        self.adaptive = adaptive
        self.m_nom = m_nom
        self.m_hat = m_nom
        self.dt = 1.0 / ctrl_hz
        self.window = deque(maxlen=max(4, int(0.7 * ctrl_hz)))
        self.impulse = 0.0
        self.phase = 0.0
        self.dither_amp = dither_amp
        self.dither_f = 3.0
        self.kp, self.kd = KP0, KD0
        self.kx, self.kv = KX0, KV0
        self.s = 1.0
        self.last_update_t = -1.0

    def reset(self, m_nom: float) -> None:
        self.m_hat = m_nom
        self.window.clear()
        self.impulse = 0.0
        self.s = 1.0
        self.phase = 0.0

    def _estimate(self, meas: dict) -> None:
        """Батчевый МНК по парам точек окна: m = sum(Phi*Y)/sum(Phi^2)."""
        l = POLE_HALF_LENGTH
        self.window.append((self.impulse, meas["x"], meas["x_dot"],
                            meas["theta"], meas["theta_dot"]))
        n = len(self.window)
        if n < self.window.maxlen:
            return
        pts = np.asarray(self.window)
        stride = max(1, int(0.05 * self.window.maxlen))
        i = pts[0:n - 1 - stride:stride]
        j = pts[-1]
        d_v = j[2] - i[:, 2]
        phi = d_v + l * (j[4] * np.cos(j[3]) - i[:, 4] * np.cos(i[:, 3]))
        y = ((j[0] - i[:, 0]) - SLIDER_DAMPING * (j[1] - i[:, 1])
             - CART_MASS * d_v)
        den = float(np.dot(phi, phi))
        if den < 0.15:               # слабое возбуждение — оценку не трогаем
            return
        m_raw = float(np.dot(phi, y) / den)
        if not np.isfinite(m_raw):
            return
        self.m_hat += 0.08 * (m_raw - self.m_hat)
        self.m_hat = float(np.clip(self.m_hat, 0.05, 6.0))

    def update(self, meas: dict, u_prev: float, dt: float) -> float:
        self.impulse += u_prev * dt
        if self.adaptive:
            self._estimate(meas)
            self.s = float(np.clip((CART_MASS + self.m_hat) / (CART_MASS + self.m_nom),
                                   1.0, 5.0))
        else:
            self.s = 1.0
        self.kp, self.kd = KP0 * self.s, KD0 * self.s
        self.kx, self.kv = KX0 * self.s, KV0 * self.s

        th, thd = meas["theta"], meas["theta_dot"]
        x, xd = meas["x"], meas["x_dot"]
        # Положительный момент двигает тележку под маятник (см. отчёт).
        u = self.kp * th + self.kd * thd + self.kx * x + self.kv * xd
        # Пробный сигнал (persistent excitation) для идентификации массы:
        # малая амплитуда 2 Н на 3 Гц, контур её подавляет.
        self.phase = (self.phase + 2.0 * math.pi * self.dither_f * dt) % (2.0 * math.pi)
        if self.adaptive:
            u += self.dither_amp * math.sin(self.phase)
        return float(np.clip(u, -60.0, 60.0))


class ModelObserver:
    """Наблюдатель (модель + коррекция по датчику) для Fail-Operational.

    Пока датчик здоров, состояние непрерывно подтягивается к измерению
    (фильтрация шума). При отказе коррекция отключается, и наблюдатель
    работает как предсказатель по модели: контур продолжает замыкаться
    на оценку состояния, а не на мусор с датчика.
    """

    def __init__(self, m_nom: float, gain: float = 0.15):
        self.state = {"theta": 0.0, "theta_dot": 0.0, "x": 0.0, "x_dot": 0.0}
        self.m = m_nom
        self.gain = gain

    def step(self, meas: dict | None, u: float, dt: float, m_est: float,
             theta_valid: bool = True) -> dict:
        th, thd = self.state["theta"], self.state["theta_dot"]
        x, xd = self.state["x"], self.state["x_dot"]
        m = self.m = m_est
        k = 4.0 / 3.0 - m / (CART_MASS + m)
        l = POLE_HALF_LENGTH
        thdd = (GRAVITY / (l * k) * th
                - (u - SLIDER_DAMPING * xd) / ((CART_MASS + m) * l * k))
        xdd = ((u - m * l * thdd) / (CART_MASS + m)
               - SLIDER_DAMPING * xd / (CART_MASS + m))
        thd += thdd * dt
        th += thd * dt
        xd += xdd * dt
        x += xd * dt

        if meas is not None:
            a = self.gain
            if theta_valid:
                th = (1.0 - a) * th + a * meas["theta"]
            # гироскоп (theta_dot) остаётся исправным и при отказе энкодера
            thd = (1.0 - a) * thd + a * meas["theta_dot"]
            x = (1.0 - a) * x + a * meas["x"]
            xd = (1.0 - a) * xd + a * meas["x_dot"]
        self.state = {"theta": th, "theta_dot": thd, "x": x, "x_dot": xd}
        return dict(self.state)


class FaultDetector:
    """Детектор отказа сенсора по скользящему окну (дисперсия + инновация)."""

    def __init__(self, ctrl_hz: float, window_s: float = 0.05,
                 var_threshold: float = 0.35, freeze_threshold: float = 3e-3,
                 innovation_threshold: float = 0.45):
        self.window = deque(maxlen=max(5, int(window_s * ctrl_hz)))
        self.var_threshold = var_threshold
        self.freeze_threshold = freeze_threshold
        self.innovation_threshold = innovation_threshold
        self.healthy = True

    def update(self, theta: float, predicted_theta: float) -> bool:
        self.window.append(theta)
        if len(self.window) < self.window.maxlen:
            self.healthy = True
            return self.healthy
        arr = np.asarray(self.window)
        std = float(arr.std())
        innovation = abs(theta - predicted_theta)
        healthy = (std < self.var_threshold and std > self.freeze_threshold
                   and innovation < self.innovation_threshold)
        self.healthy = healthy
        return healthy


# --- Control ----------------------------------------------------------------
def run_episode(ctrl_hz: float = 500.0, duration: float = 10.0,
                delay_ms: float = 0.0, noise: dict | None = None,
                adaptive: bool = True, mass_schedule=None,
                fault: dict | None = None, fail_operational: bool = False,
                seed: int = 0, log: bool = True):
    """Полный замкнутый контур. Возвращает словарь с логами и результатом."""
    rng = np.random.default_rng(seed)
    model, data = make_model(POLE_MASS_NOM)
    dt_phys = model.opt.timestep
    data.qpos[1] = THETA0
    mujoco.mj_forward(model, data)

    sub = max(1, int(round(1.0 / ctrl_hz / dt_phys)))
    ctrl_dt = sub * dt_phys
    actual_hz = 1.0 / ctrl_dt
    delay_steps = int(round(delay_ms / 1000.0 * actual_hz))

    sensor = DelayedSensor(rng, delay_steps=delay_steps, noise=noise)
    planner = AdaptivePD(actual_hz, adaptive=adaptive)
    observer = ModelObserver(POLE_MASS_NOM)
    detector = FaultDetector(actual_hz) if fail_operational else None

    mass_schedule = mass_schedule or [(0.0, POLE_MASS_NOM)]
    mass_idx = 0
    current_mass = POLE_MASS_NOM

    u = 0.0
    t = 0.0
    log_t, log_theta, log_theta_meas, log_theta_delayed = [], [], [], []
    log_u, log_m_hat, log_s, log_x, log_healthy = [], [], [], [], []
    fall_time = None
    max_theta = abs(data.qpos[1])
    fault_active = False
    n_steps = int(round(duration / dt_phys))

    for step in range(n_steps):
        # --- смена массы (физическое изменение объекта) ---
        while mass_idx + 1 < len(mass_schedule) and t >= mass_schedule[mass_idx + 1][0]:
            mass_idx += 1
            current_mass = mass_schedule[mass_idx][1]
            set_pole_mass(model, current_mass)
            mujoco.mj_forward(model, data)

        if step % sub == 0:
            true_theta = data.qpos[1]
            raw = sensor.read(data)
            delayed = raw

            # --- инъекция отказа сенсора ---
            if fault is not None:
                f0, f1 = fault.get("start", 0.0), fault.get("end", duration)
                if f0 <= t < f1:
                    fault_active = True
                    if fault.get("type") == "frozen":
                        # отказывает только датчик угла, остальные сигналы живы
                        frozen = fault["value"] if "value" in fault else true_theta
                        delayed = dict(raw)
                        delayed["theta"] = frozen
                    elif fault.get("type") == "noise":
                        sigma = fault.get("sigma", 0.8)
                        delayed = dict(raw)
                        delayed["theta"] = true_theta + rng.normal(0, sigma)
                        delayed["theta_dot"] = data.qvel[1] + rng.normal(0, 3 * sigma)
                else:
                    fault_active = False

            # --- Fail-Operational: наблюдатель + детектор отказа ---
            healthy = True
            if detector is not None:
                healthy = detector.update(delayed["theta"],
                                          observer.state["theta"])
                # при отказе энкодера угла оценка идёт по модели и гироскопу
                meas = observer.step(delayed, u, ctrl_dt, planner.m_hat,
                                     theta_valid=healthy)
            else:
                meas = delayed

            u = planner.update(meas, u, ctrl_dt)

            if log:
                log_t.append(t)
                log_theta.append(true_theta)
                log_theta_meas.append(delayed["theta"])
                log_theta_delayed.append(raw["theta"])
                log_u.append(u)
                log_m_hat.append(planner.m_hat)
                log_s.append(planner.s)
                log_x.append(data.qpos[0])
                log_healthy.append(healthy)

        data.ctrl[0] = u
        mujoco.mj_step(model, data)
        t += dt_phys
        max_theta = max(max_theta, abs(data.qpos[1]))
        if fall_time is None and abs(data.qpos[1]) > FALL_ANGLE:
            fall_time = t
            if not log:
                break
            break

    return {
        "ctrl_hz": actual_hz,
        "delay_ms": delay_steps / actual_hz * 1000.0,
        "adaptive": adaptive,
        "fall_time": fall_time,
        "max_theta": float(max_theta),
        "t": np.asarray(log_t),
        "theta": np.asarray(log_theta),
        "theta_meas": np.asarray(log_theta_meas),
        "theta_delayed": np.asarray(log_theta_delayed),
        "u": np.asarray(log_u),
        "m_hat": np.asarray(log_m_hat),
        "gain_scale": np.asarray(log_s),
        "x": np.asarray(log_x),
        "healthy": np.asarray(log_healthy, dtype=bool),
        "final_mass": current_mass,
    }


# --- Эксперименты -----------------------------------------------------------
def baseline_experiment(duration: float = 3.0):
    model, data = make_model(POLE_MASS_NOM)
    data.qpos[1] = THETA0
    mujoco.mj_forward(model, data)
    t, th = [], []
    fall = None
    for i in range(int(duration / model.opt.timestep)):
        mujoco.mj_step(model, data)
        t.append(i * model.opt.timestep)
        th.append(data.qpos[1])
        if fall is None and abs(data.qpos[1]) > FALL_ANGLE:
            fall = i * model.opt.timestep
            break
    return {"t": np.asarray(t), "theta": np.asarray(th), "fall_time": fall}


def perception_demo(duration: float = 3.0, delay_ms: float = 100.0, seed: int = 7):
    rng = np.random.default_rng(seed)
    model, data = make_model(POLE_MASS_NOM)
    data.qpos[1] = THETA0
    mujoco.mj_forward(model, data)
    sensor = DelayedSensor(rng, delay_steps=int(round(delay_ms / 1000 * 500)), noise=None)
    planner = AdaptivePD(500.0, adaptive=False)
    sub = int(round(1.0 / 500.0 / model.opt.timestep))
    dt_c = sub * model.opt.timestep
    t, true, noisy, delayed = [], [], [], []
    u = 0.0
    for step in range(int(duration / model.opt.timestep)):
        if step % sub == 0:
            s_ = sensor.read(data)
            u = planner.update(s_, u, dt_c)
            t.append(step * model.opt.timestep)
            true.append(data.qpos[1])
            noisy.append(s_["theta"])
            delayed.append(sensor.buffer[0]["theta"] if sensor.delay_steps else s_["theta"])
        data.ctrl[0] = u
        mujoco.mj_step(model, data)
    return {"t": np.asarray(t), "true": np.asarray(true),
            "noisy": np.asarray(noisy), "delayed": np.asarray(delayed)}


def frequency_experiment(freqs=(1000, 500, 200, 100, 50, 20, 10, 5), duration=10.0):
    rows, curves, critical = [], {}, None
    for f in freqs:
        res = run_episode(ctrl_hz=f, duration=duration, noise={"theta": 0.0,
                                                               "theta_dot": 0.0,
                                                               "x": 0.0, "x_dot": 0.0},
                          adaptive=False)
        stable = res["fall_time"] is None
        if not stable and critical is None:
            critical = f
        rows.append({"freq": f, "fall": res["fall_time"], "stable": stable,
                     "max_theta": res["max_theta"]})
        curves[f] = res
    return rows, curves, critical


def delay_experiment(delays=(0, 5, 10, 20, 50, 100, 200), ctrl_hz=500.0,
                     duration=10.0):
    rows, curves, critical = [], {}, None
    zero_noise = {"theta": 0.0, "theta_dot": 0.0, "x": 0.0, "x_dot": 0.0}
    for d in delays:
        res = run_episode(ctrl_hz=ctrl_hz, duration=duration, delay_ms=d,
                          noise=zero_noise, adaptive=False)
        stable = res["fall_time"] is None
        if not stable and critical is None:
            critical = d
        rows.append({"delay": d, "actual_delay": res["delay_ms"],
                     "fall": res["fall_time"], "stable": stable,
                     "max_theta": res["max_theta"]})
        curves[d] = res
    return rows, curves, critical


def mass_experiment(duration=10.0, seed=3):
    schedule = [(0.0, POLE_MASS_NOM), (2.0, 2.0)]
    fixed = run_episode(duration=duration, adaptive=False, mass_schedule=schedule,
                        seed=seed)
    adapt = run_episode(duration=duration, adaptive=True, mass_schedule=schedule,
                        seed=seed)
    return fixed, adapt, schedule




FAILOP_NOISE = {"theta": 0.10, "theta_dot": 0.05, "x": 0.01, "x_dot": 0.02}


def fail_operational_experiment(duration=8.0, seed=5):
    noise = FAILOP_NOISE
    results, rows = {}, []
    for fail_op in (False, True):
        res = run_episode(duration=duration, adaptive=True, noise=noise,
                          fail_operational=fail_op, seed=seed,
                          fault={"type": "noise", "start": 2.5,
                                 "end": duration, "sigma": 0.8})
        results[fail_op] = res
        rows.append({
            "mode": "Fail-Operational (с детектором)" if fail_op
                    else "Fail-Safe (без детектора)",
            "fall": res["fall_time"], "max_theta": res["max_theta"],
        })
    return results, rows


def frozen_sensor_experiment(duration=8.0, seed=5):
    noise = FAILOP_NOISE
    results, rows = {}, []
    for fail_op in (False, True):
        res = run_episode(duration=duration, adaptive=True, noise=noise,
                          fail_operational=fail_op, seed=seed,
                          fault={"type": "frozen", "start": 2.5, "end": duration,
                                 "value": 0.0})
        results[fail_op] = res
        rows.append({
            "mode": "Fail-Operational (с детектором)" if fail_op
                    else "Fail-Safe (без детектора)",
            "fall": res["fall_time"], "max_theta": res["max_theta"],
        })
    return results, rows


# --- Графики ----------------------------------------------------------------
def fig_architecture():
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5)
    ax.axis("off")
    boxes = [
        (0.2, 1.6, 2.8, 2.0, "Perception\n\nqpos, qvel\nшум σ\na задержка (мс)", "#dbe7f3"),
        (3.5, 1.6, 2.8, 2.0, "Planning\n\nPD + оценка массы (RLS)\nKp,Kd = f(m̂)", "#f6e3c5"),
        (6.8, 1.6, 2.9, 2.0, "Control\n\nфиксированная частота\nнасыщение |u| ≤ 60 Н", "#d9ecd6"),
    ]
    for x, y, w, h, text, color in boxes:
        ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=color, edgecolor="#333",
                                   linewidth=1.4, zorder=2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9.5,
                zorder=3)
    for x in (3.05, 6.35):
        ax.annotate("", xy=(x + 0.38, 2.6), xytext=(x, 2.6),
                    arrowprops=dict(arrowstyle="-|>", lw=1.8, color="#333"))
    ax.add_patch(plt.Rectangle((2.6, 0.15), 4.8, 0.8, facecolor="#eeeeee",
                               edgecolor="#666", linewidth=1.2))
    ax.text(5.0, 0.55, "MuJoCo: физика 1 кГц, RK4, необратимое падение",
            ha="center", va="center", fontsize=9)
    ax.annotate("", xy=(8.2, 1.55), xytext=(8.2, 1.0),
                arrowprops=dict(arrowstyle="-|>", lw=1.5, color="#333"))
    ax.annotate("", xy=(5.0, 1.0), xytext=(5.0, 1.55),
                arrowprops=dict(arrowstyle="-|>", lw=1.5, color="#333"))
    ax.text(5.0, 4.6, "Три слоя: Perception → Planning → Control",
            ha="center", fontsize=12, weight="bold")
    fig.savefig(FIG_DIR / "fig1_architecture.png")
    plt.close(fig)


def fig_baseline(b):
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.plot(b["t"], np.degrees(b["theta"]), color="#c0392b", lw=1.8)
    ax.axhline(90, color="#555", ls="--", lw=1, label="порог падения 90°")
    if b["fall_time"]:
        ax.axvline(b["fall_time"], color="#2c3e50", ls=":", lw=1.2,
                   label=f"падение: {b['fall_time']:.2f} с")
    ax.set_xlabel("Время, с")
    ax.set_ylabel("Угол маятника, град")
    ax.set_title("Эксперимент 1: падение без контроллера (baseline)")
    ax.legend(loc="lower right")
    fig.savefig(FIG_DIR / "fig2_baseline.png")
    plt.close(fig)


def fig_perception(p):
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.plot(p["t"] * 1000, np.degrees(p["true"]), label="истина", lw=1.8,
            color="#1f6f3f")
    ax.plot(p["t"] * 1000, np.degrees(p["noisy"]), label="шум σ=0.01 рад",
            lw=1.0, color="#c0392b", alpha=0.8)
    ax.plot(p["t"] * 1000, np.degrees(p["delayed"]), label="шум + задержка 100 мс",
            lw=1.2, color="#2c3e50", alpha=0.9)
    ax.set_xlim(0, 2000)
    ax.set_xlabel("Время, мс")
    ax.set_ylabel("Угол маятника, град")
    ax.set_title("Слой Perception: истина vs. шум vs. задержка")
    ax.legend(loc="upper right", ncol=3, fontsize=8.5)
    fig.savefig(FIG_DIR / "fig3_perception.png")
    plt.close(fig)


def fig_frequency(rows, curves):
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    colors = plt.cm.viridis(np.linspace(0.05, 0.9, len(rows)))
    for (row, c) in zip(rows, colors):
        res = curves[row["freq"]]
        fall = res["fall_time"]
        label = f"{row['freq']} Гц" + (f" — падение {fall:.2f} с" if fall else " — устойчиво")
        ax.plot(res["t"], np.degrees(np.abs(res["theta"])), color=c, lw=1.4,
                label=label)
        if fall:
            ax.plot([fall], [90], "x", color=c, ms=7, mew=2)
    ax.axhline(90, color="#555", ls="--", lw=1)
    ax.set_xlabel("Время, с")
    ax.set_ylabel("|Угол|, град")
    ax.set_title("Эксперимент 2: влияние частоты контура управления")
    ax.legend(fontsize=8, ncol=2, loc="lower right")
    fig.savefig(FIG_DIR / "fig4_frequency.png")
    plt.close(fig)


def fig_delay(rows, curves):
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    colors = plt.cm.plasma(np.linspace(0.05, 0.85, len(rows)))
    for (row, c) in zip(rows, colors):
        res = curves[row["delay"]]
        fall = res["fall_time"]
        label = f"{row['delay']} мс" + (f" — падение {fall:.2f} с" if fall else " — устойчиво")
        ax.plot(res["t"], np.degrees(np.abs(res["theta"])), color=c, lw=1.4,
                label=label)
        if fall:
            ax.plot([fall], [90], "x", color=c, ms=7, mew=2)
    ax.axhline(90, color="#555", ls="--", lw=1)
    ax.set_xlabel("Время, с")
    ax.set_ylabel("|Угол|, град")
    ax.set_title("Эксперимент 3: влияние задержки измерения (500 Гц)")
    ax.legend(fontsize=8, ncol=2, loc="lower right")
    fig.savefig(FIG_DIR / "fig5_delay.png")
    plt.close(fig)


def fig_mass(fixed, adapt, schedule):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.2, 6.0), sharex=True,
                                   gridspec_kw={"height_ratios": [2.0, 1.0]})
    ax1.plot(fixed["t"], np.degrees(np.abs(fixed["theta"])), color="#c0392b",
             lw=1.6, label="фиксированный PD (Kp=20, Kd=5)")
    ax1.plot(adapt["t"], np.degrees(np.abs(adapt["theta"])), color="#1f6f3f",
             lw=1.6, label="адаптивный PD")
    ax1.axhline(90, color="#555", ls="--", lw=1)
    for t_m, m in schedule[1:]:
        ax1.axvline(t_m, color="#888", ls=":", lw=1)
        ax1.text(t_m + 0.05, 4, f"m = {m:.1f} кг", fontsize=8, color="#444")
    ax1.set_ylabel("|Угол|, град")
    ax1.set_title("Вариант 4: скачок массы маятника 0.2 → 2.0 кг на 2-й секунде")
    ax1.legend(loc="center right", fontsize=8.5)

    if fixed["fall_time"]:
        ax1.plot([fixed["fall_time"]], [90], "x", color="#c0392b", ms=9, mew=2)

    true_m = np.full_like(adapt["t"], schedule[0][1])
    for t_m, m_val in schedule[1:]:
        true_m[adapt["t"] >= t_m] = m_val
    ax2.plot(adapt["t"], adapt["m_hat"], color="#2c3e50", lw=1.5, label="оценка m̂")
    ax2.step(adapt["t"], true_m, where="post", color="#e67e22", lw=1.2, ls="--",
             label="истинная m")
    ax2.set_xlabel("Время, с")
    ax2.set_ylabel("Масса, кг")
    ax2.set_ylim(0, 2.6)
    ax2.legend(loc="upper right", fontsize=8.5)
    fig.savefig(FIG_DIR / "fig6_mass_adaptive.png")
    plt.close(fig)


def fig_failop(results, rows, title, fname):
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    styles = {False: ("#c0392b", "без детектора (Fail-Safe)"),
              True: ("#1f6f3f", "с детектором (Fail-Operational)")}
    for k, res in results.items():
        color, label = styles[k]
        ax.plot(res["t"], np.degrees(np.abs(res["theta"])), color=color, lw=1.6,
                label=label)
        if res["fall_time"]:
            ax.plot([res["fall_time"]], [90], "x", color=color, ms=8, mew=2)
    ax.axhline(90, color="#555", ls="--", lw=1)
    ax.axvline(2.5, color="#444", ls=":", lw=1.2, label="отказ сенсора")
    ax.set_xlabel("Время, с")
    ax.set_ylabel("|Угол|, град")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=8.5)
    fig.savefig(FIG_DIR / fname)
    plt.close(fig)


def fig_frequency_map(freq_rows, delay_rows):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.4))
    f = [r["freq"] for r in freq_rows]
    vals = [r["fall"] if r["fall"] else 10.0 for r in freq_rows]
    colors = ["#c0392b" if r["fall"] else "#1f6f3f" for r in freq_rows]
    ax1.bar([str(x) for x in f], vals, color=colors)
    ax1.set_xlabel("Частота контура, Гц")
    ax1.set_ylabel("Время до падения, с")
    ax1.set_title("Частота (10 с — не упал)")
    d = [str(r["delay"]) for r in delay_rows]
    vals2 = [r["fall"] if r["fall"] else 10.0 for r in delay_rows]
    colors2 = ["#c0392b" if r["fall"] else "#1f6f3f" for r in delay_rows]
    ax2.bar(d, vals2, color=colors2)
    ax2.set_xlabel("Задержка, мс")
    ax2.set_ylabel("Время до падения, с")
    ax2.set_title("Задержка (500 Гц)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig7_maps.png")
    plt.close(fig)


# --- Запуск -----------------------------------------------------------------
def main():
    FIG_DIR.mkdir(exist_ok=True)
    RES_DIR.mkdir(exist_ok=True)

    print("1/6 baseline...")
    baseline = baseline_experiment()
    fig_baseline(baseline)
    print("   падение без управления: %.3f с" % baseline["fall_time"])

    print("2/6 perception...")
    perception = perception_demo()
    fig_perception(perception)

    print("3/6 frequency...")
    freq_rows, freq_curves, critical_f = frequency_experiment()
    fig_frequency(freq_rows, freq_curves)
    for r in freq_rows:
        print("   %4d Гц: %s" % (r["freq"],
              "OK" if r["stable"] else "падение %.2f с" % r["fall"]))

    print("4/6 delay...")
    delay_rows, delay_curves, critical_d = delay_experiment()
    fig_delay(delay_rows, delay_curves)
    for r in delay_rows:
        print("   %4d мс: %s" % (r["delay"],
              "OK" if r["stable"] else "падение %.2f с" % r["fall"]))

    print("5/6 mass/adaptive...")
    fixed, adapt, schedule = mass_experiment()
    fig_mass(fixed, adapt, schedule)
    print("   фиксированный PD: %s" % (fixed["fall_time"] or "OK"))
    print("   адаптивный PD: %s, max|theta|=%.3f" %
          (adapt["fall_time"] or "OK", adapt["max_theta"]))

    print("6/6 fail-operational...")
    fop_noise, fop_noise_rows = fail_operational_experiment()
    fop_frozen, fop_frozen_rows = frozen_sensor_experiment()
    fig_failop(fop_noise, fop_noise_rows,
               "Эксперимент 4: деградация сенсора (σ = 0.8 рад) с 2.5 с",
               "fig8_failop_noise.png")
    fig_failop(fop_frozen, fop_frozen_rows,
               "Эксперимент 4: «залипший» сенсор угла с 2.5 с",
               "fig9_failop_frozen.png")
    fig_frequency_map(freq_rows, delay_rows)
    fig_architecture()

    results = {
        "settings": {
            "cart_mass": CART_MASS, "pole_mass_nom": POLE_MASS_NOM,
            "kp0": KP0, "kd0": KD0, "theta0": THETA0,
        },
        "baseline": {"fall_time": baseline["fall_time"]},
        "frequency": freq_rows, "critical_freq": critical_f,
        "delay": delay_rows, "critical_delay": critical_d,
        "mass": {"fixed_fall": fixed["fall_time"],
                 "adaptive_fall": adapt["fall_time"],
                 "adaptive_max_theta": adapt["max_theta"],
                 "m_hat_after_jump": float(np.median(adapt["m_hat"][
                     (adapt["t"] > 3.5) & (adapt["t"] < 4.8)])),
                 "schedule": schedule},
        "failop_noise": fop_noise_rows,
        "failop_frozen": fop_frozen_rows,
    }
    with open(RES_DIR / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("Готово: figures/, results/results.json")


if __name__ == "__main__":
    main()
