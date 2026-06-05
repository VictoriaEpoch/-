import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import control as ct


plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


SETPOINT = 1.0
CONTROL_PERIOD_LIST = [0.1, 0.5, 1.0, 2.0]
SIM_TIME = 30.0
OUTPUT_DIR = "PID超调优化结果"

# 目标偏折中：调节时间和超调量同等重要，再兼顾稳态误差。
TARGET_OVERSHOOT = 5.0
TARGET_SETTLING_TIME = 6.0
SETTLING_BAND = 0.02


def first_order(K, T):
    return ct.tf([K], [T, 1])


def first_order_delay(K, T, tau, pade_order=2):
    g0 = ct.tf([K], [T, 1])
    num_delay, den_delay = ct.pade(tau, pade_order)
    return ct.tf(num_delay, den_delay) * g0


def second_order_inertia(K, T1, T2):
    den = np.polymul([T1, 1], [T2, 1])
    return ct.tf([K], den)


MODELS = [
    {"name": "G11_一阶无延时", "type": "first", "G": first_order(8.0311, 4.3539)},
    {"name": "G11_一阶带延时", "type": "delay", "G": first_order_delay(8.0311, 2.8781, 1.3833)},
    {"name": "G11_二阶惯性", "type": "second", "G": second_order_inertia(8.0311, 2.0560, 2.0560)},
    {"name": "G12_一阶无延时", "type": "first", "G": first_order(11.0253, 3.8051)},
    {"name": "G12_一阶带延时", "type": "delay", "G": first_order_delay(11.0253, 3.0853, 0.4639)},
    {"name": "G12_二阶惯性", "type": "second", "G": second_order_inertia(11.0253, 1.7185, 1.7185)},
    {"name": "G13_一阶无延时", "type": "first", "G": first_order(9.3371, 4.6368)},
    {"name": "G13_一阶带延时", "type": "delay", "G": first_order_delay(9.3371, 2.7834, 1.6047)},
    {"name": "G13_二阶惯性", "type": "second", "G": second_order_inertia(9.3371, 2.1355, 2.1355)},
]


def simulate_discrete_pid(
    Gc,
    Kp,
    Ki=0.0,
    Kd=0.0,
    control_period=1.0,
    t_end=SIM_TIME,
    setpoint=SETPOINT,
):
    """最基础的离散并联式 PID 仿真。"""
    Gd = ct.sample_system(Gc, control_period, method="zoh")
    ss = ct.ss(Gd)
    A = np.asarray(ss.A, dtype=float)
    B = np.asarray(ss.B, dtype=float)
    C = np.asarray(ss.C, dtype=float)
    D = np.asarray(ss.D, dtype=float)

    n_steps = int(np.ceil(t_end / control_period)) + 1
    x = np.zeros((A.shape[0], 1))
    integral = 0.0
    last_error = 0.0

    t_list = []
    y_list = []
    u_list = []

    for k in range(n_steps):
        t = k * control_period
        y = float((C @ x + D * 0.0).squeeze())
        error = setpoint - y

        integral += error * control_period
        derivative = (error - last_error) / control_period if k > 0 else 0.0

        u = Kp * error + Ki * integral + Kd * derivative

        x = A @ x + B * u

        t_list.append(t)
        y_list.append(y)
        u_list.append(u)
        last_error = error

    return np.asarray(t_list), np.asarray(y_list), np.asarray(u_list)


def response_metrics(t, y, target_value=SETPOINT, settling_band=SETTLING_BAND):
    y = np.asarray(y, dtype=float).squeeze()
    t = np.asarray(t, dtype=float).squeeze()
    scale = max(abs(target_value), 1e-9)

    steady_error = abs(target_value - y[-1])
    overshoot = max(0.0, (np.max(y) - target_value) / scale * 100.0)

    rise_time = np.nan
    idx10 = np.where(y >= 0.1 * target_value)[0]
    idx90 = np.where(y >= 0.9 * target_value)[0]
    if len(idx10) > 0 and len(idx90) > 0:
        rise_time = t[idx90[0]] - t[idx10[0]]

    outside = np.where(np.abs(y - target_value) > settling_band * scale)[0]
    settling_time = np.nan
    if len(outside) == 0:
        settling_time = 0.0
    elif outside[-1] < len(t) - 1:
        settling_time = t[outside[-1] + 1]

    iae = np.sum(np.abs(target_value - y)) * (t[1] - t[0] if len(t) > 1 else 0.0)

    return {
        "ess": steady_error,
        "os": overshoot,
        "ts": settling_time,
        "tr": rise_time,
        "iae": iae,
        "stable": bool(np.all(np.isfinite(y)) and np.max(np.abs(y)) < 5.0),
    }


def candidate_score(metrics, overshoot_target=TARGET_OVERSHOOT):
    if not metrics["stable"]:
        return 1e12

    settling_time = metrics["ts"] if np.isfinite(metrics["ts"]) else 60.0
    overshoot_norm = metrics["os"] / max(overshoot_target, 1e-9)
    settling_norm = settling_time / max(TARGET_SETTLING_TIME, 1e-9)

    score = 0.0
    # 超调量和调节时间并列为主目标，分别做归一化后给予相近权重。
    score += 260.0 * overshoot_norm ** 2
    score += 260.0 * settling_norm ** 2
    score += 220.0 * max(0.0, metrics["os"] - overshoot_target) ** 2
    score += 220.0 * max(0.0, settling_time - TARGET_SETTLING_TIME) ** 2
    score += 1200.0 * metrics["ess"]
    score += 10.0 * metrics["iae"]
    score += 1.5 * (metrics["tr"] if np.isfinite(metrics["tr"]) else 30.0)
    return score


def make_initial_candidates(model_type):
    if model_type == "first":
        kp_values = np.linspace(0.08, 0.60, 12)
        ki_values = np.linspace(0.01, 0.18, 10)
        kd_values = [0.0]
        modes = ["PI"]
    elif model_type == "delay":
        kp_values = np.linspace(0.04, 0.45, 12)
        ki_values = np.linspace(0.005, 0.12, 10)
        kd_values = np.linspace(0.02, 0.35, 7)
        modes = ["PI", "PID"]
    else:
        kp_values = np.linspace(0.03, 0.38, 12)
        ki_values = np.linspace(0.003, 0.10, 10)
        kd_values = np.linspace(0.01, 0.25, 7)
        modes = ["PI", "PID"]
    return modes, kp_values, ki_values, kd_values


def optimize_pid(Gc, model_type, control_period, t_end=SIM_TIME):
    modes, kp_values, ki_values, kd_values = make_initial_candidates(model_type)
    best = None

    for mode in modes:
        for Kp in kp_values:
            for Ki in ki_values:
                kd_iter = [0.0] if mode == "PI" else kd_values
                for Kd in kd_iter:
                    t, y, u = simulate_discrete_pid(
                        Gc,
                        Kp=Kp,
                        Ki=Ki,
                        Kd=Kd,
                        control_period=control_period,
                        t_end=t_end,
                    )
                    metrics = response_metrics(t, y)
                    score = candidate_score(metrics)
                    if (best is None) or (score < best["score"]):
                        best = {
                            "mode": mode,
                            "Kp": float(Kp),
                            "Ki": float(Ki),
                            "Kd": float(Kd),
                            "score": float(score),
                            "t": t,
                            "y": y,
                            "u": u,
                            **metrics,
                        }

    if best is None:
        return None

    # 在粗搜索最优点附近再细化一轮。
    kp_refine = np.linspace(max(0.001, 0.65 * best["Kp"]), 1.25 * best["Kp"], 9)
    ki_refine = np.linspace(max(0.0, 0.50 * best["Ki"]), 1.35 * best["Ki"] + 1e-9, 9)
    kd_center = best["Kd"]
    if best["mode"] == "PI":
        kd_refine = [0.0]
    else:
        kd_refine = np.linspace(max(0.0, 0.50 * kd_center), 1.50 * kd_center + 1e-9, 7)

    for Kp in kp_refine:
        for Ki in ki_refine:
            for Kd in kd_refine:
                t, y, u = simulate_discrete_pid(
                    Gc,
                    Kp=Kp,
                    Ki=Ki,
                    Kd=Kd,
                    control_period=control_period,
                    t_end=t_end,
                )
                metrics = response_metrics(t, y)
                score = candidate_score(metrics)
                if score < best["score"]:
                    best = {
                        "mode": best["mode"],
                        "Kp": float(Kp),
                        "Ki": float(Ki),
                        "Kd": float(Kd),
                        "score": float(score),
                        "t": t,
                        "y": y,
                        "u": u,
                        **metrics,
                    }

    return best


def format_metric(value):
    return "未定" if not np.isfinite(value) else f"{value:.3g}"


def safe_name(name):
    return name.replace("\\", "_").replace("/", "_").replace(" ", "_")


def plot_response(model_name, control_period, result, save_path):
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)

    axes[0].step(result["t"], result["y"], where="post", color="#1f77b4", label="过程输出")
    axes[0].axhline(SETPOINT, color="#d62728", linestyle="--", linewidth=1.2, label="设定值")
    axes[0].axhline(SETPOINT * (1 + SETTLING_BAND), color="gray", linestyle=":", linewidth=1.0)
    axes[0].axhline(SETPOINT * (1 - SETTLING_BAND), color="gray", linestyle=":", linewidth=1.0)
    axes[0].set_ylabel("流量")
    axes[0].set_title(
        f"{model_name} | T={control_period:g}s | {result['mode']} | "
        f"Kp={result['Kp']:.4f}, Ki={result['Ki']:.4f}, Kd={result['Kd']:.4f}"
    )
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    axes[0].text(
        0.02,
        0.02,
        (
            f"Mp={format_metric(result['os'])}%  "
            f"ts={format_metric(result['ts'])}s  "
            f"tr={format_metric(result['tr'])}s  "
            f"ess={format_metric(result['ess'])}"
        ),
        transform=axes[0].transAxes,
        va="bottom",
        bbox=dict(facecolor="white", alpha=0.8, edgecolor="gray"),
    )

    axes[1].step(result["t"], result["u"], where="post", color="#2ca02c", label="控制量")
    axes[1].set_xlabel("时间 / s")
    axes[1].set_ylabel("阀门控制量")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(save_path, dpi=160)
    plt.close(fig)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    summary_rows = []

    print("开始执行折中型 PID 优化搜索...")
    print(
        f"目标：超调 <= {TARGET_OVERSHOOT:.1f}% 且调节时间 <= {TARGET_SETTLING_TIME:.1f}s，"
        "两者同等重要。"
    )
    print("仿真结构仅保留基础框图中的 PID、D/A、电子阀、对象、变送器、A/D。")

    for control_period in CONTROL_PERIOD_LIST:
        print(f"\n========== 采样周期 T = {control_period:.3f} s ==========")
        period_dir = os.path.join(OUTPUT_DIR, f"T_{control_period:g}s")
        os.makedirs(period_dir, exist_ok=True)

        for model_info in MODELS:
            model_name = model_info["name"]
            print(f"优化中: {model_name}")
            result = optimize_pid(model_info["G"], model_info["type"], control_period, t_end=SIM_TIME)
            if result is None:
                print("  未找到可用参数。")
                continue

            model_dir = os.path.join(period_dir, safe_name(model_name))
            os.makedirs(model_dir, exist_ok=True)
            plot_path = os.path.join(model_dir, "低超调优化响应.png")
            plot_response(model_name, control_period, result, plot_path)

            summary_rows.append(
                {
                    "采样周期(s)": control_period,
                    "对象模型": model_name,
                    "控制器": result["mode"],
                    "Kp": result["Kp"],
                    "Ki": result["Ki"],
                    "Kd": result["Kd"],
                    "超调(%)": result["os"],
                    "调节时间(s)": result["ts"],
                    "上升时间(s)": result["tr"],
                    "稳态误差": result["ess"],
                    "IAE": result["iae"],
                    "评分": result["score"],
                }
            )

            print(
                f"  {result['mode']}: "
                f"Kp={result['Kp']:.4f}, Ki={result['Ki']:.4f}, Kd={result['Kd']:.4f}, "
                f"Mp={format_metric(result['os'])}%, ts={format_metric(result['ts'])}s"
            )

    if summary_rows:
        df = pd.DataFrame(summary_rows)
        csv_path = os.path.join(OUTPUT_DIR, "低超调优化汇总.csv")
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")
        print(f"\n优化完成，汇总表已保存到: {csv_path}")
    else:
        print("\n没有生成任何可用结果。")


if __name__ == "__main__":
    main()
