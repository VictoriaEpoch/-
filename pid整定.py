import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import control as ct
os.system('cls')

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

CONTROL_PERIOD = 1.0
CONTROL_PERIOD_LIST = [0.1, 0.5, 1.0, 2.0]
SETPOINT_FLOW = 1.0

# 图 4.9(b) 中的单闭环流量控制环节。当前先采用归一化增益；
# 若后续有 4-20 mA、阀位开度、流量量程，可在这里换成实际比例系数。
DA_GAIN = 1.0          # D/A：数字控制量 -> 阀位开度信号
VALVE_GAIN = 1.0       # 电子阀：阀位开度信号 -> 操作量
TRANSMITTER_GAIN = 1.0 # 流量变送器：Q1 -> 反馈信号
AD_GAIN = 1.0          # A/D：反馈信号 -> 数字反馈 Qf


# ##################################
# 待控制对象
# ##################################

# d11 阀门2_前接转折，固定起始点=[8, 24, 39]
#   一阶0.632： G(s) = 8.0311 / (4.3539s + 1)，RMSE=5.6021
#   一阶+延时：G(s) = 8.0311 * exp(-1.3833s) / (2.8781s + 1)，RMSE=3.0227        
#   二阶惯性： G(s) = 8.0311 / ((2.0560s + 1)(2.0560s + 1))，RMSE=2.2595

# d12 阀门1_前接转折，固定起始点=[10, 11]
#   一阶0.632： G(s) = 11.0253 / (3.8051s + 1)，RMSE=5.9776
#   一阶+延时：G(s) = 11.0253 * exp(-0.4639s) / (3.0853s + 1)，RMSE=4.2457       
#   二阶惯性： G(s) = 11.0253 / ((1.7185s + 1)(1.7185s + 1))，RMSE=4.0355        

# d13 阀门2_前接稳态，固定起始点=[4, 14]
#   一阶0.632： G(s) = 9.3371 / (4.6368s + 1)，RMSE=8.6946
#   一阶+延时：G(s) = 9.3371 * exp(-1.6047s) / (2.7834s + 1)，RMSE=2.4002        
#   二阶惯性： G(s) = 9.3371 / ((2.1355s + 1)(2.1355s + 1))，RMSE=3.2636

def first_order(K, T):
    """一阶无延时：G(s) = K / (T*s + 1)"""
    return ct.tf([K], [T, 1])

def first_order_delay(K, T, tau, pade_order=2):
    """
    一阶纯滞后：
        G(s) = K * exp(-tau*s) / (T*s + 1)
    用 Padé 近似表示延时。
    """
    G0 = ct.tf([K], [T, 1])
    num_delay, den_delay = ct.pade(tau, pade_order)
    G_delay = ct.tf(num_delay, den_delay)
    return G_delay * G0

def second_order_inertia(K, T1, T2):
    """二阶惯性：G(s) = K / ((T1*s + 1)(T2*s + 1))"""
    den = np.polymul([T1, 1], [T2, 1])
    return ct.tf([K], den)


# ============================================================
# d11：阀门2_前接转折
# ============================================================
G11_first = first_order(
    K=8.0311,
    T=4.3539
)

G11_delay = first_order_delay(
    K=8.0311,
    T=2.8781,
    tau=1.3833
)

G11_second = second_order_inertia(
    K=8.0311,
    T1=2.0560,
    T2=2.0560
)


# ============================================================
# d12：阀门1_前接转折
# ============================================================
G12_first = first_order(
    K=11.0253,
    T=3.8051
)

G12_delay = first_order_delay(
    K=11.0253,
    T=3.0853,
    tau=0.4639
)

G12_second = second_order_inertia(
    K=11.0253,
    T1=1.7185,
    T2=1.7185
)


# ============================================================
# d13：阀门2_前接稳态
# ============================================================
G13_first = first_order(
    K=9.3371,
    T=4.6368
)

G13_delay = first_order_delay(
    K=9.3371,
    T=2.7834,
    tau=1.6047
)

G13_second = second_order_inertia(
    K=9.3371,
    T1=2.1355,
    T2=2.1355
)

# ZN 闭环整定：通过等幅振荡寻找临界增益 Ku 和临界周期 Pu
def find_peaks_simple(y):
    """寻找输出曲线中的局部峰值位置。"""
    y = np.asarray(y, dtype=float)
    return np.where((y[1:-1] > y[:-2]) & (y[1:-1] > y[2:]))[0] + 1


def find_valleys_simple(y):
    """寻找输出曲线中的局部谷值位置。"""
    y = np.asarray(y, dtype=float)
    return np.where((y[1:-1] < y[:-2]) & (y[1:-1] < y[2:]))[0] + 1


def is_equal_amplitude(t, y, tol=0.05, n_peaks=5):
    """判断最后几个峰值是否基本等幅，并估计振荡周期 Pu。"""
    start = int(len(y) * 0.3)
    peaks = find_peaks_simple(y)
    valleys = find_valleys_simple(y)
    peaks = peaks[peaks >= start]
    valleys = valleys[valleys >= start]

    if len(peaks) < n_peaks or len(valleys) < n_peaks:
        return False, None

    peaks = peaks[-n_peaks:]
    valleys = valleys[-n_peaks:]
    high_values = y[peaks]
    low_values = y[valleys]
    amplitudes = (high_values - low_values) / 2
    amp_mean = np.mean(np.abs(amplitudes))
    if amp_mean < 1e-12:
        return False, None

    amp_error = np.max(np.abs(np.abs(amplitudes) - amp_mean) / amp_mean)
    periods = np.diff(t[peaks])
    if len(periods) == 0:
        return False, None

    Pu = np.mean(periods)
    period_error = np.max(np.abs(periods - Pu) / Pu)
    return amp_error < tol and period_error < 2 * tol, Pu


def band_to_parallel(P, Ti=np.inf, Td=0.0):
    """把比例带 P(%)、积分时间 Ti、微分时间 Td 换成并联式 Kp、Ki、Kd。"""
    Kp = 100 / P
    Ki = 0.0 if not np.isfinite(Ti) else Kp / Ti
    Kd = Kp * Td
    return Kp, Ki, Kd


def simulate_discrete_pid(Gc, Kp, Ki=0.0, Kd=0.0, control_period=CONTROL_PERIOD, t_end=120, setpoint=SETPOINT_FLOW):
    """按图 4.9(b) 的单闭环流量控制结构做离散 PID 仿真。"""
    Gd = ct.sample_system(Gc, control_period, method="zoh")
    ss = ct.ss(Gd)
    A = np.asarray(ss.A, dtype=float)
    B = np.asarray(ss.B, dtype=float)
    C = np.asarray(ss.C, dtype=float)

    n_steps = int(np.ceil(t_end / control_period)) + 1
    x = np.zeros((A.shape[0], 1))
    integral = 0.0
    e_prev = 0.0
    t_list = []
    y_list = []

    for k in range(n_steps):
        t = k * control_period
        q1 = float((C @ x).squeeze())
        q_feedback = AD_GAIN * TRANSMITTER_GAIN * q1
        e = setpoint - q_feedback
        integral += e * control_period
        derivative = (e - e_prev) / control_period if k > 0 else 0.0
        u_pid = Kp * e + Ki * integral + Kd * derivative
        valve_signal = DA_GAIN * u_pid
        plant_input = VALVE_GAIN * valve_signal
        x = A @ x + B * plant_input

        t_list.append(t)
        y_list.append(q1)
        e_prev = e

    return np.asarray(t_list), np.asarray(y_list)


def critical_method_get_pid(Gc, mode="PID", kp_start=0, kp_stop=2, kp_step=0.005, t_end=120, dt=CONTROL_PERIOD, y_limit=1e4):
    """临界比例度法：找到 Ku、Pu，再按图中表 5.1 计算 P、I、D。"""
    for kp in np.arange(kp_start, kp_stop + kp_step, kp_step):
        t, y = simulate_discrete_pid(Gc, kp, 0.0, 0.0, control_period=dt, t_end=t_end)

        if not np.all(np.isfinite(y)):
            return None

        if np.max(np.abs(y)) > y_limit:
            return None

        ok, Pu = is_equal_amplitude(t, y)
        if ok:
            Ku = kp
            Pk = 100 / Ku

            if mode == "P":
                P, Ti, Td = 2 * Pk, np.inf, 0.0
            elif mode == "PI":
                P, Ti, Td = 2.2 * Pk, 0.85 * Pu, 0.0
            elif mode == "PID":
                P, Ti, Td = 1.7 * Pk, 0.5 * Pu, 0.125 * Pu
            else:
                raise ValueError("mode 只能是 'P'、'PI' 或 'PID'")

            Kp, Ki, Kd = band_to_parallel(P, Ti, Td)
            return {
                "Ku": Ku,
                "Pu": Pu,
                "Pk": Pk,
                "P": P,
                "Ti": Ti,
                "Td": Td,
                "Kp": Kp,
                "Ki": Ki,
                "Kd": Kd,
                "t": t,
                "y": y,
            }

    return None


def get_decay_ratio(t, y):
    """计算前两个同向峰值的衰减比，并给出 Ts 和 Tτ。"""
    y = np.asarray(y, dtype=float).squeeze()
    y_final = y[-1]
    peaks = find_peaks_simple(y)

    if len(peaks) < 2:
        return None

    # 衰减曲线法看稳态值上方的同向超调峰。
    # Pade 延迟近似可能在起点附近制造小假峰，这里过滤掉。
    y_span = np.max(y) - np.min(y)
    min_peak_height = y_final + 0.02 * y_span
    peaks = peaks[y[peaks] > min_peak_height]

    if len(peaks) < 2:
        return None

    p1, p2 = peaks[0], peaks[1]
    if y[p1] <= y[p2]:
        return None

    a1 = abs(y[p1] - y_final)
    a2 = abs(y[p2] - y_final)

    if a1 < 1e-12 or a2 < 1e-12:
        return None

    rise_candidates = np.where(y[:p1 + 1] >= y_final)[0]
    if len(rise_candidates) == 0:
        Ttau = t[p1]
    else:
        cross_idx = rise_candidates[0]
        if cross_idx == 0:
            Ttau = t[0]
        else:
            t0, t1 = t[cross_idx - 1], t[cross_idx]
            y0, y1 = y[cross_idx - 1], y[cross_idx]
            Ttau = t0 + (y_final - y0) * (t1 - t0) / (y1 - y0)

    return {
        "ratio": a1 / a2,
        "Ts": t[p2] - t[p1],
        "Ttau": Ttau,
        "peak1": p1,
        "peak2": p2,
    }


def decay_curve_get_pid(Gc, decay_ratio=4, mode="PID", kp_start=0.001, kp_stop=2, kp_step=0.001, t_end=120, dt=CONTROL_PERIOD):
    """衰减曲线法：找到 4:1 或 10:1 衰减曲线，再按图中表 5.2 计算 P、I、D。"""
    best = None

    for kp in np.arange(kp_start, kp_stop + kp_step, kp_step):
        t, y = simulate_discrete_pid(Gc, kp, 0.0, 0.0, control_period=dt, t_end=t_end)

        if not np.all(np.isfinite(y)):
            continue

        info = get_decay_ratio(t, y)
        if info is None:
            continue

        error = abs(np.log(info["ratio"]) - np.log(decay_ratio))
        if best is None or error < best["error"]:
            best = {"error": error, "kp": kp, "t": t, "y": y, **info}

    if best is None:
        return None

    Ps = 100 / best["kp"]

    if decay_ratio == 4:
        T_use = best["Ts"]
        if mode == "P":
            P, Ti, Td = Ps, np.inf, 0.0
        elif mode == "PI":
            P, Ti, Td = 1.2 * Ps, 0.5 * T_use, 0.0
        elif mode == "PID":
            P, Ti, Td = 0.8 * Ps, 0.3 * T_use, 0.1 * T_use
        else:
            raise ValueError("mode 只能是 'P'、'PI' 或 'PID'")
    elif decay_ratio == 10:
        T_use = best["Ttau"]
        if mode == "P":
            P, Ti, Td = Ps, np.inf, 0.0
        elif mode == "PI":
            P, Ti, Td = 1.2 * Ps, 2 * T_use, 0.0
        elif mode == "PID":
            P, Ti, Td = 0.8 * Ps, 1.2 * T_use, 0.4 * T_use
        else:
            raise ValueError("mode 只能是 'P'、'PI' 或 'PID'")
    else:
        raise ValueError("decay_ratio 只能是 4 或 10")

    Kp, Ki, Kd = band_to_parallel(P, Ti, Td)
    return {
        "decay_ratio": best["ratio"],
        "Ps": Ps,
        "P": P,
        "Ts": best["Ts"],
        "Ttau": best["Ttau"],
        "Ti": Ti,
        "Td": Td,
        "Kp": Kp,
        "Ki": Ki,
        "Kd": Kd,
        "t": best["t"],
        "y": best["y"],
        "peak1": best["peak1"],
        "peak2": best["peak2"],
    }


def critical_method_get_all_pid(Gc, kp_start=0, kp_stop=2, kp_step=0.005, t_end=120, dt=CONTROL_PERIOD, y_limit=1e4):
    """临界比例度法：一次搜索 Ku、Pu，然后生成 P/PI/PID 三种控制器参数。"""
    base = critical_method_get_pid(Gc, mode="PID", kp_start=kp_start, kp_stop=kp_stop, kp_step=kp_step, t_end=t_end, dt=dt, y_limit=y_limit)
    if base is None:
        return None, {"P": None, "PI": None, "PID": None}

    Ku = base["Ku"]
    Pu = base["Pu"]
    Pk = base["Pk"]
    params = {}

    formulas = {
        "P": (2 * Pk, np.inf, 0.0),
        "PI": (2.2 * Pk, 0.85 * Pu, 0.0),
        "PID": (1.7 * Pk, 0.5 * Pu, 0.125 * Pu),
    }

    for mode, (P, Ti, Td) in formulas.items():
        Kp, Ki, Kd = band_to_parallel(P, Ti, Td)
        params[mode] = {
            "Ku": Ku,
            "Pu": Pu,
            "Pk": Pk,
            "P": P,
            "Ti": Ti,
            "Td": Td,
            "Kp": Kp,
            "Ki": Ki,
            "Kd": Kd,
            "t": base["t"],
            "y": base["y"],
        }

    return base, params


def decay_curve_get_all_pid(Gc, decay_ratio=4, kp_start=0.001, kp_stop=2, kp_step=0.001, t_end=120, dt=CONTROL_PERIOD):
    """衰减曲线法：一次搜索衰减曲线，然后生成 P/PI/PID 三种控制器参数。"""
    base = decay_curve_get_pid(Gc, decay_ratio=decay_ratio, mode="PID", kp_start=kp_start, kp_stop=kp_stop, kp_step=kp_step, t_end=t_end, dt=dt)
    if base is None:
        return None, {"P": None, "PI": None, "PID": None}

    Ps = base["Ps"]
    params = {}

    if decay_ratio == 4:
        Ts = base["Ts"]
        formulas = {
            "P": (Ps, np.inf, 0.0),
            "PI": (1.2 * Ps, 0.5 * Ts, 0.0),
            "PID": (0.8 * Ps, 0.3 * Ts, 0.1 * Ts),
        }
    elif decay_ratio == 10:
        Ttau = base["Ttau"]
        formulas = {
            "P": (Ps, np.inf, 0.0),
            "PI": (1.2 * Ps, 2 * Ttau, 0.0),
            "PID": (0.8 * Ps, 1.2 * Ttau, 0.4 * Ttau),
        }
    else:
        raise ValueError("decay_ratio 只能是 4 或 10")

    for mode, (P, Ti, Td) in formulas.items():
        Kp, Ki, Kd = band_to_parallel(P, Ti, Td)
        params[mode] = {
            "decay_ratio": base["decay_ratio"],
            "Ps": Ps,
            "P": P,
            "Ts": base["Ts"],
            "Ttau": base["Ttau"],
            "Ti": Ti,
            "Td": Td,
            "Kp": Kp,
            "Ki": Ki,
            "Kd": Kd,
            "t": base["t"],
            "y": base["y"],
            "peak1": base["peak1"],
            "peak2": base["peak2"],
        }

    return base, params


def make_pid_controller(result):
    """用并联式 Kp、Ki、Kd 构造控制器。"""
    Kp = result["Kp"]
    Ki = result["Ki"]
    Kd = result["Kd"]

    if abs(Ki) < 1e-12 and abs(Kd) < 1e-12:
        return ct.tf([Kp], [1])
    if abs(Kd) < 1e-12:
        return ct.tf([Kp, Ki], [1, 0])
    return ct.tf([Kd, Kp, Ki], [1, 0])


def direct_synthesis_pi_all(K, T, lambda_multipliers=(0.05, 0.1, 0.3)):
    """纯一阶无延时对象的直接综合法 PI 参数。"""
    results = {}
    for multiplier in lambda_multipliers:
        lam = multiplier * T
        Kp = T / (K * lam)
        Ti = T
        Ki = Kp / Ti
        results[f"PI λ={multiplier}T"] = {
            "lambda": lam,
            "Ti": Ti,
            "Td": 0.0,
            "Kp": Kp,
            "Ki": Ki,
            "Kd": 0.0,
        }
    return results


def print_pid_group(title, results):
    print(title)
    print("控制器\tKp\t\tKi\t\tKd")
    for mode, result in results.items():
        if result is None:
            print(f"{mode}\t未找到")
        else:
            print(f"{mode}\t{result['Kp']:.4f}\t\t{result['Ki']:.4f}\t\t{result['Kd']:.4f}")
    print()


def safe_name(name):
    return name.replace(":", "_").replace("/", "_").replace("\\", "_").replace(" ", "_")


def response_metrics(t, y, target_value=1.0):
    """计算稳态误差、调节时间、超调量、上升时间。"""
    y = np.asarray(y, dtype=float).squeeze()
    target_value = float(target_value)
    scale = max(abs(target_value), 1e-9)
    steady_error = abs(target_value - y[-1])
    overshoot = max(0.0, (np.max(y) - target_value) / scale * 100)

    y10 = 0.1 * target_value
    y90 = 0.9 * target_value
    rise_time = np.nan
    if target_value > 0:
        idx10 = np.where(y >= y10)[0]
        idx90 = np.where(y >= y90)[0]
        if len(idx10) > 0 and len(idx90) > 0:
            rise_time = t[idx90[0]] - t[idx10[0]]

    band = 0.02 * scale
    outside = np.where(np.abs(y - target_value) > band)[0]
    settling_time = 0.0 if len(outside) == 0 else np.nan
    if len(outside) > 0 and outside[-1] < len(t) - 1:
        settling_time = t[outside[-1] + 1]

    return {
        "ess": steady_error,
        "ts": settling_time,
        "os": overshoot,
        "tr": rise_time,
    }


def format_metric(value):
    return "未定" if not np.isfinite(value) else f"{value:.3g}"


def plot_pid_group(title, results, Gc, t_plot, save_path, control_period=CONTROL_PERIOD):
    plt.figure(figsize=(8, 5))
    metric_lines = []

    for mode, result in results.items():
        if result is None:
            continue

        t, y = simulate_discrete_pid(
            Gc,
            result["Kp"],
            result["Ki"],
            result["Kd"],
            control_period=control_period,
            t_end=t_plot[-1]
        )
        plt.step(t, y, where="post", label=f"{mode} 控制")

        metrics = response_metrics(t, y, target_value=SETPOINT_FLOW)
        metric_lines.append(
            f"{mode}: ess={format_metric(metrics['ess'])}, "
            f"ts={format_metric(metrics['ts'])}, "
            f"Mp={format_metric(metrics['os'])}%, "
            f"tr={format_metric(metrics['tr'])}"
        )

    plt.title(title)
    plt.xlabel("时间")
    plt.ylabel("被控流量 Q1")
    plt.xlim(0, 30)
    plt.grid(True, alpha=0.3)
    plt.legend()
    if metric_lines:
        plt.gca().text(
            0.02, 0.02, "\n".join(metric_lines),
            transform=plt.gca().transAxes,
            fontsize=9,
            va="bottom",
            bbox=dict(facecolor="white", alpha=0.75, edgecolor="gray")
        )
    plt.tight_layout()
    plt.savefig(save_path, dpi=160)
    plt.close()


def plot_tuning_basis(title, result, save_path, mark_decay_peaks=False):
    """画整定依据曲线：等幅振荡、4:1 衰减、10:1 衰减。"""
    if result is None:
        return

    plt.figure(figsize=(8, 5))
    plt.plot(result["t"], result["y"], label=title)

    if mark_decay_peaks:
        plt.scatter(
            result["t"][[result["peak1"], result["peak2"]]],
            result["y"][[result["peak1"], result["peak2"]]],
            color="red",
            label="计算衰减比的两个峰值"
        )

    plt.title(title)
    plt.xlabel("时间")
    plt.ylabel("被控流量 Q1")
    plt.xlim(0, 30)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=160)
    plt.close()


modes = ["P", "PI", "PID"]
output_dir = "PID整定结果图"
os.makedirs(output_dir, exist_ok=True)

print(f"当前仿真结构：Qs -> PID -> D/A -> 电子阀 -> 流量对象 -> 流量变送器 -> A/D -> Qf")
print(f"设定流量 Qs = {SETPOINT_FLOW:.3f}")
print(f"控制周期将分别取：{CONTROL_PERIOD_LIST}")

models = [
    {"name": "G11_一阶无延时", "type": "first", "G": G11_first, "K": 8.0311, "T": 4.3539},
    {"name": "G11_一阶加延时", "type": "delay", "G": G11_delay},
    {"name": "G11_二阶惯性", "type": "second", "G": G11_second},
    {"name": "G12_一阶无延时", "type": "first", "G": G12_first, "K": 11.0253, "T": 3.8051},
    {"name": "G12_一阶加延时", "type": "delay", "G": G12_delay},
    {"name": "G12_二阶惯性", "type": "second", "G": G12_second},
    {"name": "G13_一阶无延时", "type": "first", "G": G13_first, "K": 9.3371, "T": 4.6368},
    {"name": "G13_一阶加延时", "type": "delay", "G": G13_delay},
    {"name": "G13_二阶惯性", "type": "second", "G": G13_second},
]

for control_period in CONTROL_PERIOD_LIST:
    print(f"\n========== 控制周期 T = {control_period:.3f} s ==========")
    t_plot = np.arange(0, 30 + control_period, control_period)
    period_dir = os.path.join(output_dir, f"T_{control_period:g}s")
    os.makedirs(period_dir, exist_ok=True)

    for model_info in models:
        model_name = model_info["name"]
        model_type = model_info["type"]
        model = model_info["G"]

        print(f"\n开始处理 {model_name} ...")
        model_dir = os.path.join(period_dir, safe_name(model_name))
        os.makedirs(model_dir, exist_ok=True)

        if model_type == "first":
            print("  一阶无延时模型：使用直接综合法，不调用 ZN 法和衰减曲线法。")
            direct_results = direct_synthesis_pi_all(model_info["K"], model_info["T"])
            print_pid_group(f"{model_name} - 直接综合法 PI 参数（并联式）：", direct_results)
            plot_pid_group(
                f"{model_name} - T={control_period:g}s - 直接综合法 PI 闭环响应",
                direct_results,
                model,
                t_plot,
                os.path.join(model_dir, "01_直接综合法PI闭环响应.png"),
                control_period=control_period
            )
            print(f"  {model_name} 图像已保存到：{model_dir}")
            continue

        if model_type == "second":
            print("  二阶惯性模型：不调用临界比例度法，只使用衰减曲线法。")
            print("  计算 4:1 衰减曲线法...")
            decay_4_base, decay_4_results = decay_curve_get_all_pid(model, decay_ratio=4, dt=control_period)

            print("  计算 10:1 衰减曲线法...")
            decay_10_base, decay_10_results = decay_curve_get_all_pid(model, decay_ratio=10, dt=control_period)

            print_pid_group(f"{model_name} - 4:1 衰减曲线法参数（并联式）：", decay_4_results)
            print_pid_group(f"{model_name} - 10:1 衰减曲线法参数（并联式）：", decay_10_results)

            plot_tuning_basis(
                f"{model_name} - T={control_period:g}s - 4比1衰减曲线",
                decay_4_base,
                os.path.join(model_dir, "01_4比1衰减曲线.png"),
                mark_decay_peaks=True
            )
            plot_tuning_basis(
                f"{model_name} - T={control_period:g}s - 10比1衰减曲线",
                decay_10_base,
                os.path.join(model_dir, "02_10比1衰减曲线.png"),
                mark_decay_peaks=True
            )
            plot_pid_group(
                f"{model_name} - T={control_period:g}s - 4比1衰减曲线法闭环响应",
                decay_4_results,
                model,
                t_plot,
                os.path.join(model_dir, "03_4比1衰减曲线法闭环响应.png"),
                control_period=control_period
            )
            plot_pid_group(
                f"{model_name} - T={control_period:g}s - 10比1衰减曲线法闭环响应",
                decay_10_results,
                model,
                t_plot,
                os.path.join(model_dir, "04_10比1衰减曲线法闭环响应.png"),
                control_period=control_period
            )
            print(f"  {model_name} 图像已保存到：{model_dir}")
            continue

        print("  计算临界比例度法...")
        critical_base, critical_results = critical_method_get_all_pid(model, dt=control_period)

        print("  计算 4:1 衰减曲线法...")
        decay_4_base, decay_4_results = decay_curve_get_all_pid(model, decay_ratio=4, dt=control_period)

        print("  计算 10:1 衰减曲线法...")
        decay_10_base, decay_10_results = decay_curve_get_all_pid(model, decay_ratio=10, dt=control_period)

        print_pid_group(f"{model_name} - 临界比例度法参数（并联式）：", critical_results)
        print_pid_group(f"{model_name} - 4:1 衰减曲线法参数（并联式）：", decay_4_results)
        print_pid_group(f"{model_name} - 10:1 衰减曲线法参数（并联式）：", decay_10_results)

        plot_tuning_basis(
            f"{model_name} - T={control_period:g}s - 等幅振荡曲线",
            critical_base,
            os.path.join(model_dir, "01_等幅振荡曲线.png")
        )
        plot_tuning_basis(
            f"{model_name} - T={control_period:g}s - 4比1衰减曲线",
            decay_4_base,
            os.path.join(model_dir, "02_4比1衰减曲线.png"),
            mark_decay_peaks=True
        )
        plot_tuning_basis(
            f"{model_name} - T={control_period:g}s - 10比1衰减曲线",
            decay_10_base,
            os.path.join(model_dir, "03_10比1衰减曲线.png"),
            mark_decay_peaks=True
        )

        plot_pid_group(
            f"{model_name} - T={control_period:g}s - 临界比例度法闭环响应",
            critical_results,
            model,
            t_plot,
            os.path.join(model_dir, "04_临界比例度法闭环响应.png"),
            control_period=control_period
        )
        plot_pid_group(
            f"{model_name} - T={control_period:g}s - 4比1衰减曲线法闭环响应",
            decay_4_results,
            model,
            t_plot,
            os.path.join(model_dir, "05_4比1衰减曲线法闭环响应.png"),
            control_period=control_period
        )
        plot_pid_group(
            f"{model_name} - T={control_period:g}s - 10比1衰减曲线法闭环响应",
            decay_10_results,
            model,
            t_plot,
            os.path.join(model_dir, "06_10比1衰减曲线法闭环响应.png"),
            control_period=control_period
        )

        print(f"  {model_name} 图像已保存到：{model_dir}")

print(f"\n全部处理完成，结果图保存在：{output_dir}")
