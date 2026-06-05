import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from numpy.polynomial import Polynomial
from scipy.optimize import brentq

import processing as pr


# ============================================================
# 1. 基本设置
# ============================================================
os.system('cls')

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

OUTPUT_DIR = Path('对象建模结果输出')
SINGLE_IMAGE_DIR = OUTPUT_DIR / '单段最终图'
SUMMARY_IMAGE_DIR = OUTPUT_DIR / '各对象汇总图'

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
SINGLE_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY_IMAGE_DIR.mkdir(parents=True, exist_ok=True)

DT = 1.0                    # 采样周期；一个点对应1 s时保持为1.0
VALVE_FULL_TIME = 23.16     # 阀门0%到100%全行程动作时间 / s
RATIO = 0.632               # 一阶惯性环节时间常数参考比例

POLY_DEGREE = 8             # 使用8次多项式拟合进行63.2%点插值
HIGH_STEADY_FIT_POINTS = 5  # 拟合时取高稳态段起点后的点数
DENSE_POINTS = 30000        # 拟合曲线绘制和求交点的精度


# ============================================================
# 2. 基础计算函数
# ============================================================
def safe_filename(text):
    """替换 Windows 文件名中不能出现的字符。"""
    return re.sub(r'[\\/:*?"<>|]', '_', text)


def calculate_tau(percent):
    """
    根据阀门全行程时间与阶跃百分比折算等效纯滞后时间。
    例如20%阶跃：tau = 23.16 * 20 / 100。
    """
    return VALVE_FULL_TIME * percent / 100.0


def calculate_k(delta_value, percent):
    """
    过程增益 K。
    阀门输入采用百分数单位，例如20%按照20计算。
    """
    return delta_value / percent


def calculate_0632_reference(delta_value, base_value):
    """
    按照原程序计算63.2%参考值：
        target = base + 0.632 * delta
    """
    return base_value + RATIO * delta_value


# ============================================================
# 3. 根据原始转折点进行8次多项式拟合
# ============================================================
def fit_curve_after_raw_corner(
    raw_data,
    corner_index,
    upper_steady_range,
    degree=POLY_DEGREE
):
    """
    起始转折点由原始曲线人工选择。
    8次多项式仅用于求63.2%点的小数位置。

    拟合区间：
        左端点：人工选择的原始转折点；
        右端点：给定高稳态段起点之后若干个采样点。
    """
    raw_data = np.asarray(raw_data, dtype=float)

    steady_start, steady_end = upper_steady_range

    left_index = int(corner_index)

    # 高稳态段已经给定，右边界自动确定，不再人工选择
    right_index = min(
        steady_end,
        steady_start + HIGH_STEADY_FIT_POINTS - 1
    )

    # 8次拟合至少需要9个数据点；
    # 若当前区间过短，则自动向高稳态段内扩展
    minimum_right_index = left_index + degree + 1

    if right_index < minimum_right_index:
        right_index = min(steady_end, minimum_right_index)

    if right_index <= left_index:
        raise ValueError('自动拟合区间无效，请重新选择原始曲线上的转折点。')

    fit_x = np.arange(left_index, right_index + 1, dtype=float)
    fit_y = raw_data[left_index:right_index + 1]

    if len(fit_x) <= degree:
        raise ValueError(
            f'从转折点到高稳态段可用数据只有 {len(fit_x)} 个，'
            f'不足以进行 {degree} 次多项式拟合。'
        )

    # Polynomial.fit 会自动缩放横坐标，适合较高次多项式拟合
    poly = Polynomial.fit(
        fit_x,
        fit_y,
        degree
    )

    x_dense = np.linspace(fit_x[0], fit_x[-1], DENSE_POINTS)
    y_dense = poly(x_dense)

    return poly, fit_x, fit_y, x_dense, y_dense


def find_0632_crossing(poly, x1, fit_end, target_value):
    """
    从原始曲线手选转折点 x1 开始，
    求8次拟合曲线第一次由下向上穿过63.2%参考值的位置。

    返回：
        x2：带小数的63.2%点横坐标；
        y2：63.2%参考值。
    """
    x_search = np.linspace(x1, fit_end, DENSE_POINTS)
    difference = poly(x_search) - target_value

    crossing = np.where(
        (difference[:-1] <= 0) &
        (difference[1:] >= 0)
    )[0]

    if len(crossing) == 0:
        raise ValueError(
            '当前8次拟合曲线在转折点之后没有穿过63.2%参考值。\n'
            '请重新选择更准确的原始转折点；'
            '若仍不合理，可适当调整 HIGH_STEADY_FIT_POINTS。'
        )

    index = int(crossing[0])

    left = float(x_search[index])
    right = float(x_search[index + 1])

    x2 = brentq(
        lambda value: float(poly(value) - target_value),
        left,
        right
    )

    return float(x2), float(target_value)


# ============================================================
# 4. 绘图函数
# ============================================================
def draw_select_corner_figure(
    ax,
    raw_data,
    display_range,
    upper_steady_range,
    base_value,
    target_value,
    case_name,
    response_name,
    include_in_model
):
    """
    显示原始响应曲线。
    用户只在该图中选择原始曲线的起始转折点。
    """
    display_start, display_end = display_range

    if display_end is None:
        display_end = len(raw_data)

    x = np.arange(display_start, display_end, dtype=float)
    y = raw_data[display_start:display_end]

    steady_start, steady_end = upper_steady_range

    ax.clear()

    ax.plot(
        x,
        y,
        linewidth=1.5,
        label='原始响应曲线'
    )

    ax.axvspan(
        steady_start,
        steady_end,
        alpha=0.10,
        label=f'已知高稳态段 {steady_start} ~ {steady_end}'
    )

    ax.axhline(
        base_value,
        linestyle='--',
        linewidth=1.1,
        label=f'初始稳态值 = {base_value:.3f}'
    )

    ax.axhline(
        target_value,
        linestyle='--',
        linewidth=1.1,
        label=f'63.2%参考值 = {target_value:.3f}'
    )

    state_text = '参与最终建模' if include_in_model else '仅查看，不参与平均'

    ax.set_title(
        f'{case_name} {response_name}：'
        f'请在原始曲线上点击起始转折点；{state_text}'
    )
    ax.set_xlabel('采样点')
    ax.set_ylabel('流量 / (L/min)')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)


def draw_final_result(ax, result):
    """
    绘制最终接受的结果：
        原始曲线；
        8次拟合曲线；
        已知高稳态区间；
        手选原始转折点；
        插值得到的63.2%点。
    """
    raw_data = result['raw_data']
    display_start, display_end = result['display_range']

    if display_end is None:
        display_end = len(raw_data)

    x = np.arange(display_start, display_end, dtype=float)
    y = raw_data[display_start:display_end]

    steady_start, steady_end = result['upper_steady_range']

    ax.clear()

    ax.plot(
        x,
        y,
        linewidth=1.3,
        label='原始响应曲线'
    )

    ax.plot(
        result['x_dense'],
        result['y_dense'],
        linewidth=2.0,
        label='8次多项式插值曲线'
    )

    ax.axvspan(
        steady_start,
        steady_end,
        alpha=0.07,
        label=f'高稳态段 {steady_start} ~ {steady_end}'
    )

    ax.axvspan(
        result['fit_start'],
        result['fit_end'],
        alpha=0.10,
        label=f"自动拟合区间 {result['fit_start']:.0f} ~ {result['fit_end']:.0f}"
    )

    ax.axvspan(
        result['x1'],
        result['x2'],
        alpha=0.17,
        label=f"T 区间 = {result['T']:.3f} s"
    )

    ax.axhline(
        result['base_value'],
        linestyle='--',
        linewidth=1.1,
        label=f"初始稳态值 = {result['base_value']:.3f}"
    )

    ax.axhline(
        result['target_value'],
        linestyle='--',
        linewidth=1.1,
        label=f"63.2%参考值 = {result['target_value']:.3f}"
    )

    # 起始转折点纵坐标取原始曲线值
    ax.scatter(
        result['x1'],
        result['y1'],
        s=78,
        zorder=4,
        label=f"原始曲线手选转折点 = {result['x1']:.0f}"
    )

    # 63.2%点横坐标由拟合插值得到，纵坐标为参考值
    ax.scatter(
        result['x2'],
        result['y2'],
        s=78,
        zorder=4,
        label=f"插值63.2%点 = {result['x2']:.3f}"
    )

    state_text = '参与建模' if result['include_in_model'] else '不参与平均'

    ax.set_title(
        f"{result['case_name']} {result['response_name']}："
        f"T = {result['T']:.3f} s，"
        f"K = {result['K']:.3f}，"
        f"{state_text}"
    )
    ax.set_xlabel('采样点')
    ax.set_ylabel('流量 / (L/min)')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)


# ============================================================
# 5. 处理单段响应：只选择原始转折点，支持重新选择
# ============================================================
def process_one_response(
    raw_data,
    case_name,
    response_name,
    display_range,
    upper_steady_range,
    base_value,
    delta_value,
    percent,
    include_in_model=True,
    dt=DT
):
    """
    处理一段阶跃响应。

    处理原则：
        1. 起始转折点由用户在原始曲线上选择；
        2. 起始转折点吸附到最近的原始采样点；
        3. 高稳态段直接使用已知区间，不再人工选择右边界；
        4. 从原始转折点到高稳态段前部进行8次多项式拟合；
        5. 63.2%点由拟合曲线与参考虚线的交点求出，可为小数；
        6. 图片保存为300 dpi。

    终端操作：
        直接回车：接受当前结果并保存；
        r + 回车：重新选择当前段的原始转折点；
        q + 回车：退出整个程序。
    """
    raw_data = np.asarray(raw_data, dtype=float)

    display_start, display_end = display_range

    if display_end is None:
        display_end = len(raw_data)

    x_display = np.arange(display_start, display_end, dtype=float)

    target_value = calculate_0632_reference(delta_value, base_value)
    final_value = base_value + delta_value

    K = calculate_k(delta_value, percent)
    tau = calculate_tau(percent)

    while True:
        # ----------------------------------------------------
        # 第一步：在原始曲线上人工选择转折点
        # ----------------------------------------------------
        fig_select, ax_select = plt.subplots(figsize=(12, 5))

        draw_select_corner_figure(
            ax=ax_select,
            raw_data=raw_data,
            display_range=display_range,
            upper_steady_range=upper_steady_range,
            base_value=base_value,
            target_value=target_value,
            case_name=case_name,
            response_name=response_name,
            include_in_model=include_in_model
        )

        plt.tight_layout()
        plt.show(block=False)
        plt.pause(0.2)

        print(f'\n========== {case_name} {response_name} ==========')
        print(f'初始稳态值：{base_value:.3f} L/min')
        print(f'最终稳态值：{final_value:.3f} L/min')
        print(f'稳态变化量：{delta_value:.3f} L/min')
        print(f'63.2%参考值：{target_value:.3f} L/min')
        print(f'已知高稳态段：{upper_steady_range[0]} ~ {upper_steady_range[1]}')
        print('请在原始响应曲线上点击一次：起始转折点。')

        click = plt.ginput(1, timeout=-1, show_clicks=True)

        plt.close(fig_select)

        if len(click) != 1:
            print('未成功选择起始转折点，请重新选择。')
            continue

        # ----------------------------------------------------
        # 起始转折点必须来自原始曲线，吸附到最近采样点
        # ----------------------------------------------------
        selected_local_index = int(
            np.argmin(np.abs(x_display - click[0][0]))
        )

        in1 = int(x_display[selected_local_index])

        if in1 >= upper_steady_range[0]:
            print('所选转折点已经进入高稳态段，请重新选择。')
            continue

        x1 = float(in1)
        y1 = float(raw_data[in1])

        print(
            f'选中的原始转折点：'
            f'x1 = {x1:.0f}，'
            f'y1 = {y1:.3f} L/min'
        )

        # ----------------------------------------------------
        # 第二步：从原始转折点开始进行8次拟合，
        #         并插值求63.2%交点
        # ----------------------------------------------------
        try:
            poly, fit_x, fit_y, x_dense, y_dense = fit_curve_after_raw_corner(
                raw_data=raw_data,
                corner_index=in1,
                upper_steady_range=upper_steady_range,
                degree=POLY_DEGREE
            )

            x2, y2 = find_0632_crossing(
                poly=poly,
                x1=x1,
                fit_end=float(fit_x[-1]),
                target_value=target_value
            )

            T = (x2 - x1) * dt

            if T <= 0:
                raise ValueError('计算得到 T <= 0，请重新选择原始转折点。')

        except ValueError as error:
            print(f'\n当前转折点无法用于计算：{error}')
            print('请重新选择原始曲线上的起始转折点。')
            continue

        # ----------------------------------------------------
        # 第三步：预览最终结果
        # ----------------------------------------------------
        result = {
            'case_name': case_name,
            'response_name': response_name,
            'include_in_model': include_in_model,
            'raw_data': raw_data,
            'display_range': display_range,
            'upper_steady_range': upper_steady_range,
            'fit_start': float(fit_x[0]),
            'fit_end': float(fit_x[-1]),
            'x_dense': x_dense,
            'y_dense': y_dense,
            'percent': percent,
            'base_value': base_value,
            'delta_value': delta_value,
            'final_value': final_value,
            'target_value': target_value,
            'x1': x1,
            'x2': x2,
            'y1': y1,
            'y2': y2,
            'T': T,
            'K': K,
            'tau': tau
        }

        fig_final, ax_final = plt.subplots(figsize=(12, 5))

        draw_final_result(ax_final, result)

        plt.tight_layout()
        plt.show(block=False)
        plt.pause(0.2)

        print('\n当前计算结果：')
        print(f'原始曲线手选转折点：x1 = {x1:.3f}，y1 = {y1:.3f} L/min')
        print(f'自动拟合区间：{fit_x[0]:.3f} ~ {fit_x[-1]:.3f}')
        print(f'插值63.2%点：x2 = {x2:.3f}，y2 = {y2:.3f} L/min')
        print(f'T = {T:.3f} s')
        print(f'K = {K:.3f} (L/min)/%')
        print(f'tau = {tau:.3f} s')

        choice = input(
            '\n直接回车：接受并保存；'
            '输入 r：重新选择当前段原始转折点；'
            '输入 q：退出程序：'
        ).strip().lower()

        if choice == 'q':
            plt.close(fig_final)
            raise SystemExit('用户终止程序。')

        if choice == 'r':
            plt.close(fig_final)
            print('当前结果已放弃，请重新选择原始转折点。')
            continue

        if choice != '':
            plt.close(fig_final)
            print('输入无效，按重新选择处理。')
            continue

        # ----------------------------------------------------
        # 第四步：接受结果并保存最终图片
        # ----------------------------------------------------
        filename = safe_filename(
            f'{case_name}_{response_name}_8次插值最终图.png'
        )

        image_path = SINGLE_IMAGE_DIR / filename

        fig_final.savefig(
            image_path,
            dpi=300,
            bbox_inches='tight'
        )

        plt.close(fig_final)

        result['image_path'] = str(image_path)

        print(f'结果已接受，最终图片已保存：{image_path.resolve()}')

        return result


# ============================================================
# 6. 表格与同对象汇总处理
# ============================================================
def result_to_row(result):
    """将单段处理结果转换成适合保存为Excel的表格行。"""
    return {
        '对象': result['case_name'],
        '响应次数': result['response_name'],
        '参与最终建模': result['include_in_model'],
        '拟合阶数': POLY_DEGREE,
        '阶跃量/%': result['percent'],
        '初始稳态值/(L/min)': result['base_value'],
        '最终稳态值/(L/min)': result['final_value'],
        '稳态变化量/(L/min)': result['delta_value'],
        '63.2%参考值/(L/min)': result['target_value'],
        '高稳态段起点': result['upper_steady_range'][0],
        '高稳态段终点': result['upper_steady_range'][1],
        '自动拟合区间起点': result['fit_start'],
        '自动拟合区间终点': result['fit_end'],
        '原始曲线手选转折点/x': result['x1'],
        '插值63.2%点/x': result['x2'],
        'T/s': result['T'],
        'K/((L/min)/%)': result['K'],
        'tau/s': result['tau'],
        '最终图片路径': result['image_path']
    }


def run_case(raw_data, case_name, percent, response_configs):
    """
    处理同一个对象的多次阶跃响应。

    include=False 的响应：
        - 仍然绘图并保存；
        - 不参与最终 T 和 K 的平均值计算。
    """
    print(f'\n\n========== 开始处理：{case_name} ==========')

    results = []

    for config in response_configs:
        result = process_one_response(
            raw_data=raw_data,
            case_name=case_name,
            response_name=config['name'],
            display_range=config['display_range'],
            upper_steady_range=config['upper_steady_range'],
            base_value=config['base'],
            delta_value=config['delta'],
            percent=percent,
            include_in_model=config.get('include', True),
            dt=DT
        )

        results.append(result)

    # --------------------------------------------------------
    # 保存当前对象的汇总图片
    # --------------------------------------------------------
    fig, axes = plt.subplots(
        len(results),
        1,
        figsize=(13, 4.8 * len(results))
    )

    if len(results) == 1:
        axes = [axes]

    for ax, result in zip(axes, results):
        draw_final_result(ax, result)

    plt.tight_layout()

    summary_image_path = SUMMARY_IMAGE_DIR / safe_filename(
        f'{case_name}_8次插值汇总图.png'
    )

    fig.savefig(
        summary_image_path,
        dpi=300,
        bbox_inches='tight'
    )

    plt.close(fig)

    # --------------------------------------------------------
    # 保存参数表并计算模型平均参数
    # --------------------------------------------------------
    result_df = pd.DataFrame([result_to_row(result) for result in results])

    valid_result = result_df[result_df['参与最终建模'] == True]

    if valid_result.empty:
        print(f'{case_name}：没有参与最终建模的有效响应。')
        return result_df

    T_mean = valid_result['T/s'].mean()
    K_mean = valid_result['K/((L/min)/%)'].mean()
    tau = calculate_tau(percent)

    print(f'\n========== {case_name} 最终模型参数 ==========')
    print(f'参与平均的有效响应次数：{len(valid_result)}')
    print(f'无延迟环节模型参数 T,K 为：{T_mean:.3f}, {K_mean:.3f}')
    print(f'有延迟环节模型参数 T,K,tau 为：{T_mean:.3f}, {K_mean:.3f}, {tau:.3f}')

    print('\n模型表达式：')
    print(f'无延迟模型：G(s) = {K_mean:.3f} / ({T_mean:.3f}s + 1)')
    print(
        f'有延迟模型：G(s) = '
        f'{K_mean:.3f} * exp(-{tau:.3f}s) / ({T_mean:.3f}s + 1)'
    )

    excel_path = OUTPUT_DIR / safe_filename(
        f'{case_name}_8次插值参数.xlsx'
    )

    result_df.to_excel(excel_path, index=False)

    print(f'参数表已保存：{excel_path.resolve()}')
    print(f'汇总图已保存：{summary_image_path.resolve()}')

    return result_df


# ============================================================
# 7. 读取 processing.py 中的原始数据
# ============================================================
d0 = np.asarray(pr.data0, dtype=float)   # 阀门2——前接转折
d1 = np.asarray(pr.data1, dtype=float)   # 阀门1——前接转折
d2 = np.asarray(pr.data2, dtype=float)   # 阀门2——前接稳态


# ============================================================
# 8. 阀门2（前接转折）
# 初始值为0，阶跃开度为20%
#
# 已知高稳态段：
# data0 第3段：20 ~ 89，平均值 = 160.064 L/min
# data0 第7段：140 ~ 259，平均值 = 160.624 L/min
# data0 第13段：355 ~ 434，平均值 = 161.180 L/min
# ============================================================
table_d0 = run_case(
    raw_data=d0,
    case_name='阀门2_前接转折',
    percent=20,
    response_configs=[
        {
            'name': '第1次',
            'display_range': (0, 90),
            'upper_steady_range': (20, 89),
            'base': 0,
            'delta': 160.064,
            'include': True
        },
        {
            'name': '第2次',
            'display_range': (105, 260),
            'upper_steady_range': (140, 259),
            'base': 0,
            'delta': 160.624,
            'include': True
        },
        {
            'name': '第3次',
            'display_range': (301, 435),
            'upper_steady_range': (355, 434),
            'base': 0,
            'delta': 161.180,
            'include': True
        }
    ]
)


# ============================================================
# 9. 阀门1（前接转折）
# 初始值为0，阶跃开度为20%
#
# data1 第1次存在中间停滞，仍保存图像但不参与平均。
#
# 已知高稳态段：
# data1 第7段：70 ~ 119，平均值 = 220.912 L/min
# data1 第13段：175 ~ 209，平均值 = 220.831 L/min
# data1 第19段：265 ~ 299，平均值 = 220.180 L/min
# ============================================================
table_d1 = run_case(
    raw_data=d1,
    case_name='阀门1_前接转折',
    percent=20,
    response_configs=[
        {
            'name': '第1次_停滞不参与平均',
            'display_range': (0, 120),
            'upper_steady_range': (70, 119),
            'base': 0,
            'delta': 220.912,
            'include': False
        },
        {
            'name': '第2次',
            'display_range': (150, 210),
            'upper_steady_range': (175, 209),
            'base': 0,
            'delta': 220.831,
            'include': True
        },
        {
            'name': '第3次',
            'display_range': (240, 300),
            'upper_steady_range': (265, 299),
            'base': 0,
            'delta': 220.180,
            'include': True
        }
    ]
)


# ============================================================
# 10. 阀门2（前接稳态）
# 初始流量约为90，阶跃开度为15%
#
# data2 第3次原始数据中间存在断点，仍保存图像但不参与平均。
#
# 已知稳态段：
# 第1次：93.613 -> 231.425
# 第2次：92.943 -> 235.245
# 第3次：87.230  -> 238.208
# ============================================================
table_d2 = run_case(
    raw_data=d2,
    case_name='阀门2_前接稳态',
    percent=15,
    response_configs=[
        {
            'name': '第1次',
            'display_range': (0, 130),
            'upper_steady_range': (75, 129),
            'base': 93.613,
            'delta': 231.425 - 93.613,
            'include': True
        },
        {
            'name': '第2次',
            'display_range': (165, 250),
            'upper_steady_range': (230, 249),
            'base': 92.943,
            'delta': 235.245 - 92.943,
            'include': True
        },
        {
            'name': '第3次_断点不参与平均',
            'display_range': (285, 489),
            'upper_steady_range': (355, 488),
            'base': 87.230,
            'delta': 238.208 - 87.230,
            'include': False
        }
    ]
)


# ============================================================
# 11. 全部结果汇总保存
# ============================================================
all_results = pd.concat(
    [table_d0, table_d1, table_d2],
    ignore_index=True
)

all_excel_path = OUTPUT_DIR / '全部对象_8次插值结果汇总.xlsx'

all_results.to_excel(
    all_excel_path,
    index=False
)

print('\n\n========== 全部对象处理完成 ==========')
print(all_results.round(3).to_string(index=False))

print(f'\n全部结果表已保存：{all_excel_path.resolve()}')
print(f'单段最终图保存目录：{SINGLE_IMAGE_DIR.resolve()}')
print(f'各对象汇总图保存目录：{SUMMARY_IMAGE_DIR.resolve()}')