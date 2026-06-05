import matplotlib.pyplot as plt
import numpy as np
import os
os.system('cls')
# 设置matplotlib支持中文和负号
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']  # 中文支持
plt.rcParams['axes.unicode_minus'] = False  # 负号显示

def plot_and_save_figs(fa_men_kai_du,data111, title, dpi=300):
    os.makedirs("output", exist_ok=True)
    plt.plot(fa_men_kai_du,data111)
    plt.title(title)
    plt.xlabel('阀门开度(单位:%)')
    plt.ylabel('流量(单位:L/min)')
    plt.savefig("output/"+title+'.png',dpi=dpi)
    # plt.show()

fa_men_kai_du = np.linspace(0, 100, 21).tolist()
ex1_data = [0,0,0,0,0,0,0,0,0,32.5,68.4,115.7,164.0,213.5,254.5,295.3,327.0,346.3,359.0,370.5,375.3]
ex2_data = [0,0,0,0,0,0,0,0,0,0,0,89.5,145,192,237.2,272.3,306.3,322,342.6,355.2,357.6]
plot_and_save_figs(fa_men_kai_du,ex1_data, '阀门2_线性特性')
plot_and_save_figs(fa_men_kai_du,ex2_data, '阀门1_线性特性')
print(fa_men_kai_du)