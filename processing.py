import numpy as np
import pandas as pd
import os 
import matplotlib.pyplot as plt
# 设置matplotlib支持中文和负号
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']  # 中文支持
plt.rcParams['axes.unicode_minus'] = False  # 负号显示
os.system("cls")
os.makedirs("output", exist_ok=True)

def plot_and_save_figs(data111, title, dpi=300):

    plt.figure(figsize=(12, 5))
    plt.plot(data111)
    plt.title(title)
    plt.xlabel('时间(单位:s)')
    plt.ylabel('流量(单位:L/min)')
    plt.savefig("output/"+title+'.png',dpi=dpi)
    # plt.show()


path0 = '原始数据\统计数据0.xlsx'
df = pd.read_excel(path0, engine='openpyxl')

# 先看看表头
print(df.head())
# 要的数据：
# 第一段：10:11:00-10:13:08
# 索引：(25-126)
# 第二段：10:45:07-10:51:09 ; 10:16:56-10:23:34
# 索引：(2044-2407)-1 ; (353-752)-1 
# 第三段：11:29:44-11:38:14
# 索引：(4721-5232)-1

data = df['通道01(L/min)'].tolist()
data0 = data[25:126] + data[353:752] 
data1 =  data[2044:2407]
data2 = data[4721:5066] + data[5088:5232]

plot_and_save_figs(data0, '阀门2_前接转折')
plot_and_save_figs(data1, '阀门1_前接转折')
plot_and_save_figs(data2, '阀门2_前接稳态')

# 然后是两个线性区曲线绘制
# 索引:1594-1996
data3 = data[1594:1996]
plot_and_save_figs(data3, '阀门1_线性区_时域数据记录')

df = pd.read_excel( '原始数据\阀门2线性区实验数据.xlsx', engine='openpyxl')
data = df['通道01(L/min)'].tolist()
# 1329-1674
data4 = data[1329:1674]
plot_and_save_figs(data4, '阀门2_线性区_时域数据记录')
# 关闭所有已创建的图形，避免导入时弹出
plt.close('all')