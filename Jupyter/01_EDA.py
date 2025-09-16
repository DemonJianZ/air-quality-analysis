import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

sns.set(style="whitegrid")

# 文件路径（请根据你自己的目录结构调整）
fn = "../data/raw/AirQuality.csv"  # 假设你把这个文件命名为 AirQualityUCI.csv

# 读取数据
df = pd.read_csv(fn, sep=';', decimal=',')  
# 注意：这个数据集的分隔符是分号 ; 小数点是逗号 ,。如果你是从 UCI 下载的原始 CSV，需要设置这些。

# 查看列名 & 数据
print("Columns:", df.columns.tolist())
print(df.head())
print(df.info())

# 替换缺失值标记 -200 为 NaN
df = df.replace(-200.0, np.nan)

# 将 Date 和 Time 合并成 datetime
# 第一步先 strip 空格（Date／Time 前后可能有空格）
df['Date'] = df['Date'].str.strip()
df['Time'] = df['Time'].str.strip()

# 创建 datetime 列
df['datetime'] = pd.to_datetime(df['Date'] + ' ' + df['Time'], format="%d/%m/%Y %H.%M.%S", errors='coerce')

# 排序 & 重设索引
df = df.sort_values('datetime').reset_index(drop=True)

# 可选：设 datetime 为索引
df = df.set_index('datetime')

# 丢掉原始 Date／Time 列（如果需要）
df = df.drop(columns=['Date', 'Time'])

# 简单统计 & 缺失值情况
print("缺失值比例：")
print(df.isnull().mean().round(4) * 100)  # 百分比

# 目标变量设定：以 NO2(GT) 或 CO(GT) 或者其他污染物为预测目标之一
target_col = 'NO2(GT)'

# 趋势图：目标随时间变化
plt.figure(figsize=(14,5))
df[target_col].plot(title=f"{target_col} over time", color='steelblue')
plt.ylabel(f"{target_col} (units)")
plt.xlabel("Datetime")
plt.tight_layout()
plt.savefig("../reports/figures/no2_trend_overall.png")
plt.show()

# 周期性分析：按小时平均
hourly_avg = df.groupby(df.index.hour)[target_col].mean()

plt.figure(figsize=(10,5))
sns.barplot(x=hourly_avg.index, y=hourly_avg.values, palette="viridis")
plt.xlabel("Hour of Day")
plt.ylabel(f"Average {target_col}")
plt.title(f"Average {target_col} by Hour of Day")
plt.tight_layout()
plt.savefig("../reports/figures/no2_hourly_cycle.png")
plt.show()

# 周期性分析：按月平均
monthly_avg = df.groupby(df.index.month)[target_col].mean()

plt.figure(figsize=(10,5))
sns.barplot(x=monthly_avg.index, y=monthly_avg.values, palette="magma")
plt.xlabel("Month")
plt.ylabel(f"Average {target_col}")
plt.title(f"Average {target_col} by Month")
plt.tight_layout()
plt.savefig("../reports/figures/no2_monthly_cycle.png")
plt.show()

# 相关性分析：温度 / 湿度 /绝对湿度 与 预测目标之间的相关性
# 先选这些列 + 目标列，并 dropna
corr_df = df[[target_col, 'T', 'RH', 'AH']].dropna()
corr_matrix = corr_df.corr()

plt.figure(figsize=(6,5))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap='coolwarm')
plt.title(f"Correlation Matrix (including {target_col}, Temp, RH, AH)")
plt.tight_layout()
plt.savefig("../reports/figures/corr_matrix_temp_rh_ah.png")
plt.show()