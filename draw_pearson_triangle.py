import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('TkAgg')  # 或 'Qt5Agg'
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr

# 读取数据
df = pd.read_csv(r'F:\z_dataset\201-235.csv')

# 选择数值型特征进行相关性分析
numeric_columns = ['weather type', 'temperature', 'visibility', 'air pressure', 'wind_speed',
                  'wind_angle', 'speed', 'payload', 'altitude',
                  'orientation_x', 'orientation_y', 'orientation_z', 'orientation_w',
                  'velocity_x', 'velocity_y', 'velocity_z',
                  'angular_x', 'angular_y', 'angular_z',
                  'linear_acceleration_x', 'linear_acceleration_y', 'linear_acceleration_z']

# 检查哪些列实际存在于数据中
available_columns = [col for col in numeric_columns if col in df.columns]

# 提取相关数据
correlation_data = df[available_columns]

# 计算Pearson相关系数矩阵
corr_matrix = correlation_data.corr(method='pearson')

# 创建下三角矩阵（包括对角线）
mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)  # k=1表示不包括对角线
lower_triangle_matrix = corr_matrix.where(~mask, np.nan)  # 将上三角设为NaN

# 将对角线填充为1
np.fill_diagonal(lower_triangle_matrix.values, 1.0)


# 设置字体 - 西文使用Times New Roman，中文使用宋体
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'SimSun', 'DejaVu Serif']
plt.rcParams['font.sans-serif'] = ['SimSun', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


# 绘制下三角热图
plt.figure(figsize=(16, 14))

# 创建热图，只显示下三角部分
heatmap = sns.heatmap(lower_triangle_matrix,
                    annot=True,
                    fmt=".2f",
                    cmap='RdBu_r',
                    center=0,
                    square=True,
                    cbar_kws={"shrink": .8},
                    annot_kws={"size": 12})

plt.title('Pearson Correlation Matrix\n', fontsize=16, fontweight='bold', pad=20)
plt.xticks(rotation=45, ha='right', fontsize=12)
plt.yticks(rotation=0, fontsize=12)

# 调整布局
plt.tight_layout()
# plt.show()  # 注释掉这一行
plt.savefig('pearson_correlation_matrix.png', dpi=300, bbox_inches='tight')  # 添加保存图片的代码
plt.close()  # 关闭图形以释放内存

# 打印一些统计信息
print("数据统计信息:")
print(f"数据点数: {len(df)}")
print(f"时间范围: {df['time'].min():.1f} - {df['time'].max():.1f}")
print(f"分析的变量数量: {len(available_columns)}")

# 找出最强的正相关和负相关关系
corr_values = corr_matrix.unstack()
corr_values = corr_values[corr_values != 1.0]  # 排除自相关

strongest_positive = corr_values.nlargest(3)
strongest_negative = corr_values.nsmallest(3)

print("\n最强的正相关关系:")
for idx, value in strongest_positive.items():
    print(f"  {idx[0]} - {idx[1]}: {value:.3f}")

print("\n最强的负相关关系:")
for idx, value in strongest_negative.items():
    print(f"  {idx[0]} - {idx[1]}: {value:.3f}")