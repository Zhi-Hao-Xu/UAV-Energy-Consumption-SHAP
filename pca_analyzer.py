import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def pca_simple_analysis(input_file=r'F:\z_dataset\8-60.csv', output_file='pca_results.csv'):
    """
    简化的PCA分析 - 只输出主成分得分CSV文件
    """

    # 读取数据
    df = pd.read_csv(input_file)

    # 选择数值型特征
    numeric_columns = ['weather type', 'temperature', 'visibility', 'air pressure', 'wind_speed',
                       'wind_angle', 'speed', 'payload', 'altitude',
                       'orientation_x', 'orientation_y', 'orientation_z', 'orientation_w',
                       'velocity_x', 'velocity_y', 'velocity_z',
                       'angular_x', 'angular_y', 'angular_z',
                       'linear_acceleration_x', 'linear_acceleration_y', 'linear_acceleration_z']

    available_columns = [col for col in numeric_columns if col in df.columns]

    # 提取特征数据
    X = df[available_columns]

    # 数据标准化
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 执行PCA
    pca = PCA()
    principal_components = pca.fit_transform(X_scaled)

    # 创建结果DataFrame
    pc_columns = [f'PC{i + 1}' for i in range(principal_components.shape[1])]
    pc_df = pd.DataFrame(principal_components, columns=pc_columns)

    # 添加原始时间戳
    results_df = pd.DataFrame({'time': df['time']})
    results_df = pd.concat([results_df, pc_df], axis=1)

    # 保存结果到CSV
    results_df.to_csv(output_file, index=False)

    print(f"PCA分析完成，结果已保存到: {output_file}")
    print(f"输出列: time + {len(pc_columns)}个主成分")

    return results_df


# 执行PCA分析
if __name__ == "__main__":
    pca_results = pca_simple_analysis()