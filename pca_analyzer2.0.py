import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def pca_with_cvcr_analysis(input_file=r'F:\z_dataset\201-235.csv',
                           pca_output_file='pca_results.csv',
                           cvcr_output_file='cvcr_statistics.csv',
                           threshold=0.95):
    """
    PCA分析并计算CVCR，输出达到阈值的特征统计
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

    # 计算累计方差贡献率(CVCR)
    explained_variance_ratio = pca.explained_variance_ratio_
    cumulative_variance = np.cumsum(explained_variance_ratio)

    # 创建主成分得分结果
    pc_columns = [f'PC{i + 1}' for i in range(principal_components.shape[1])]
    pc_df = pd.DataFrame(principal_components, columns=pc_columns)

    # 添加原始时间戳
    results_df = pd.DataFrame({'time': df['time']})
    results_df = pd.concat([results_df, pc_df], axis=1)

    # 保存主成分得分到CSV
    results_df.to_csv(pca_output_file, index=False)

    # 创建CVCR统计结果
    cvcr_stats = []
    n_components_95 = None

    for i, (var_ratio, cum_var) in enumerate(zip(explained_variance_ratio, cumulative_variance)):
        cvcr_stats.append({
            'Principal_Component': f'PC{i + 1}',
            'Variance_Explained_Ratio': var_ratio,
            'Cumulative_Variance_Contribution_Ratio_(CVCR)': cum_var,
            'Meets_Threshold': 'Yes' if cum_var >= threshold else 'No'
        })

        if cum_var >= threshold and n_components_95 is None:
            n_components_95 = i + 1

    cvcr_df = pd.DataFrame(cvcr_stats)

    # 保存CVCR统计到CSV
    cvcr_df.to_csv(cvcr_output_file, index=False)

    # 输出关键信息
    print(f"PCA分析完成!")
    print(f"主成分得分已保存到: {pca_output_file}")
    print(f"CVCR统计已保存到: {cvcr_output_file}")
    print(f"\n关键统计信息:")
    print(f"- 总特征数: {len(available_columns)}")
    print(f"- 达到CVCR≥{threshold}所需主成分数: {n_components_95}")
    print(f"- 维度缩减率: {(1 - n_components_95 / len(available_columns)) * 100:.1f}%")
    print(f"- 前3个主成分解释方差: {cumulative_variance[2]:.3f} ({cumulative_variance[2]:.1%})")

    return results_df, cvcr_df, n_components_95


# 执行PCA分析
if __name__ == "__main__":
    pca_results, cvcr_stats, n_components = pca_with_cvcr_analysis()

    # 显示CVCR统计前几行
    print(f"\nCVCR统计示例:")
    print(cvcr_stats.head(10))