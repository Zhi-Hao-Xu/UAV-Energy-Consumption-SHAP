import pandas as pd
import shap  # 0.48.0
from xgboost import XGBRegressor  # 修改：使用XGBoost替代RandomForest
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt


def generate_shap_plots():
    """
    使用与 SHAP 兼容性最好的 XGBoost GPU加速模型，一劳永逸地解决所有问题。
    """
    # --- 1. 加载数据 ---
    file_path = r'F:\z_dataset\201-235.csv'

    try:
        data = pd.read_csv(file_path)
        print(f"文件从路径 '{file_path}' 加载成功。")
    except FileNotFoundError:
        print(f"错误：在指定路径 '{file_path}' 找不到文件。")
        return

    # --- 2. 准备数据 ---
    if data.shape[1] < 3:
        print("错误：数据需要至少3列。")
        return

    target_column = data.columns[1]
    feature_columns = data.columns[2:]
    X = data[feature_columns]
    y = data[target_column]

    # --- 3. 数据标准化 ---
    print("\n正在进行数据标准化...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled = pd.DataFrame(X_scaled, columns=feature_columns)
    print("数据标准化完成。")

    # 保存标准化前后的数据对比信息
    print("\n标准化前数据统计：")
    print(X.describe().loc[['mean', 'std']])
    print("\n标准化后数据统计：")
    print(X_scaled.describe().loc[['mean', 'std']])

    # --- 4. 训练新模型 ---
    # 【修改点】使用 XGBoost 并启用GPU加速
    print("\n正在训练 XGBoost GPU加速模型...")
    model = XGBRegressor(
        random_state=42,
        n_estimators=100,
        tree_method='hist',  # 使用hist方法
        device='cuda',  # 使用CUDA GPU加速
        n_jobs=-1  # 使用所有CPU核心辅助
    )
    model.fit(X_scaled, y)  # 使用标准化后的数据训练模型
    print("模型训练完成。")

    # --- 5. 计算 SHAP 值 (使用最高效的 TreeExplainer) ---
    # 使用 XGBoost 后，我们可以安全地使用速度最快的 TreeExplainer
    print("\n正在创建 SHAP TreeExplainer (速度最快)...")
    explainer = shap.TreeExplainer(model)

    print("正在计算 SHAP 值...")
    shap_values = explainer.shap_values(X_scaled, check_additivity=False)  # 使用标准化后的数据计算SHAP值

    print("\n正在计算 SHAP 交互作用值 (速度很快)...")
    shap_interaction_values = explainer.shap_interaction_values(X_scaled)  # 使用标准化后的数据计算交互值
    print("所有 SHAP 值计算完成。")

    # --- 6. 生成并保存所有 SHAP 分析图 ---
    print("\n正在生成所有图片...")

    # 获取前三个最重要的特征
    feature_importance = abs(shap_values).mean(0)
    top3_indices = feature_importance.argsort()[::-1][:3]
    top3_features = X_scaled.columns[top3_indices]
    top3_importance = feature_importance[top3_indices]

    print("前三个最重要的特征:")
    for i, (feature, importance) in enumerate(zip(top3_features, top3_importance), 1):
        print(f"{i}. {feature} (重要性: {importance:.6f})")

    # --- 新增：生成前三重要特征两两组合的依赖图 ---
    print("\n正在生成前三重要特征两两组合的SHAP依赖图...")

    # 生成所有两两组合
    combinations = []
    for i in range(len(top3_features)):
        for j in range(i + 1, len(top3_features)):
            combinations.append((top3_features[i], top3_features[j]))

    # 为每个组合生成依赖图
    for idx, (feature1, feature2) in enumerate(combinations, 1):
        print(f"生成依赖图 {idx}/{len(combinations)}: {feature1} vs {feature2}")

        # 创建图形
        plt.figure(figsize=(12, 8))

        # 生成SHAP依赖图
        # feature1作为主要特征，feature2作为交互特征
        shap.dependence_plot(
            feature1,
            shap_values,
            X_scaled,
            feature_names=feature_columns,
            interaction_index=feature2,
            show=False
        )

        plt.title(f'SHAP Dependence Plot: {feature1} (colored by {feature2})',
                  fontsize=16, fontweight='bold', pad=20)
        plt.tight_layout()

        # 保存图片
        filename = f'shap_dependence_{feature1}_vs_{feature2}.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"已保存: {filename}")
        plt.close()

        # 也可以生成反向组合（可选）
        # plt.figure(figsize=(12, 8))
        # shap.dependence_plot(
        #     feature2,
        #     shap_values,
        #     X_scaled,
        #     feature_names=feature_columns,
        #     interaction_index=feature1,
        #     show=False
        # )
        # plt.title(f'SHAP Dependence Plot: {feature2} (colored by {feature1})',
        #           fontsize=16, fontweight='bold', pad=20)
        # plt.tight_layout()
        #
        # filename = f'shap_dependence_{feature2}_vs_{feature1}.png'
        # plt.savefig(filename, dpi=300, bbox_inches='tight')
        # print(f"已保存: {filename}")
        # plt.close()

    print(f"\n已完成所有依赖图的生成！")

    # --- 7. 其他原有的SHAP图生成代码（保持原有功能）---
    # 这里可以保留您原有的其他SHAP图生成代码
    # 比如：summary_plot, force_plot, waterfall_plot等


# 运行函数
if __name__ == "__main__":
    generate_shap_plots()