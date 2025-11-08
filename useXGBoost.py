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
    file_path = r'F:\z_dataset\68-87.csv'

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
    shap_values = explainer.shap_values(X_scaled, check_additivity=False)    # 使用标准化后的数据计算SHAP值

    print("\n正在计算 SHAP 交互作用值 (速度很快)...")
    shap_interaction_values = explainer.shap_interaction_values(X_scaled)  # 使用标准化后的数据计算交互值
    print("所有 SHAP 值计算完成。")

    # --- 6. 生成并保存所有 SHAP 分析图 ---
    print("\n正在生成所有图片...")
    expected_value = explainer.expected_value

    # 图1：特征重要性条形图
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_scaled, plot_type="bar", show=False)
    plt.title("SHAP Feature Importance (Bar) - Standardized Data")
    plt.tight_layout()
    plt.savefig("shap_feature_importance_bar.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("图1：特征重要性排序图已保存。")

    # 图2：依赖图
    top_feature_name = X_scaled.columns[abs(shap_values).mean(0).argmax()]
    plt.figure()
    shap.dependence_plot(top_feature_name, shap_values, X_scaled, show=False)
    plt.title(f"SHAP Dependence Plot for '{top_feature_name}' - Standardized Data")
    plt.tight_layout()
    plt.savefig("shap_dependence_plot.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("图2：依赖图已保存。")

    # 图3：力图
    plt.figure()
    shap.force_plot(expected_value, shap_values[0, :], X_scaled.iloc[0, :], matplotlib=True, show=False,
                    text_rotation=30)
    plt.title("SHAP Force Plot for First Prediction - Standardized Data")
    plt.savefig("shap_force_plot.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("图3：力图已保存。")

    # 图4：摘要图（Beeswarm）
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_scaled, cmap='Spectral', show=False)
    plt.title("SHAP Summary Plot (Beeswarm) - Standardized Data")
    plt.tight_layout()
    plt.savefig("shap_summary_plot_beeswarm.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("图4：摘要图（Beeswarm）已保存。")

    # 图5：SHAP 交互作用值摘要图
    plt.figure(figsize=(15, 8))  # 增加图形尺寸
    shap.summary_plot(shap_interaction_values, X_scaled, show=False)
    # 调整标题位置和样式 - 居中
    plt.figtext(0.5, 1.02, "SHAP Interaction Value Summary Plot - Standardized Data",
                ha='center',  # 水平对齐为居中
                va='bottom',  # 垂直对齐为底部
                fontsize=plt.rcParams['axes.titlesize'],
                fontweight=plt.rcParams['axes.titleweight'])
    plt.subplots_adjust(top=0.8)  # 进一步调整顶部边距
    plt.tight_layout()
    plt.savefig("shap_interaction_summary_plot.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("图5：SHAP 交互作用值摘要图已保存。")

    # 图6：SHAP 热图
    shap_values_expl = shap.Explanation(
        shap_values,
        base_values=explainer.expected_value,
        feature_names=X_scaled.columns.tolist()
    )
    plt.figure(figsize=(12, 10))
    shap.plots.heatmap(shap_values_expl, show=False)
    plt.title("SHAP Heatmap - Standardized Data")
    plt.tight_layout()
    plt.savefig("shap_heatmap.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("图6：SHAP热图已保存为 shap_heatmap.png")

    # 可选：保存标准化后的数据
    # data_scaled = data.copy()
    # data_scaled[feature_columns] = X_scaled
    # data_scaled.to_csv("standardized_data.csv", index=False)
    # print("\n标准化后的数据已保存为 'standardized_data.csv'")

    print("\n所有图片均已成功生成！")


if __name__ == '__main__':
    generate_shap_plots()