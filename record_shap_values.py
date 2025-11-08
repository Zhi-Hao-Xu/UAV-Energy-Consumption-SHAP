import pandas as pd
import shap  # 0.48.0
from xgboost import XGBRegressor  # 修改：使用XGBoost替代RandomForest
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import numpy as np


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

    # 对目标变量也进行标准化
    y_scaler = StandardScaler()
    y_scaled = y_scaler.fit_transform(y.values.reshape(-1, 1)).flatten()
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
    model.fit(X_scaled, y_scaled)  # 使用标准化后的数据训练模型
    print("模型训练完成。")

    # --- 5. 计算预测值 ---
    print("\n正在计算预测值...")
    y_pred_scaled = model.predict(X_scaled)  # 使用标准化后的数据进行预测

    # 对预测值进行逆标准化
    y_pred = y_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()

    # 保存预测值（使用逆标准化后的值）
    predictions_df = pd.DataFrame({
        'actual': y,
        'predicted': y_pred
    })
    predictions_df.to_csv("predictions.csv", index=False, encoding='utf-8-sig')
    print("预测值已保存至 'predictions.csv'")

    # --- 6. 计算 SHAP 值 (使用最高效的 TreeExplainer) ---
    # 使用 XGBoost 后，我们可以安全地使用速度最快的 TreeExplainer
    print("\n正在创建 SHAP TreeExplainer (速度最快)...")
    explainer = shap.TreeExplainer(model)

    print("正在计算 SHAP 值...")
    shap_values = explainer.shap_values(X_scaled, check_additivity=False)    # 使用标准化后的数据计算SHAP值

    print("\n正在计算 SHAP 交互作用值 (速度很快)...")
    shap_interaction_values = explainer.shap_interaction_values(X_scaled)  # 使用标准化后的数据计算交互值
    print("所有 SHAP 值计算完成。")


if __name__ == '__main__':
    generate_shap_plots()
