import pandas as pd
import numpy as np
import os
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import matplotlib.pyplot as plt
import matplotlib
from sklearn.preprocessing import MinMaxScaler
import xgboost as xgb
import shap
import pickle  # 用于保存和加载模型

# 👇 1. 设置 matplotlib 使用支持中文的字体
matplotlib.rcParams['font.sans-serif'] = ['SimHei']  # 或 ['Microsoft YaHei']
matplotlib.rcParams['axes.unicode_minus'] = False  # 正常显示负号

# -------------------------- 仅需修改这里的测试集路径 --------------------------
TEST_DATA_PATH = r'C:\Users\93451\Desktop\H\python\test3.xlsx'  # 测试集文件路径（含ID、特征、目标值）
# -----------------------------------------------------------------------------

# 结果子文件夹路径（与训练代码保持一致）
output_dir = r'C:\Users\93451\Desktop\H\python\results2'  # 子文件夹路径
if not os.path.exists(output_dir):
    os.makedirs(output_dir)  # 确保结果文件夹存在
print(f"✅ 所有输出结果将保存到文件夹: {output_dir}")

# 2. 读取测试集数据（核心：仅用上面定义的单一路径，包含ID、特征、目标值）
test_df = pd.read_excel(TEST_DATA_PATH)
# 保存原始测试数据（包含IID和原始因子值）用于后续匹配（直接用同一测试集路径，避免混乱）
test_original = pd.read_excel(TEST_DATA_PATH).copy()

# 4. 删除第一列 ID（假设是ID列）
test_df = test_df.drop(columns=test_df.columns[0])

# 5. 分离特征与目标变量
X_test = test_df.iloc[:, :-1]
y_test = test_df.iloc[:, -1]

# 加载归一化器（修正：scaler.pkl在results文件夹，不是results2，这里改路径）
scaler_path = r'C:\Users\93451\Desktop\H\python\results\scaler.pkl'  # 关键修正：指向训练生成scaler的路径
with open(scaler_path, 'rb') as f:
    scaler = pickle.load(f)
print(f"✅ 已从 {scaler_path} 加载归一化器")

# 对测试集特征进行归一化
X_test_scaled = scaler.transform(X_test)

# 转换为带特征名的DataFrame
feature_names = test_df.columns[:-1]
X_test = pd.DataFrame(X_test_scaled, columns=feature_names)

# 加载模型权重（路径正确，无需修改）
model_path = r'C:\Users\93451\Desktop\H\python\results\xgb_model.pkl'
with open(model_path, 'rb') as f:
    xgb_model = pickle.load(f)
print(f"✅ 已从 {model_path} 加载模型权重")

# 7. 模型预测
y_pred = xgb_model.predict(X_test)

# 8. 模型评估
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
print(f"✅ 均方误差 MSE: {mse:.4f}")
print(f"✅ 平均绝对误差 MAE: {mae:.4f}")
print(f"✅ 决定系数 R²: {r2:.4f}")

# 9. 目标值与预测值对比折线图
plt.figure(figsize=(12, 6))
x_indices = range(len(y_test))
plt.plot(x_indices, y_test, 'b-', label='真实值')
plt.plot(x_indices, y_pred, 'r--', label='预测值')
plt.title('目标值与预测值对比')
plt.xlabel('样本索引')
plt.ylabel('值')
plt.legend()
plt.grid(True)
plt.tight_layout()
# 保存图片到结果文件夹
plt.savefig(os.path.join(output_dir, '目标值与预测值对比.png'), dpi=300, bbox_inches='tight')
plt.show()
plt.close()  # 显示后立即关闭，避免缓存

# 10. 导出预测结果到CSV（直接用同一测试集的ID，避免错位）
test_df_with_id = pd.read_excel(TEST_DATA_PATH)
id_column = test_df_with_id.iloc[:, 0]
result_df = pd.DataFrame({
    'IID': id_column,
    '目标值': y_test,
    '预测值': y_pred
})
# 保存到子文件夹
result_path = os.path.join(output_dir, 'XGBoost_results1.csv')
result_df.to_csv(result_path, index=False, encoding='utf-8-sig')
print(f"✅ 预测结果已导出至 {result_path}")

# 11. 使用SHAP进行模型可解释性分析（省略部分代码...）

# 清除图形
plt.close('all')