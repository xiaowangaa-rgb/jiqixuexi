import pandas as pd
import numpy as np
import os
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import matplotlib.pyplot as plt
import matplotlib
from sklearn.preprocessing import MinMaxScaler
import xgboost as xgb
from bayes_opt import BayesianOptimization
from sklearn.model_selection import cross_val_score
import shap
import pickle  # 用于保存和加载模型

# ✅ 贝叶斯优化参数设置
BAYESIAN_INIT_POINTS = 1  # 随机探索的步数
BAYESIAN_N_ITER = 500 # 贝叶斯优化的步数

# 👇 1. 设置 matplotlib 使用支持中文的字体
matplotlib.rcParams['font.sans-serif'] = ['SimHei']  # 或 ['Microsoft YaHei']
matplotlib.rcParams['axes.unicode_minus'] = False  # 正常显示负号

# 创建结果子文件夹
output_dir = r'C:\Users\93451\Desktop\H\python\results'  # 子文件夹路径
if not os.path.exists(output_dir):
    os.makedirs(output_dir)  # 如果文件夹不存在则创建
print(f"✅ 所有输出结果将保存到文件夹: {output_dir}")

# 2. 读取训练集和测试集
train_df = pd.read_excel(r'C:\Users\93451\Desktop\H\python\train.xlsx')
test_df = pd.read_excel(r'C:\Users\93451\Desktop\H\python\test.xlsx')

# 3. 保存原始测试数据（包含IID和原始因子值）用于后续匹配
test_original = pd.read_excel(r'C:\Users\93451\Desktop\H\python\test.xlsx').copy()

# 4. 删除第一列 ID（假设是ID列）
train_df = train_df.drop(columns=train_df.columns[0])
test_df = test_df.drop(columns=test_df.columns[0])

# 5. 分离特征与目标变量
X_train = train_df.iloc[:, :-1]
y_train = train_df.iloc[:, -1]

X_test = test_df.iloc[:, :-1]
y_test = test_df.iloc[:, -1]

# ✅ 归一化特征并保留特征名
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 转换为带特征名的DataFrame（归一化后的数据，用于模型训练和预测）
feature_names = train_df.columns[:-1]
X_train = pd.DataFrame(X_train_scaled, columns=feature_names)
X_test = pd.DataFrame(X_test_scaled, columns=feature_names)

# 保存scaler用于测试时使用
scaler_path = os.path.join(output_dir, 'scaler.pkl')
with open(scaler_path, 'wb') as f:
    pickle.dump(scaler, f)
print(f"✅ 归一化器已保存至 {scaler_path}")

# ✅ 贝叶斯优化XGBoost模型参数（已添加subsample和min_child_weight参数）
def xgb_cv(n_estimators, max_depth, learning_rate, colsample_bytree, subsample, min_child_weight):
    """XGBoost交叉验证函数，返回负的MSE作为优化目标"""
    model = xgb.XGBRegressor(
        n_estimators=int(n_estimators),
        max_depth=int(max_depth),
        learning_rate=learning_rate,
        colsample_bytree=colsample_bytree,
        subsample=subsample,  # 新增：样本采样比例
        min_child_weight=min_child_weight,  # 新增：子节点最小样本权重和
        objective='reg:squarederror',
        random_state=42,
        n_jobs=-1
    )
    mse = -cross_val_score(model, X_train, y_train, cv=5, scoring='neg_mean_squared_error').mean()
    return -mse  # 贝叶斯优化默认最大化目标函数

# 定义优化参数空间（已添加subsample和min_child_weight参数）
pbounds = {
    'n_estimators': (100, 500),
    'max_depth': (3, 10),
    'learning_rate': (0.01, 0.3),
    'colsample_bytree': (0.5, 1),
    'subsample': (0.5, 1),  # 新增：样本采样比例范围
    'min_child_weight': (1, 10)  # 新增：子节点最小样本权重和范围
}

# 初始化贝叶斯优化器
optimizer = BayesianOptimization(
    f=xgb_cv,
    pbounds=pbounds,
    random_state=42,
)

# 执行优化
print(f"开始贝叶斯优化超参数... (随机探索步数: {BAYESIAN_INIT_POINTS}, 优化步数: {BAYESIAN_N_ITER})")
optimizer.maximize(
    init_points=BAYESIAN_INIT_POINTS,
    n_iter=BAYESIAN_N_ITER,
)

# 获取最优参数（已添加subsample和min_child_weight参数）
best_params = optimizer.max['params']
best_n_estimators = int(best_params['n_estimators'])
best_max_depth = int(best_params['max_depth'])
best_learning_rate = best_params['learning_rate']
best_colsample_bytree = best_params['colsample_bytree']
best_subsample = best_params['subsample']  # 新增：最优样本采样比例
best_min_child_weight = best_params['min_child_weight']  # 新增：最优子节点最小样本权重和

print(f"✅ 最优参数: n_estimators={best_n_estimators}, max_depth={best_max_depth}, "
      f"learning_rate={best_learning_rate:.4f}, colsample_bytree={best_colsample_bytree:.4f}, "
      f"subsample={best_subsample:.4f}, min_child_weight={best_min_child_weight:.4f}")  # 新增参数输出

# 6. 建立并训练XGBoost模型（已添加subsample和min_child_weight参数）
xgb_model = xgb.XGBRegressor(
    objective='reg:squarederror',
    random_state=42,
    n_estimators=best_n_estimators,
    learning_rate=best_learning_rate,
    colsample_bytree=best_colsample_bytree,
    max_depth=best_max_depth,
    subsample=best_subsample,  # 新增：应用最优样本采样比例
    min_child_weight=best_min_child_weight  # 新增：应用最优子节点最小样本权重和
)
xgb_model.fit(X_train, y_train)

# 保存模型权重
model_path = os.path.join(output_dir, 'xgb_model.pkl')
with open(model_path, 'wb') as f:
    pickle.dump(xgb_model, f)
print(f"✅ 模型权重已保存至 {model_path}")
