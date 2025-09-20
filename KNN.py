import pandas as pd
import numpy as np
from sklearn.neighbors import KNeighborsRegressor  # 导入K近邻回归模型
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import matplotlib.pyplot as plt
import matplotlib
from sklearn.preprocessing import MinMaxScaler
from bayes_opt import BayesianOptimization  # ✅ 新增导入贝叶斯优化器
from sklearn.model_selection import cross_val_score  # ✅ 新增导入交叉验证

# 👇 1. 设置 matplotlib 使用支持中文的字体
matplotlib.rcParams['font.sans-serif'] = ['SimHei']  # 或 ['Microsoft YaHei']，确保系统中有这个字体
matplotlib.rcParams['axes.unicode_minus'] = False  # 正常显示负号

# ✅ 贝叶斯优化参数设置
BAYESIAN_INIT_POINTS = 1  # 随机探索的步数
BAYESIAN_N_ITER = 500      # 贝叶斯优化的步数

# 2. 读取训练集和测试集
train_df = pd.read_excel(r'C:\Users\93451\Desktop\H\python\train.xlsx')
test_df = pd.read_excel(r'C:\Users\93451\Desktop\H\python\test.xlsx')

# 3. 删除第一列 ID（假设是ID列）
train_df = train_df.drop(columns=train_df.columns[0])
test_df = test_df.drop(columns=test_df.columns[0])

# 4. 分离特征与目标变量
X_train = train_df.iloc[:, :-1]
y_train = train_df.iloc[:, -1]

X_test = test_df.iloc[:, :-1]
y_test = test_df.iloc[:, -1]

# ✅ 归一化特征
scaler = MinMaxScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ✅ 贝叶斯优化KNN模型参数
def knn_cv(n_neighbors, p):
    """KNN交叉验证函数，返回负的MSE作为优化目标"""
    model = KNeighborsRegressor(
        n_neighbors=int(n_neighbors),
        p=int(p),
        weights='uniform'  # 可以根据需要调整
    )
    # 使用5折交叉验证计算MSE
    mse = -cross_val_score(model, X_train, y_train, cv=5, scoring='neg_mean_squared_error').mean()
    return -mse  # 贝叶斯优化默认是最大化目标函数，所以返回负的MSE

# 定义优化参数空间
pbounds = {
    'n_neighbors': (2, 30),  # 邻居数量范围
    'p': (1, 2)  # 距离度量参数，1为曼哈顿距离，2为欧氏距离
}

# 初始化贝叶斯优化器
optimizer = BayesianOptimization(
    f=knn_cv,
    pbounds=pbounds,
    random_state=42,
)

# 执行优化
print(f"开始贝叶斯优化超参数... (随机探索步数: {BAYESIAN_INIT_POINTS}, 优化步数: {BAYESIAN_N_ITER})")
optimizer.maximize(
    init_points=BAYESIAN_INIT_POINTS,  # 使用配置的随机探索步数
    n_iter=BAYESIAN_N_ITER,           # 使用配置的优化步数
)

# 获取最优参数
best_params = optimizer.max['params']
best_n_neighbors = int(best_params['n_neighbors'])
best_p = int(best_params['p'])

print(f"✅ 最优参数: n_neighbors={best_n_neighbors}, p={best_p}")

# 5. 建立并训练K近邻模型（使用贝叶斯优化得到的超参数）
knn_model = KNeighborsRegressor(
    n_neighbors=best_n_neighbors,
    p=best_p,
    weights='uniform'
)  # 使用优化得到的参数
knn_model.fit(X_train, y_train)

# 6. 模型预测
y_pred = knn_model.predict(X_test)

# 7. 模型评估
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)  # ✅ 计算MAE
print(f"✅ 均方误差 MSE: {mse:.4f}")
print(f"✅ 平均绝对误差 MAE: {mae:.4f}")  # ✅ 打印MAE
print(f"✅ 决定系数 R²: {r2:.4f}")

# 8. 特征重要性可视化
# KNN模型没有直接的特征重要性，我们可以跳过这一部分或进行其他可视化方法
# importances = pd.Series(knn_model.feature_importances_, index=train_df.columns[:-1])  # 这个对于KNN模型不适用
# importances.sort_values(ascending=True).plot(kind='barh', figsize=(8, 6))
# plt.title("特征重要性")
# plt.xlabel("重要性得分")
# plt.tight_layout()
# plt.show()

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
plt.show()

# 10. 导出预测结果到CSV
# 重新读取测试集以获取原始ID列
test_df_with_id = pd.read_excel(r'C:\Users\93451\Desktop\H\python\test.xlsx')
id_column = test_df_with_id.iloc[:, 0]  # 获取ID列

# 创建结果DataFrame
result_df = pd.DataFrame({
    'IID': id_column,
    '目标值': y_test,
    '预测值': y_pred
})

# 导出到CSV文件
result_df.to_csv(r'C:\Users\93451\Desktop\H\python\KNN_results.csv', index=False, encoding='utf-8-sig')
print("✅ 预测结果已导出至 KNN_results.csv")
