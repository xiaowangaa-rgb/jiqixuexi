import pandas as pd
import numpy as np
from sklearn.svm import SVR  # 导入支持向量回归
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error  # 新增导入MAE
import matplotlib.pyplot as plt
import matplotlib
from sklearn.preprocessing import MinMaxScaler  # 新增导入
from sklearn.model_selection import cross_val_score  # 新增导入交叉验证
from bayes_opt import BayesianOptimization  # 新增导入贝叶斯优化器

# 1. 设置 matplotlib 使用支持中文的字体
matplotlib.rcParams['font.sans-serif'] = ['SimHei']  # 或 ['Microsoft YaHei']，确保系统中有这个字体
matplotlib.rcParams['axes.unicode_minus'] = False  # 正常显示负号

# 贝叶斯优化参数设置
BAYESIAN_INIT_POINTS = 1  # 增加随机探索的步数
BAYESIAN_N_ITER = 200      # 增加贝叶斯优化的步数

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

# 归一化特征
scaler = MinMaxScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 5. 添加SVR贝叶斯优化超参数调节（针对不同核进行优化）
def svr_cv(C, gamma, kernel_type):
    """SVR交叉验证函数，返回负的MSE作为优化目标"""
    model = SVR(
        kernel=kernel_type,  # 使用传入的核
        C=C,
        gamma=gamma,
        epsilon=0.1  # 使用默认值或根据需要设置固定值
    )
    # 使用5折交叉验证计算MSE，设置n_jobs=-1进行并行计算
    mse = -cross_val_score(model, X_train, y_train, cv=5, scoring='neg_mean_squared_error', n_jobs=-1).mean()
    return -mse  # 贝叶斯优化默认是最大化目标函数，所以返回负的MSE

# 定义优化参数空间（包含C, gamma 和 核函数类型）
pbounds = {
    'C': (1, 100),  # 更合理的范围
    'gamma': (0.01, 5),  # 更合理的范围
}

# 初始化贝叶斯优化器，针对不同核函数类型分别进行优化
kernels = ['rbf', 'poly', 'sigmoid']  # 只保留sklearn支持的核函数
for kernel in kernels:
    print(f"开始进行核函数类型 {kernel} 的贝叶斯优化...")

    optimizer = BayesianOptimization(
        f=lambda C, gamma: svr_cv(C, gamma, kernel),  # 定义lambda函数来传递核函数类型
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
    print(f"✅ 最佳参数组合 (核函数 {kernel}): {best_params}")
    print(f"✅ 最佳交叉验证分数 (核函数 {kernel}): {-optimizer.max['target']:.4f}")

    # 使用最佳参数创建SVM模型
    svm_model = SVR(
        kernel=kernel,
        C=best_params['C'],
        gamma=best_params['gamma'],
        epsilon=0.1  # 使用与交叉验证相同的固定值
    )
    svm_model.fit(X_train, y_train)

    # 6. 模型预测
    y_pred = svm_model.predict(X_test)

    # 7. 模型评估
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)  # 计算MAE
    print(f"✅ 均方误差 MSE (核函数 {kernel}): {mse:.4f}")
    print(f"✅ 平均绝对误差 MAE (核函数 {kernel}): {mae:.4f}")  # 打印MAE
    print(f"✅ 决定系数 R² (核函数 {kernel}): {r2:.4f}")

    # 9. 目标值与预测值对比折线图
    plt.figure(figsize=(12, 6))
    x_indices = range(len(y_test))
    plt.plot(x_indices, y_test, 'b-', label='真实值')
    plt.plot(x_indices, y_pred, 'r--', label='预测值')
    plt.title(f'目标值与预测值对比 (核函数 {kernel})')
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
    result_df.to_csv(rf'C:\Users\93451\Desktop\H\python\SVM_results_{kernel}.csv', index=False, encoding='utf-8-sig')
    print(f"✅ 预测结果已导出至 SVM_results_{kernel}.csv")
