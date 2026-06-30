# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import tensorflow as tf
import joblib
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, r2_score
from tensorflow.keras.models import load_model
import tensorflow.keras.backend as K
import seaborn as sns

# 设置中文字体和样式
# 1. 优先设置 Seaborn 样式（⚠️必须在设置字体前调用，否则会覆盖字体设置）
sns.set_style("whitegrid")
sns.set_palette("husl")

# 2. 再强制设置 matplotlib 的字体
# Windows 推荐顺序：微软雅黑 -> 黑体 -> 宋体 -> 默认无衬线
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'SimSun', 'Segoe UI', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False # 解决负号显示为方块的问题

# ==========================================
# [配置区] 请确认以下路径是否正确
# ==========================================
# 1. 模型文件路径
MODEL_PATH = r"F:\温度模型\面板温度实验数据汇总\数据汇总-副本2\14特征工程0401\模型训练\best_lstm_model_kfold.keras"

# 2. 数据文件路径 (用于预测的源数据)
DATA_FILE = r"F:\温度模型\软件验证0331-副本\特征\lstm_training_data.csv"

# 3. 结果保存目录 (图片会生成在这里)
OUTPUT_DIR = r"F:\温度模型\软件验证0331-副本\特征\模型预测_分样本"

# 4. 缩放器路径 (如果有的话，没有会自动从数据重新拟合)
SCALER_X_PATH = r"F:\温度模型\面板温度实验数据汇总\数据汇总-副本2\14特征工程0401\模型训练\scaler_X.pkl"
SCALER_Y_PATH = r"F:\温度模型\面板温度实验数据汇总\数据汇总-副本2\14特征工程0401\模型训练\scaler_Y.pkl"
# ==========================================
# 核心逻辑
# ==========================================

# 1. 必须定义这个函数，否则 keras 加载模型时会报错
def physics_weighted_loss(y_true, y_pred):
    # 这里不需要真实的计算逻辑，只要函数存在即可让模型加载
    return K.mean(K.square(y_true - y_pred))

def ensure_scalers(df, feature_cols, target_col):
    """
    紧急容错：尝试加载 scaler，如果文件不存在，则现场拟合
    """
    scaler_X = MinMaxScaler(feature_range=(0, 1))
    scaler_y = MinMaxScaler(feature_range=(0, 1))
    
    # 尝试加载 X
    if os.path.exists(SCALER_X_PATH):
        print(f"[资源] 加载现有 Scaler X: {SCALER_X_PATH}")
        scaler_X = joblib.load(SCALER_X_PATH)
    else:
        print("[警告] 未找到 Scaler X 文件，正在根据当前数据重新拟合...")
        scaler_X.fit(df[feature_cols].values)
        
    # 尝试加载 Y
    if os.path.exists(SCALER_Y_PATH):
        print(f"[资源] 加载现有 Scaler Y: {SCALER_Y_PATH}")
        scaler_y = joblib.load(SCALER_Y_PATH)
    else:
        print("[警告] 未找到 Scaler Y 文件，正在根据当前数据重新拟合...")
        scaler_y.fit(df[[target_col]].values)
        
    return scaler_X, scaler_y

def create_sequences(X, y, look_back=30):
    """构建滑动窗口序列"""
    Xs, ys = [], []
    if len(X) <= look_back:
        return np.array(Xs), np.array(ys)
        
    for i in range(len(X) - look_back):
        Xs.append(X[i:(i + look_back)])
        ys.append(y[i + look_back])
    return np.array(Xs), np.array(ys)

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 1. 加载数据
    print(f">>> 正在加载数据: {DATA_FILE}")
    if not os.path.exists(DATA_FILE):
        print("错误：数据文件不存在！")
        return

    df = pd.read_csv(DATA_FILE)
    
    # 清洗：去掉无效值，但保留负数温度以便观察模型真实表现
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    
    # [修改] 修正目标列名，优先使用原始面板温度
    if 'Panel_Temp' in df.columns:
        target_col = 'Panel_Temp'
    elif 'Target_Panel' in df.columns:
        target_col = 'Target_Panel'
    else:
        # 最后的保底，找一个像温度的列
        potential = [c for c in df.columns if 'Temp' in c and 'Panel' in c]
        if potential:
            target_col = potential[0]
        else:
            raise ValueError("错误：未在数据中找到 'Panel_Temp' 或类似的温度目标列！")
            
    print(f">>> 锁定的目标列 (Target Column): {target_col}")
    
    id_col = 'Sample_ID'
    
    # 确定特征列
    exclude = [target_col, id_col]
    feature_cols = [c for c in df.columns if c not in exclude]
    
    # 2. 准备 Scalers
    scaler_X, scaler_y = ensure_scalers(df, feature_cols, target_col)
    
    # 3. 加载模型
    print(f">>> 正在加载模型: {MODEL_PATH}")
    if not os.path.exists(MODEL_PATH):
        print("错误：模型文件不存在！请先运行训练脚本。")
        return
        
    try:
        model = load_model(MODEL_PATH, custom_objects={'physics_weighted_loss': physics_weighted_loss})
    except Exception as e:
        print(f"模型加载失败: {e}")
        return

    # 4. 按样本循环预测并绘图
    unique_ids = df[id_col].unique()
    print(f">>> 共发现 {len(unique_ids)} 个样本，开始逐个生成图表...")
    
    total_mae = []
    
    for i, uid in enumerate(unique_ids):
        # 提取当前样本数据
        sample_df = df[df[id_col] == uid].copy().reset_index(drop=True)
        
        # 预处理
        X_raw = sample_df[feature_cols].values
        y_raw = sample_df[[target_col]].values
        
        X_scaled = scaler_X.transform(X_raw)
        # y 不需要 scale，但在 create_sequences 时为了对齐方便还是 scale 一下
        y_scaled = scaler_y.transform(y_raw)
        
        # 构建序列
        X_seq, y_seq = create_sequences(X_scaled, y_scaled, look_back=30)
        
        if len(X_seq) == 0:
            print(f"样本 {uid} 数据太短，跳过")
            continue
            
        # 预测
        pred_scaled = model.predict(X_seq, verbose=0)
        
        # 反归一化
        pred_inv = scaler_y.inverse_transform(pred_scaled)
        y_true_inv = scaler_y.inverse_transform(y_seq)
        
        # 计算指标
        mae = mean_absolute_error(y_true_inv, pred_inv)
        r2 = r2_score(y_true_inv, pred_inv)
        total_mae.append(mae)
        
        # ====================
        # 绘图逻辑 (优化版)
        # ====================
        plt.figure(figsize=(14, 6))
        
        # 绘制曲线
        plt.plot(y_true_inv, label='True Temperature', color='black', linewidth=1.5, alpha=0.8)
        plt.plot(pred_inv, label='Predicted', color='#ff3333', linewidth=1.5, linestyle='--', alpha=0.9)
        
        # 填充误差区域
        plt.fill_between(range(len(pred_inv)), 
                         y_true_inv.flatten(), 
                         pred_inv.flatten(), 
                         color='gray', alpha=0.1)
        
        # 标记统计信息
        plt.title(f"Sample: {uid} | MAE: {mae:.2f}°C | R2: {r2:.3f}", fontsize=14)
        plt.xlabel("Time Steps")
        plt.ylabel("Temperature (°C)")
        plt.grid(True, linestyle=':', alpha=0.6)
        plt.legend(loc='upper left')
        
        # [优化] 限制 Y 轴范围，去掉 -100 这种极端值的影响，让正常区间的曲线更清晰
        # 如果预测值真的有 -100，这里会将其截断在视图外，但不影响数据完整性
        plt.ylim(0, 450) 
        
        # 保存
        # [关键修复] 直接使用字符串 ID，不强制转 int，并处理文件名中的非法字符
        safe_uid = str(uid).replace('/', '_').replace('\\', '_').replace(':', '')
        save_path = os.path.join(OUTPUT_DIR, f"Sample_{safe_uid}_Pred.png")
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
        plt.close()
        
        print(f"[{i+1}/{len(unique_ids)}] Sample {uid} Done. MAE={mae:.2f}")

    print("="*50)
    print(f"所有图表已生成完毕！保存在: {OUTPUT_DIR}")
    print(f"平均 MAE: {np.mean(total_mae):.4f}")
    print("="*50)

if __name__ == "__main__":
    main()
