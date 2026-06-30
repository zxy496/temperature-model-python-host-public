# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import os

# [关键修复] 强制禁用 GPU，解决 CUDA 初始化卡死问题
# 必须在 import tensorflow 之前设置，否则无效
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import logging
import random # 新增 import
import joblib # [新增] 用于保存预处理器
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import KFold, GroupKFold  # [Fix] 添加 GroupKFold
from sklearn.utils import shuffle
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization, Input
from tensorflow.keras.optimizers.experimental import AdamW
from tensorflow.keras.optimizers import RMSprop
from tensorflow.keras.regularizers import l2
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, LearningRateScheduler
import tensorflow.keras.backend as K

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ==========================================
# 1. 自定义物理感知损失函数 (核心创新点)
# ==========================================
def physics_weighted_loss(y_true, y_pred):
    """
    物理感知加权损失函数
    针对锅具鼓包/干烧场景设计，解决"平均误差掩盖极端异常"的问题。
    """
    # 1. 基础误差 (Huber-like)
    error = y_true - y_pred
    abs_error = K.abs(error)
    squared_error = K.square(error)
    
    # 2. 动态权重机制
    # [A] 高温关注区权重: 温度越高(归一化后接近1)，权重呈指数级增长
    # 物理意义: 预测 300度时的误差比预测 50度时的误差严重得多
    high_temp_weight = 1.0 + 2.0 * K.square(y_true) 
    
    # [B] 欠拟合惩罚 (Under-estimation Penalty):
    # 物理意义: 漏报高温(预测<真实) 比 误报高温(预测>真实) 后果更严重(烧坏面板)
    # 如果 y_pred < y_true (error > 0), 给予 3倍惩罚
    sign_penalty = tf.where(error > 0, 3.0, 1.0)
    
    # [C] 趋势对抗 (Gradient Penalty) - 捕捉瞬态突变
    # 简单的差分近似导数，强迫模型拟合"升温速率"
    # 注意: 需要 y_true 有时间维度，这里简化处理相邻点差分
    # 若 batch_size > 1，计算 batch 内的一阶差分近似
    # diff_true = y_true[1:] - y_true[:-1]
    # diff_pred = y_pred[1:] - y_pred[:-1]
    # grad_loss = K.mean(K.square(diff_true - diff_pred))
    
    # 组合损失
    # 当误差小用平方(平滑)，误差大用线性(抗噪)，并乘上权重
    huber_loss = tf.where(abs_error < 0.1, 
                          0.5 * squared_error, 
                          0.1 * abs_error - 0.5 * (0.1**2))
    
    weighted_loss = huber_loss * high_temp_weight * sign_penalty
    
    return K.mean(weighted_loss)

# [新增] 自定义回调：将学习率注入到训练日志/进度条中
class LRLogger(tf.keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        # 获取当前学习率数值
        lr = K.get_value(self.model.optimizer.learning_rate)
        # 写入 logs，这样 verbose=1 时会在进度条末尾显示 'lr: 0.00xx'
        logs['lr'] = lr

# ==========================================
# 2. LSTM 预测器类
# ==========================================
class LSTMPredictor:
    def __init__(self, data_path, output_dir, look_back=30, hyperparams=None):
        self.data_path = data_path
        self.output_dir = output_dir
        self.look_back = look_back
        self.model = None
        self.scaler_X = MinMaxScaler(feature_range=(0, 1))
        self.scaler_y = MinMaxScaler(feature_range=(0, 1))
        
        # [修改] 轻量级默认配置 (Target: 200KB 以下)
        self.hp = hyperparams if hyperparams else {
            'units_1': 72,      # [大幅缩减] 128 -> 72 (减少参数)
            'dropout_1': 0.1,   
            'units_2': 40,      # [缩减] 64 -> 40
            'dropout_2': 0.1,   
            'dense_units': 24,  # [缩减] 32 -> 24
            'learning_rate': 0.001,             
            'weight_decay': 1e-4,
            'l2_reg': 1e-4,
            'batch_size': 256,
            'use_gru': True     # [新增] 启用 GRU 替代 LSTM
        }
        
        os.makedirs(output_dir, exist_ok=True)

    def optimize_hyperparameters(self, n_trials=10, epochs=5):
        """
        [新增] 超参数自动搜索 (Random Search)
        """
        logger.info(f"启动超参数优化: {n_trials} 次试验, 每次 {epochs} epochs")
        
        # 定义搜索空间 (针对14特征+轻量化需求)
        search_space = {
            'units_1': [64, 72, 80],        # [缩小] 围绕 72 微调
            'dropout_1': [0.1, 0.15],       
            'units_2': [32, 40, 48],        # [缩小] 围绕 40 微调
            'dropout_2': [0.1],             
            'dense_units': [20, 24, 28],    # [缩小]
            'learning_rate': [0.001, 0.0015],
            'batch_size': [256, 512],
            'use_gru': [True]               # [强制] 只使用 GRU
        }
        
        # 准备一次数据用于搜索
        X_data, y_data, ids, _ = self.load_data()
        X_seq, y_seq, groups_seq = self.create_sequences(X_data, y_data, ids)
        
        # 简单 Shuffle 用于搜索 (搜索阶段为了速度，可以不严格按 Group 分割，或者保持随机性)
        X_seq, y_seq = shuffle(X_seq, y_seq, random_state=42)
        
        # 简单划分 80/20 用于搜索验证
        split = int(len(X_seq) * 0.8)
        X_train, X_val = X_seq[:split], X_seq[split:]
        y_train, y_val = y_seq[:split], y_seq[split:]
        
        best_score = float('inf')
        best_hp = self.hp.copy()
        
        for i in range(n_trials):
            # 1. 随机采样参数
            current_hp = self.hp.copy()
            for key, values in search_space.items():
                current_hp[key] = random.choice(values)
            
            logger.info(f"Trial {i+1}/{n_trials}: 测试参数 {current_hp}")
            
            # 2. 构建临时模型
            # 临时覆盖 self.hp 以便 build_model 使用
            original_hp = self.hp
            self.hp = current_hp
            
            K.clear_session() # 清理显存
            model = self.build_model((X_train.shape[1], X_train.shape[2]))
            
            # [新增] 显示模型参数量，确保在目标范围内
            param_count = model.count_params()
            logger.info(f"    参数量: {param_count:,} (预估体积: ~{param_count*4/1024:.1f} KB)")
            
            # 3. 快速训练
            print(f"    正在训练 (Batch={current_hp['batch_size']})... 请留意下方进度")
            history = model.fit(
                X_train, y_train,
                epochs=epochs,
                batch_size=current_hp['batch_size'],
                validation_data=(X_val, y_val),
                verbose=2
            )
            
            # 4. 评估
            val_loss = history.history['val_loss'][-1]
            logger.info(f"Trial {i+1} Result: val_loss={val_loss:.4f}")
            
            if val_loss < best_score:
                best_score = val_loss
                best_hp = current_hp
                logger.info(f"!!! 发现新最佳参数 (Loss: {best_score:.4f}) !!!")
            
            # 恢复 self.hp
            self.hp = original_hp
            del model
            
        logger.info(f"超参数优化完成。最佳配置: {best_hp}")
        self.hp = best_hp # 应用最佳参数
        return best_hp

    def load_data(self):
        """加载数据并分离 Sample_ID"""
        logger.info(f"正在加载训练数据: {self.data_path}")
        df = pd.read_csv(self.data_path)
        
        # 简单清洗
        df = df.replace([np.inf, -np.inf], np.nan).dropna()
        
        # 分离特征与目标
        target_col = 'Target_Panel'
        id_col = 'Sample_ID'
        
        if target_col not in df.columns:
            raise ValueError(f"缺少目标列 {target_col}")
            
        # 确定特征列 (排除 Target 和 ID)
        exclude_cols = [target_col]
        sample_ids = None
        
        if id_col in df.columns:
            logger.info(f"检测到样本标识列: {id_col}，将按样本进行物理隔离处理。")
            exclude_cols.append(id_col)
            sample_ids = df[id_col].values
        else:
            logger.warning("未检测到 Sample_ID 列，将把整个文件视为单一连续样本!")
            # 如果没有ID，生成一个全0的伪ID
            sample_ids = np.zeros(len(df))

        feature_cols = [c for c in df.columns if c not in exclude_cols]
        
        # 归一化 (只对数值特征进行)
        X_scaled = self.scaler_X.fit_transform(df[feature_cols].values)
        y_scaled = self.scaler_y.fit_transform(df[[target_col]].values)
        
        return X_scaled, y_scaled, sample_ids, feature_cols

    def create_sequences(self, X, y, sample_ids):
        """
        构建 LSTM 需要的 3D 张量 (物理隔离版)
        能够识别 sample_ids，确保滑动窗口不会跨越两个不同的样本。
        """
        Xs, ys, groups = [], [], []
        
        # 获取所有唯一的样本ID
        unique_ids = np.unique(sample_ids)
        
        for uid in unique_ids:
            # 找到当前样本的所有行索引
            idx = np.where(sample_ids == uid)[0]
            
            # 提取当前样本的数据
            curr_X = X[idx]
            curr_y = y[idx]
            
            # 如果样本长度小于窗口长度，无法构建序列，跳过
            if len(curr_X) <= self.look_back:
                continue
                
            # 在当前样本内部滑动窗口
            for i in range(len(curr_X) - self.look_back):
                Xs.append(curr_X[i:(i + self.look_back)])
                ys.append(curr_y[i + self.look_back])
                groups.append(uid) # 记录该窗口属于哪个样本
                
        return np.array(Xs), np.array(ys), np.array(groups)

    def build_model(self, input_shape):
        """
        [轻量级版] 工业级混合模型: CNN-GRU + Physics Shortcut
        [CubeAI 适配版] 移除了 SlicingOpLambda，使用 Cropping1D
        """
        # [修改] 导入 Cropping1D
        from tensorflow.keras.layers import Conv1D, GRU, LSTM, Flatten, Concatenate, Cropping1D
        from tensorflow.keras.models import Model
        
        # --- 输入层 ---
        inp = Input(shape=input_shape, name='sensor_input')
        
        # ====================================================
        # 分支 A: 局部特征提取 (轻量卷积)
        # ====================================================
        # [修改] filters: 32 -> 20 (减少37%)
        x_cnn = Conv1D(filters=20, kernel_size=3, activation='relu', padding='same')(inp)
        x_cnn = BatchNormalization()(x_cnn)
        
        # ====================================================
        # 分支 B: 时序记忆 (GRU - 轻量级)
        # ====================================================
        if self.hp.get('use_gru', True):
            # 使用 GRU
            x_rnn = GRU(
                units=self.hp['units_1'], 
                return_sequences=True,
                kernel_regularizer=l2(self.hp['l2_reg'])
            )(x_cnn)
            x_rnn = Dropout(self.hp['dropout_1'])(x_rnn)
            
            x_rnn = GRU(
                units=self.hp['units_2'], 
                return_sequences=False,
                kernel_regularizer=l2(self.hp['l2_reg'])
            )(x_rnn)
        else:
            # 保留 LSTM 选项
            x_rnn = LSTM(
                units=self.hp['units_1'], 
                return_sequences=True,
                kernel_regularizer=l2(self.hp['l2_reg'])
            )(x_cnn)
            x_rnn = Dropout(self.hp['dropout_1'])(x_rnn)
            
            x_rnn = LSTM(
                units=self.hp['units_2'], 
                return_sequences=False,
                kernel_regularizer=l2(self.hp['l2_reg'])
            )(x_rnn)
        
        x_rnn = BatchNormalization()(x_rnn)
        
        # ====================================================
        # 分支 C: 物理瞬态直连 (Physics Shortcut)
        # ====================================================
        # [关键修改] 解决 CubeAI 报错 "Unsupported layer type: SlicingOpLambda"
        # 原代码: x_shortcut = Flatten()(inp[:, -1:, :]) 
        # 新代码: 使用标准层 Cropping1D 切掉前面的步骤，只保留最后一个
        
        steps = input_shape[0] # 获取时间步长 (例如 30)
        # 裁剪掉前 (steps-1) 个点，只留最后 1 个
        x_cropped = Cropping1D(cropping=(steps - 1, 0))(inp)
        x_shortcut = Flatten()(x_cropped)
        
        # [修改] 投影层
        x_shortcut_proj = Dense(16, activation='relu')(x_shortcut) 
        
        # ====================================================
        # 融合层
        # ====================================================
        combined = Concatenate()([x_rnn, x_shortcut_proj])
        
        x = Dense(self.hp['dense_units'], activation='relu', kernel_regularizer=l2(self.hp['l2_reg']))(combined)
        x = Dropout(self.hp['dropout_2'])(x)
        
        output = Dense(1, name='output')(x)
        
        # 优化器
        optimizer = AdamW(
            learning_rate=self.hp['learning_rate'], 
            weight_decay=self.hp['weight_decay']
        )
        
        model = Model(inputs=inp, outputs=output)
        model.compile(optimizer=optimizer, loss=physics_weighted_loss, metrics=['mae'])
        
        return model

    def cosine_decay_scheduler(self, epoch, lr):
        """余弦退火学习率调度"""
        # 初始 warm-up
        if epoch < 5:
            return lr
        # 余弦衰减
        return self.hp['learning_rate'] * (0.5 * (1 + np.cos(np.pi * (epoch - 5) / 50))) + 1e-7

    def train_kfold(self, epochs=80, n_splits=5):
        """
        执行 Group K-Fold 交叉验证
        确保训练集和验证集属于【不同的样本(Sample_ID)】，
        验证模型对"未知新锅具/新工况"的泛化能力。
        """
        X_data, y_data, ids, _ = self.load_data()
        X_seq, y_seq, groups_seq = self.create_sequences(X_data, y_data, ids)
        
        # 1. 全局打乱顺序 (Shuffle)
        # 注意：必须同步打乱 X, y 和 groups，否则对应关系会乱
        X_seq, y_seq, groups_seq = shuffle(X_seq, y_seq, groups_seq, random_state=42)
        
        logger.info(f"数据准备完成: shape={X_seq.shape}, 样本数={len(np.unique(groups_seq))}")
        logger.info(f"启动 {n_splits} 折 Group-KFold 交叉验证 (按 Sample_ID 严格隔离)...")
        
        # 使用 GroupKFold 替代普通 KFold
        gkf = GroupKFold(n_splits=n_splits)
        
        fold_scores = []
        
        # 注意: split 需要传入 groups 参数
        for fold, (train_idx, val_idx) in enumerate(gkf.split(X_seq, y_seq, groups=groups_seq)):
            # 获取当前折的验证集包含哪些样本ID，用于日志展示
            val_sample_ids = np.unique(groups_seq[val_idx])
            logger.info(f"\n>>> Starting Fold {fold+1}/{n_splits}")
            logger.info(f"    验证集包含样本: {val_sample_ids[:5]}... (共{len(val_sample_ids)}个)")
            
            X_train, X_val = X_seq[train_idx], X_seq[val_idx]
            y_train, y_val = y_seq[train_idx], y_seq[val_idx]
            
            # 构建新模型 (确保每折都是独立的)
            self.model = self.build_model((X_train.shape[1], X_train.shape[2]))
            
            # [新增] 显示模型信息
            param_count = self.model.count_params()
            logger.info(f"    模型参数量: {param_count:,}")
            logger.info(f"    预估 FP32 体积: ~{param_count*4/1024:.1f} KB")
            
            callbacks = [
                EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
                LearningRateScheduler(self.cosine_decay_scheduler),
                LRLogger() # [新增] 实时监控学习率
            ]
            
            history = self.model.fit(
                X_train, y_train,
                epochs=epochs,
                batch_size=self.hp['batch_size'],
                validation_data=(X_val, y_val),
                callbacks=callbacks,
                verbose=1
            )
            
            # 评估当前折
            scores = self.model.evaluate(X_val, y_val, verbose=0)
            fold_scores.append(scores[1]) # MAE
            
            # 如果是最后一折，保存模型并画图
            if fold == n_splits - 1:
                logger.info(">>> 正在保存模型及关键预处理组件...")
                self.model.save(os.path.join(self.output_dir, 'best_lstm_model_kfold.keras'))
                
                # [新增] 保存预处理器 (Scalers)
                # 这一步至关重要：推理时必须用完全相同的 scaler 参数进行归一化
                scaler_x_path = os.path.join(self.output_dir, 'scaler_X.pkl')
                scaler_y_path = os.path.join(self.output_dir, 'scaler_y.pkl')
                joblib.dump(self.scaler_X, scaler_x_path)
                joblib.dump(self.scaler_y, scaler_y_path)

                # [新增] 保存训练超参数配置到 JSON
                import json
                config_path = os.path.join(self.output_dir, 'model_hyperparameters.json')
                
                # 处理 numpy 类型以便 JSON 序列化
                def convert_to_serializable(obj):
                    if isinstance(obj, (np.integer, np.int64, np.int32)):
                        return int(obj)
                    elif isinstance(obj, (np.floating, np.float64, np.float32)):
                        return float(obj)
                    elif isinstance(obj, np.ndarray):
                        return obj.tolist()
                    return obj

                hp_serializable = {k: convert_to_serializable(v) for k, v in self.hp.items()}
                
                with open(config_path, 'w', encoding='utf-8') as f:
                    json.dump(hp_serializable, f, indent=4, ensure_ascii=False)

                logger.info(f"    - Model: best_lstm_model_kfold.keras")
                logger.info(f"    - Scaler X: {os.path.basename(scaler_x_path)}")
                logger.info(f"    - Scaler Y: {os.path.basename(scaler_y_path)}")
                logger.info(f"    - Params: {os.path.basename(config_path)} (已保存参数表)")
                
                self.evaluate(X_val, y_val, history)

        avg_mae = np.mean(fold_scores)
        logger.info(f"\n【交叉验证结果】 Average MAE over {n_splits} folds: {avg_mae:.4f}")

    def evaluate(self, X_test, y_test, history):
        """评估与可视化"""
        y_pred_scaled = self.model.predict(X_test)
        
        y_test_inv = self.scaler_y.inverse_transform(y_test)
        y_pred_inv = self.scaler_y.inverse_transform(y_pred_scaled)
        
        # 重点关注高温段的误差 (>200度)
        high_temp_mask = y_test_inv > 200
        if np.any(high_temp_mask):
            high_temp_mae = mean_absolute_error(y_test_inv[high_temp_mask], y_pred_inv[high_temp_mask])
            logger.info(f"【高温段(>200C) 关键指标】 MAE: {high_temp_mae:.4f}")
        
        mse = mean_squared_error(y_test_inv, y_pred_inv)
        mae = mean_absolute_error(y_test_inv, y_pred_inv)
        r2 = r2_score(y_test_inv, y_pred_inv)
        
        logger.info(f"全局评估 - RMSE: {np.sqrt(mse):.4f}, MAE: {mae:.4f}, R2: {r2:.4f}")
        
        # 绘图
        plt.figure(figsize=(15, 6))
        plt.plot(y_test_inv, label='Actual Temp', color='black', alpha=0.8)
        plt.plot(y_pred_inv, label='Predicted Temp', color='#ff4d4d', linestyle='--', alpha=0.9)
        
        # 标记出误差最大的区域
        diff = np.abs(y_test_inv - y_pred_inv)
        max_diff_idx = np.argmax(diff)
        plt.scatter(max_diff_idx, y_pred_inv[max_diff_idx], color='blue', s=100, label='Max Error Point')
        
        plt.title(f'Prediction (Physics-Aware Loss) R2={r2:.3f}')
        plt.legend()
        plt.savefig(os.path.join(self.output_dir, 'prediction_comparison_custom.png'))
        plt.close()

if __name__ == "__main__":
    print("="*50)
    print("   轻量级模型训练框架 (Target: ~200KB)")
    print("="*50)
    
    # ==========================================
    # [用户配置区] 硬编码配置，无需每次输入
    # ==========================================
    # 1. 数据文件路径 (固定写死)
    DATA_FILE = r"F:\温度模型\面板温度实验数据汇总\数据汇总-副本\新12特征工程\lstm_training_data.csv"
    
    # 2. 模型输出目录 (固定写死)
    OUTPUT_DIR = r"F:\温度模型\面板温度实验数据汇总\数据汇总-副本\新12特征工程\模型训练"
    
    # 3. 是否开启超参数搜索 (True=开启, False=关闭)
    # [建议] 针对14维特征，建议开启一次搜索，确认最佳网络大小
    ENABLE_OPT = True
    # ==========================================

    if os.path.exists(DATA_FILE):
        print(f"\n>>> 加载数据: {DATA_FILE}")
        
        # [轻量级配置] 目标: 200KB 以下
        base_hp = {
            'units_1': 72,          # [大幅缩减] 128 -> 72
            'dropout_1': 0.1,       
            'units_2': 40,          # [缩减] 64 -> 40
            'dropout_2': 0.1,       
            'dense_units': 24,      # [缩减] 32 -> 24
            'learning_rate': 0.001, 
            'weight_decay': 1e-4,
            'l2_reg': 1e-4,
            'batch_size': 256,
            'use_gru': True         # [关键] 启用 GRU
        }
        
        predictor = LSTMPredictor(DATA_FILE, OUTPUT_DIR, hyperparams=base_hp)

        if ENABLE_OPT:
            print("\n>>> [自动配置] 正在进行轻量级超参数搜索...")
            # 搜索 5 次
            predictor.optimize_hyperparameters(n_trials=5, epochs=5)
        else:
            print(f">>> [自动配置] 跳过搜索，使用默认参数: {base_hp}")
        
        # 启动交叉验证训练 (使用优化后或默认的参数)
        print("\n>>> 开始正式 K-Fold 训练...")
        
        # [新增] 强制保险逻辑：确保启用极速模式
        if predictor.hp['batch_size'] < 128:
             # 如果搜索结果太小，稍微调大一点，但不要强制 1024
            print(">>> [系统优化] 检测到Batch过小，调整为 256...")
            predictor.hp['batch_size'] = 256
        
        # [恢复] 2折交叉验证 + 50轮 (在大Batch下完全跑得动，验证更严谨)
        print(">>> 已启用: 2折交叉验证 + 50轮训练 + 自动参数搜索")
        predictor.train_kfold(epochs=50, n_splits=2)
    else:
        logger.error(f"数据文件未找到: {DATA_FILE}")
        logger.error("数据文件未找到")