# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import os

# [关键修复] 强制禁用 GPU，解决 CUDA 初始化卡死问题
# 必须在 import tensorflow 之前设置，否则无效
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import logging
import random # 新增 import
import shutil
import tempfile
import joblib # [新增] 用于保存预处理器
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold  # [Fix] 仅保留 GroupKFold
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization, Input
from tensorflow.keras.optimizers.experimental import AdamW
from tensorflow.keras.regularizers import l2
from tensorflow.keras.callbacks import EarlyStopping, LearningRateScheduler
import tensorflow.keras.backend as K
import sys

# 自定义一个拦截器：把打印内容同时发给屏幕和文件
class Logger(object):
    def __init__(self, filename="train_log.txt"):
        self.terminal = sys.stdout
        self.log = open(filename, "a", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush() # 实时保存，防止崩溃丢失

    def flush(self):
        pass

# 替换系统默认的打印输出
sys.stdout = Logger("train_log.txt")
sys.stderr = sys.stdout # 把报错信息也存进去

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
    error = y_true - y_pred
    abs_error = K.abs(error)
    squared_error = K.square(error)

    high_temp_weight = 1.0 + 2.0 * K.square(y_true)
    sign_penalty = tf.where(error > 0, 1.5, 1.0)

    huber_loss = tf.where(abs_error < 0.1,
                          0.5 * squared_error,
                          0.1 * abs_error - 0.5 * (0.1**2))

    weighted_loss = huber_loss * high_temp_weight * sign_penalty
    return K.mean(weighted_loss)


class LRLogger(tf.keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        lr = K.get_value(self.model.optimizer.learning_rate)
        logs['lr'] = lr


class LSTMPredictor:
    def __init__(self, data_path, output_dir, look_back=30, hyperparams=None):
        self.data_path = data_path
        self.output_dir = output_dir
        self.look_back = look_back
        self.model = None
        self.scaler_X = None
        self.scaler_y = None

        self.hp = hyperparams if hyperparams else {
            'units_1': 72,
            'dropout_1': 0.1,
            'units_2': 40,
            'dropout_2': 0.1,
            'dense_units': 24,
            'learning_rate': 0.001,
            'weight_decay': 1e-4,
            'l2_reg': 1e-4,
            'batch_size': 256,
            'use_gru': True
        }

        os.makedirs(output_dir, exist_ok=True)

    def optimize_hyperparameters(self, n_trials=10, epochs=8):
        """按 Sample_ID 严格隔离的超参数随机搜索。"""
        logger.info(f"启动超参数优化: {n_trials} 次试验, 每次 {epochs} epochs")

        search_space = {
            'units_1': [64, 72, 96, 128],
            'dropout_1': [0.1, 0.15, 0.2],
            'units_2': [32, 48, 64],
            'dropout_2': [0.1, 0.15, 0.2],
            'dense_units': [24, 32, 48],
            'learning_rate': [0.0005, 0.001, 0.002],
            'batch_size': [256, 512],
            'use_gru': [True, False]
        }

        X_raw, y_raw, ids, _ = self.load_data()
        X_seq_raw, y_seq_raw, groups_seq = self.create_sequences(X_raw, y_raw, ids)

        unique_groups = np.unique(groups_seq)
        if len(unique_groups) < 2:
            raise ValueError("超参数搜索至少需要 2 个不同的 Sample_ID 样本组。")

        search_splits = min(4, len(unique_groups))
        gkf = GroupKFold(n_splits=search_splits)
        train_idx, val_idx = next(gkf.split(X_seq_raw, y_seq_raw, groups=groups_seq))

        X_train_raw, X_val_raw = X_seq_raw[train_idx], X_seq_raw[val_idx]
        y_train_raw, y_val_raw = y_seq_raw[train_idx], y_seq_raw[val_idx]

        logger.info(
            f"超参搜索采用 GroupKFold 隔离验证: train_groups={len(np.unique(groups_seq[train_idx]))}, "
            f"val_groups={len(np.unique(groups_seq[val_idx]))}"
        )

        best_score = float('inf')
        best_hp = self.hp.copy()

        for i in range(n_trials):
            current_hp = self.hp.copy()
            for key, values in search_space.items():
                current_hp[key] = random.choice(values)

            logger.info(f"Trial {i+1}/{n_trials}: 测试参数 {current_hp}")

            original_hp = self.hp
            self.hp = current_hp

            scaler_X, scaler_y = self.fit_scalers(X_train_raw, y_train_raw)
            X_train, y_train = self.transform_sequences(X_train_raw, y_train_raw, scaler_X, scaler_y)
            X_val, y_val = self.transform_sequences(X_val_raw, y_val_raw, scaler_X, scaler_y)

            K.clear_session()
            model = self.build_model((X_train.shape[1], X_train.shape[2]))

            param_count = model.count_params()
            logger.info(f"    参数量: {param_count:,} (预估体积: ~{param_count*4/1024:.1f} KB)")

            print(f"    正在训练 (Batch={current_hp['batch_size']})... 请留意下方进度")
            history = model.fit(
                X_train, y_train,
                epochs=epochs,
                batch_size=current_hp['batch_size'],
                validation_data=(X_val, y_val),
                verbose=2
            )

            val_loss = history.history['val_loss'][-1]
            logger.info(f"Trial {i+1} Result: val_loss={val_loss:.4f}")

            if val_loss < best_score:
                best_score = val_loss
                best_hp = current_hp.copy()
                logger.info(f"!!! 发现新最佳参数 (Loss: {best_score:.4f}) !!!")

            self.hp = original_hp
            del model
            K.clear_session()

        logger.info(f"超参数优化完成。最佳配置: {best_hp}")
        self.hp = best_hp
        return best_hp

    def load_data(self):
        """加载原始数据，不在这里做归一化，避免交叉验证泄漏。"""
        logger.info(f"正在加载训练数据: {self.data_path}")
        df = pd.read_csv(self.data_path, encoding='utf-8-sig')
        df.columns = [str(col).replace('\ufeff', '').strip() for col in df.columns]
        df = df.replace([np.inf, -np.inf], np.nan).dropna()

        target_col = 'Target_Panel'
        preferred_id_col = 'Sample_ID'

        if target_col not in df.columns:
            raise ValueError(f"缺少目标列 {target_col}")

        exclude_cols = [target_col]

        if preferred_id_col in df.columns:
            id_col = preferred_id_col
        else:
            first_col = df.columns[0]
            normalized_first_col = str(first_col).strip().lower().replace(' ', '').replace('-', '').replace('_', '')
            if normalized_first_col in ['sampleid', 'sample', 'id']:
                id_col = first_col
                logger.warning(f"未检测到标准列名 Sample_ID，已自动使用第一列作为样本标识列: {id_col}")
            else:
                raise ValueError(
                    f"未检测到样本标识列 Sample_ID。当前第一列为 {first_col}，请确认 CSV 第一列就是样本ID列。"
                )

        logger.info(f"检测到样本标识列: {id_col}，将按样本进行物理隔离处理。")
        exclude_cols.append(id_col)
        sample_ids = df[id_col].astype(str).values

        feature_cols = [c for c in df.columns if c not in exclude_cols]
        X_raw = df[feature_cols].values.astype(np.float32)
        y_raw = df[[target_col]].values.astype(np.float32)

        logger.info(f"成功加载数据: rows={len(df)}, features={len(feature_cols)}, sample_groups={len(pd.unique(sample_ids))}")
        return X_raw, y_raw, sample_ids, feature_cols

    def create_sequences(self, X, y, sample_ids):
        """构建时序窗口，并确保窗口不跨 Sample_ID 连续块。"""
        Xs, ys, groups = [], [], []

        if len(sample_ids) == 0:
            return np.array([], dtype=np.float32), np.array([], dtype=np.float32), np.array([])

        block_start = 0
        total_blocks = 0

        for i in range(1, len(sample_ids) + 1):
            is_block_end = (i == len(sample_ids)) or (sample_ids[i] != sample_ids[block_start])
            if not is_block_end:
                continue

            curr_X = X[block_start:i]
            curr_y = y[block_start:i]
            curr_group = sample_ids[block_start]
            total_blocks += 1

            if len(curr_X) > self.look_back:
                for j in range(len(curr_X) - self.look_back):
                    Xs.append(curr_X[j:(j + self.look_back)])
                    ys.append(curr_y[j + self.look_back])
                    groups.append(curr_group)

            block_start = i

        logger.info(f"按连续样本块构造序列完成: contiguous_blocks={total_blocks}, sequences={len(Xs)}")
        return np.array(Xs, dtype=np.float32), np.array(ys, dtype=np.float32), np.array(groups)

    def fit_scalers(self, X_train_seq, y_train):
        """仅基于训练折拟合 scaler。"""
        scaler_X = MinMaxScaler(feature_range=(0, 1))
        scaler_y = MinMaxScaler(feature_range=(0, 1))

        n_features = X_train_seq.shape[-1]
        scaler_X.fit(X_train_seq.reshape(-1, n_features))
        scaler_y.fit(y_train)
        return scaler_X, scaler_y

    def transform_sequences(self, X_seq, y_seq, scaler_X, scaler_y):
        """使用给定 scaler 变换 3D 序列和目标。"""
        original_shape = X_seq.shape
        X_scaled = scaler_X.transform(X_seq.reshape(-1, original_shape[-1])).reshape(original_shape)
        y_scaled = scaler_y.transform(y_seq)
        return X_scaled.astype(np.float32), y_scaled.astype(np.float32)

    def build_model(self, input_shape):
        """
        [轻量级版] 工业级混合模型: CNN-GRU + Physics Shortcut
        [CubeAI 适配版] 移除了 SlicingOpLambda，使用 Cropping1D
        """
        from tensorflow.keras.layers import Conv1D, GRU, LSTM, Flatten, Concatenate, Cropping1D
        from tensorflow.keras.models import Model

        inp = Input(shape=input_shape, name='sensor_input')

        x_cnn = Conv1D(filters=20, kernel_size=3, activation='relu', padding='same')(inp)
        x_cnn = BatchNormalization()(x_cnn)

        if self.hp.get('use_gru', True):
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

        steps = input_shape[0]
        x_cropped = Cropping1D(cropping=(steps - 1, 0))(inp)
        x_shortcut = Flatten()(x_cropped)
        x_shortcut_proj = Dense(8, activation='relu')(x_shortcut)

        combined = Concatenate()([x_rnn, x_shortcut_proj])

        x = Dense(self.hp['dense_units'], activation='relu', kernel_regularizer=l2(self.hp['l2_reg']))(combined)
        x = Dropout(self.hp['dropout_2'])(x)
        output = Dense(1, name='output')(x)

        optimizer = AdamW(
            learning_rate=self.hp['learning_rate'],
            weight_decay=self.hp['weight_decay']
        )

        model = Model(inputs=inp, outputs=output)
        model.compile(optimizer=optimizer, loss=physics_weighted_loss, metrics=['mae'])
        return model

    def cosine_decay_scheduler(self, epoch, lr):
        """余弦退火学习率调度"""
        if epoch < 5:
            return lr
        return self.hp['learning_rate'] * (0.5 * (1 + np.cos(np.pi * (epoch - 5) / 50))) + 1e-7

    def save_training_artifacts(self, model_path, scaler_x_path, scaler_y_path, config_path):
        """保存最佳模型相关产物。"""
        self.model.save(model_path)
        joblib.dump(self.scaler_X, scaler_x_path)
        joblib.dump(self.scaler_y, scaler_y_path)

        import json

        def convert_to_serializable(obj):
            if isinstance(obj, (np.integer, np.int64, np.int32)):
                return int(obj)
            if isinstance(obj, (np.floating, np.float64, np.float32)):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            return obj

        hp_serializable = {k: convert_to_serializable(v) for k, v in self.hp.items()}
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(hp_serializable, f, indent=4, ensure_ascii=False)

    def train_kfold(self, epochs=30, n_splits=4):
        """
        执行 Group K-Fold 交叉验证。
        每一折仅用训练集拟合 scaler，彻底避免归一化数据泄漏。
        最终保存真实温度单位下表现最优的那一折模型。
        """
        X_raw, y_raw, ids, _ = self.load_data()
        X_seq_raw, y_seq_raw, groups_seq = self.create_sequences(X_raw, y_raw, ids)

        logger.info(f"数据准备完成: shape={X_seq_raw.shape}, 样本数={len(np.unique(groups_seq))}")
        logger.info(f"启动 {n_splits} 折 Group-KFold 交叉验证 (按 Sample_ID 严格隔离)...")

        gkf = GroupKFold(n_splits=n_splits)
        fold_val_losses = []
        best_fold_val_loss = float('inf')
        best_fold_idx = -1
        best_artifact_dir = tempfile.mkdtemp(prefix='best_fold_artifacts_', dir=self.output_dir)
        best_eval_payload = None

        for fold, (train_idx, val_idx) in enumerate(gkf.split(X_seq_raw, y_seq_raw, groups=groups_seq)):
            val_sample_ids = np.unique(groups_seq[val_idx])
            logger.info(f"\n>>> Starting Fold {fold+1}/{n_splits}")
            logger.info(f"    验证集包含样本: {val_sample_ids[:5]}... (共{len(val_sample_ids)}个)")

            X_train_raw, X_val_raw = X_seq_raw[train_idx], X_seq_raw[val_idx]
            y_train_raw, y_val_raw = y_seq_raw[train_idx], y_seq_raw[val_idx]

            self.scaler_X, self.scaler_y = self.fit_scalers(X_train_raw, y_train_raw)
            X_train, y_train = self.transform_sequences(X_train_raw, y_train_raw, self.scaler_X, self.scaler_y)
            X_val, y_val = self.transform_sequences(X_val_raw, y_val_raw, self.scaler_X, self.scaler_y)

            K.clear_session()
            self.model = self.build_model((X_train.shape[1], X_train.shape[2]))

            param_count = self.model.count_params()
            logger.info(f"    模型参数量: {param_count:,}")
            logger.info(f"    预估 FP32 体积: ~{param_count*4/1024:.1f} KB")

            callbacks = [
                EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
                LearningRateScheduler(self.cosine_decay_scheduler),
                LRLogger()
            ]

            history = self.model.fit(
                X_train, y_train,
                epochs=epochs,
                batch_size=self.hp['batch_size'],
                validation_data=(X_val, y_val),
                callbacks=callbacks,
                verbose=2
            )

            self.evaluate(X_val, y_val, history, save_plot=False)
            fold_val_loss = float(np.min(history.history['val_loss']))
            fold_val_losses.append(fold_val_loss)

            logger.info(f"Fold {fold+1} 最优 val_loss: {fold_val_loss:.6f}")

            if fold_val_loss < best_fold_val_loss:
                best_fold_val_loss = fold_val_loss
                best_fold_idx = fold + 1
                best_eval_payload = (X_val.copy(), y_val.copy(), history)

                model_tmp = os.path.join(best_artifact_dir, 'best_lstm_model_kfold.keras')
                scaler_x_tmp = os.path.join(best_artifact_dir, 'scaler_X.pkl')
                scaler_y_tmp = os.path.join(best_artifact_dir, 'scaler_y.pkl')
                config_tmp = os.path.join(best_artifact_dir, 'model_hyperparameters.json')

                self.save_training_artifacts(model_tmp, scaler_x_tmp, scaler_y_tmp, config_tmp)
                logger.info(f">>> 已刷新当前最优折: Fold {best_fold_idx}, val_loss={best_fold_val_loss:.6f}")

        final_model_path = os.path.join(self.output_dir, 'best_lstm_model_kfold.keras')
        final_scaler_x_path = os.path.join(self.output_dir, 'scaler_X.pkl')
        final_scaler_y_path = os.path.join(self.output_dir, 'scaler_Y.pkl')
        final_config_path = os.path.join(self.output_dir, 'model_hyperparameters.json')

        shutil.copy2(os.path.join(best_artifact_dir, 'best_lstm_model_kfold.keras'), final_model_path)
        shutil.copy2(os.path.join(best_artifact_dir, 'scaler_X.pkl'), final_scaler_x_path)
        shutil.copy2(os.path.join(best_artifact_dir, 'scaler_y.pkl'), final_scaler_y_path)
        shutil.copy2(os.path.join(best_artifact_dir, 'model_hyperparameters.json'), final_config_path)

        logger.info(">>> 已保存按 val_loss 表现最优的折模型及预处理器...")
        logger.info(f"    - Best Fold: {best_fold_idx}")
        logger.info(f"    - Model: {os.path.basename(final_model_path)}")
        logger.info(f"    - Scaler X: {os.path.basename(final_scaler_x_path)}")
        logger.info(f"    - Scaler Y: {os.path.basename(final_scaler_y_path)}")
        logger.info(f"    - Params: {os.path.basename(final_config_path)}")
        logger.info(f"    - Best val_loss: {best_fold_val_loss:.6f}")

        if best_eval_payload is not None:
            self.evaluate(best_eval_payload[0], best_eval_payload[1], best_eval_payload[2], save_plot=True)

        avg_val_loss = np.mean(fold_val_losses)
        logger.info(f"\n【交叉验证结果】Average best val_loss over {n_splits} folds: {avg_val_loss:.6f}")

        shutil.rmtree(best_artifact_dir, ignore_errors=True)

    def evaluate(self, X_test, y_test, history, save_plot=True):
        """在真实温度单位下评估与可视化。"""
        y_pred_scaled = self.model.predict(X_test, verbose=0)

        y_test_inv = self.scaler_y.inverse_transform(y_test)
        y_pred_inv = self.scaler_y.inverse_transform(y_pred_scaled)

        high_temp_mask = (y_test_inv > 200).ravel()
        if np.any(high_temp_mask):
            high_temp_mae = mean_absolute_error(y_test_inv[high_temp_mask], y_pred_inv[high_temp_mask])
            logger.info(f"【高温段(>200C) 关键指标】MAE: {high_temp_mae:.4f} °C")
        else:
            high_temp_mae = None

        mse = mean_squared_error(y_test_inv, y_pred_inv)
        mae = mean_absolute_error(y_test_inv, y_pred_inv)
        r2 = r2_score(y_test_inv, y_pred_inv)

        logger.info(f"全局评估 - RMSE: {np.sqrt(mse):.4f} °C, MAE: {mae:.4f} °C, R2: {r2:.4f}")

        if save_plot:
            plt.figure(figsize=(15, 6))
            plt.plot(y_test_inv, label='Actual Temp', color='black', alpha=0.8)
            plt.plot(y_pred_inv, label='Predicted Temp', color='#ff4d4d', linestyle='--', alpha=0.9)

            diff = np.abs(y_test_inv - y_pred_inv)
            max_diff_idx = int(np.argmax(diff))
            plt.scatter(max_diff_idx, y_pred_inv[max_diff_idx], color='blue', s=100, label='Max Error Point')

            plt.title(f'Prediction (Physics-Aware Loss) R2={r2:.3f}, MAE={mae:.2f}°C')
            plt.legend()
            plt.savefig(os.path.join(self.output_dir, 'prediction_comparison_custom.png'))
            plt.close()

        return {
            'rmse': float(np.sqrt(mse)),
            'mae': float(mae),
            'r2': float(r2),
            'high_temp_mae': None if high_temp_mae is None else float(high_temp_mae)
        }


if __name__ == "__main__":
    print("="*50)
    print("   轻量级模型训练框架 (Target: ~200KB)")
    print("="*50)

    DATA_FILE = r"F:\温度模型\面板温度实验数据汇总\数据汇总-副本2\切割结果\长样本\特征\lstm_training_data.csv"
    OUTPUT_DIR = r"F:\温度模型\面板温度实验数据汇总\数据汇总-副本2\切割结果\长样本\特征\模型训练0413"
    ENABLE_OPT = True
    
    
    if os.path.exists(DATA_FILE):
        print(f"\n>>> 加载数据: {DATA_FILE}")
        
        base_hp = {
            "units_1": 72,
            "dropout_1": 0.15,
            "units_2": 48,
            "dropout_2": 0.1,
            "dense_units": 28,
            "learning_rate": 0.001,
            "weight_decay": 0.0001,
            "l2_reg": 0.0001,
            "batch_size": 512,
            "use_gru": True
        }


        # 将窗口大小修改为 60
        predictor = LSTMPredictor(DATA_FILE, OUTPUT_DIR, look_back=60, hyperparams=base_hp)

        if ENABLE_OPT:
            print("\n>>> [自动配置] 正在进行轻量级超参数搜索...")
            predictor.optimize_hyperparameters(n_trials=20, epochs=8)
        else:
            print(f">>> [自动配置] 跳过搜索，使用默认参数: {base_hp}")

        print("\n>>> 开始正式 K-Fold 训练...")
        print(">>> 已启用: 2折交叉验证 + 30轮训练 + 组隔离超参数搜索")
        predictor.train_kfold(epochs=30, n_splits=2)
    else:
        logger.error(f"数据文件未找到: {DATA_FILE}")
        logger.error("数据文件未找到")