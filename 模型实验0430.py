# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import os

# [关键修复] 强制禁用 GPU，解决 CUDA 初始化卡死问题
# 必须在 import tensorflow 之前设置，否则无效
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import json
import logging
import random
import joblib
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from tensorflow.keras.layers import Conv1D, GRU, LSTM, Dense, Dropout, BatchNormalization, Input
from tensorflow.keras.optimizers.experimental import AdamW
from tensorflow.keras.regularizers import l2
from tensorflow.keras.callbacks import EarlyStopping, LearningRateScheduler, ModelCheckpoint
import tensorflow.keras.backend as K
import sys


class Logger(object):
    def __init__(self, filename="train_log.txt"):
        self.terminal = sys.stdout
        self.log = open(filename, "a", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        pass


sys.stdout = Logger("train_log.txt")
sys.stderr = sys.stdout

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def asymmetric_residual_mae_loss(y_true, y_pred):
    """残差预测阶段使用非对称 MAE，对低估残差给予更高惩罚。"""
    error = y_pred - y_true
    under_penalty = 1.8
    weights = tf.where(error < 0.0, under_penalty, 1.0)
    return K.mean(weights * K.abs(error))


class LRLogger(tf.keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        lr = K.get_value(self.model.optimizer.learning_rate)
        logs['lr'] = lr


class PanelMetricsCallback(tf.keras.callbacks.Callback):
    """在每个 epoch 结束时基于还原后的绝对温度计算验证指标。"""
    def __init__(self, X_val, y_val_scaled, scaler_y, panel_targets, anchor_s1, high_temp_threshold=200.0):
        super().__init__()
        self.X_val = X_val
        self.y_val_scaled = y_val_scaled
        self.scaler_y = scaler_y
        self.panel_targets = np.asarray(panel_targets).reshape(-1, 1)
        self.anchor_s1 = np.asarray(anchor_s1).reshape(-1, 1)
        self.high_temp_threshold = high_temp_threshold

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        pred_scaled = self.model.predict(self.X_val, verbose=0)
        pred_delta = self.scaler_y.inverse_transform(pred_scaled).reshape(-1, 1)
        pred_panel = self.anchor_s1 + pred_delta

        panel_mae = float(mean_absolute_error(self.panel_targets, pred_panel))
        logs['val_panel_mae'] = panel_mae

        high_temp_mask = (self.panel_targets > self.high_temp_threshold).ravel()
        if np.any(high_temp_mask):
            high_temp_mae = float(mean_absolute_error(self.panel_targets[high_temp_mask], pred_panel[high_temp_mask]))
        else:
            high_temp_mae = np.nan
        logs['val_high_temp_mae'] = high_temp_mae

        if np.isnan(high_temp_mae):
            logger.info(f"Epoch {epoch + 1}: val_panel_mae={panel_mae:.4f} °C, val_high_temp_mae=nan")
        else:
            logger.info(f"Epoch {epoch + 1}: val_panel_mae={panel_mae:.4f} °C, val_high_temp_mae={high_temp_mae:.4f} °C")


# 固定的train/val/test样本划分配置（来自0420基准实验）
FIXED_SPLIT_CONFIG = {
    'train_groups': [
        "10号锅具__日期12-19-10-55-38_周期1_TEMP",
        "11号锅具_恒功_日期1-12-18-3-24_周期1_TEMP",
        "11号锅具_状态1_状态2_日期1-12-17-36-35_周期1_TEMP",
        "11锅具_未知状态_日期1-13-16-32-30_周期1_TEMP",
        "12号锅具__日期12-25-15-24-3_周期1_TEMP",
        "12号锅具__日期12-31-11-47-36_周期1_TEMP",
        "12号锅具__日期12-31-15-22-14_周期1_TEMP",
        "12号锅具_日期12-25-17-3-12_周期1_TEMP",
        "13号锅具_日期12-23-16-49-32_周期1_TEMP",
        "13号锅具_状态1_状态2_日期1-8-16-30-20_周期1_TEMP",
        "14号锅具__日期12-19-17-24-37_周期1_TEMP",
        "14号锅具_急升急降_日期1-21-16-42-18_周期1_TEMP",
        "14号锅具_日期1-13-10-53-7_周期1_TEMP",
        "14号锅具_日期1-13-11-42-25_周期1_TEMP",
        "14号锅具_日期12-30-10-31-50_周期1_TEMP",
        "15号锅具-日期12-29-17-15-7_周期1_TEMP",
        "15号锅具_偏锅功率三_日期1-28-10-15-54_周期1_TEMP",
        "15号锅具_大偏锅_日期1-23-11-36-17_周期1_TEMP",
        "15号锅具_急升急降日期1-21-15-56-57_周期1_TEMP",
        "15号锅具_日期1-14-16-10-48_周期1_TEMP",
        "16号锅具__日期12-19-11-52-3_周期1_TEMP",
        "16号锅具_偏锅_日期1-29-16-37-52_周期1_TEMP",
        "16号锅具_偏锅_日期1-29-17-20-33_周期1_TEMP",
        "16号锅具_日期1-19-16-13-13_周期1_TEMP",
        "16号锅具_日期1-6-17-56-48_周期1_TEMP",
        "16号锅具_日期12-19-15-47-4_周期1_TEMP",
        "17号锅具_状态1_状态2_日期1-9-15-22-22_周期1_TEMP",
        "18号锅具_日期1-15-15-49-43_周期1_TEMP",
        "18号锅具_日期12-23-15-1-43_周期1_TEMP",
        "18号锅具_日期12-29-15-9-46_周期1_TEMP",
        "1号锅具__日期12-24-17-48-8_周期1_TEMP",
        "20号锅具_缓升缓降_日期1-19-17-17-28_周期1_TEMP",
        "21号锅具_偏锅_日期1-28-10-59-18_周期1_TEMP",
        "21号锅具_偏锅急升急降_日期1-22-15-43-48_周期1_TEMP",
        "22号锅具_偏锅_日期1-29-15-23-4_周期1_TEMP",
        "2号锅具__日期12-24-11-54-15_周期1_TEMP",
        "2号锅具_状态1_状态2_日期1-7-16-51-53_周期1_TEMP",
        "3号锅具_日期12-22-11-47-46_周期1_TEMP",
        "3号锅具_日期12-29-16-14-0_周期1_TEMP",
        "4号锅具_日期1-15-11-30-45_周期1_TEMP",
        "4号锅具_缓升缓降_日期1-15-11-47-32_周期1_TEMP",
        "5号锅具__日期12-23-12-27-31_周期1_TEMP",
        "5号锅具__日期12-29-10-45-48_周期1_TEMP",
        "5号锅具_中心偏锅_日期1-22-17-28-31_周期1_TEMP",
        "5号锅具_偏锅_日期1-23-10-51-44_周期1_TEMP",
        "5号锅具_日期1-13-15-21-14_周期1_TEMP",
        "5号锅具_日期12-23-13-49-19_周期1_TEMP",
        "5号锅具_状态1_状态2_日期1-14-17-52-42_周期1_TEMP",
        "6号锅具__日期1-4-15-22-25_周期1_TEMP",
        "7号锅具_日期1-9-10-0-6_周期1_TEMP",
        "7号锅具_日期12-25-14-2-29_周期1_TEMP",
        "7号锅具_状态1_状态2_日期1-8-18-0-24_周期1_TEMP",
        "8号锅具_日期12-24-15-26-58_周期1_TEMP",
        "8号锅具_状态1_状态2_日期1-7-10-48-45_周期1_TEMP",
        "8号锅具_状态1_状态2_日期1-8-14-13-20_周期1_TEMP",
        "900号锅具_偏锅功率3_日期1-28-14-17-46_周期1_TEMP",
        "901号锅具_状态1_状态2_日期1-8-10-52-42_周期1_TEMP",
        "901锅具_日期12-22-16-46-39_周期1_TEMP",
        "902号锅具_日期1-15-16-45-15_周期1_TEMP",
        "902号锅具_日期12-22-18-5-47_周期1_TEMP",
        "902号锅具_状态1_状态2_日期1-7-11-43-54_周期1_TEMP",
        "904号锅具_日期1-6-17-16-3_周期1_TEMP",
        "904号锅具_状态1_状态2_日期1-15-17-34-20_周期1_TEMP",
        "904锅具_日期1-19-10-9-29_周期1_TEMP",
        "905号锅具_状态1_状态2_日期1-8-15-26-56_周期1_TEMP",
        "906号锅具_急升急降_日期1-20-14-12-36_周期1_TEMP",
        "906号锅具_状态1_状态2_日期1-9-11-42-38_周期1_TEMP",
        "9号锅具_日期12-24-10-43-9_周期1_TEMP",
        "9号锅具_破裂_日期1-7-17-53-27_周期1_TEMP",
        "正常锅具_偏锅_急升急降_日期1-22-11-8-42_周期1_TEMP",
        "正常锅具_急升急降_日期1-22-10-28-5_周期1_TEMP",
        "正常锅具_恒功_日期1-12-11-45-40_周期1_TEMP",
        "正常锅具_恒功_日期1-12-15-12-36_周期1_TEMP",
        "正常锅具_恒功变换_日期1-12-11-10-0_周期1_TEMP",
        "正常锅具_日期1-9-16-47-33_周期1_TEMP",
        "正常锅具_日期1-9-17-36-55_周期1_TEMP"
    ],
    'val_groups': [
        "11号锅具_日期1-14-15-24-40_周期1_TEMP",
        "11号锅具_状态1_状态2_日期1-9-10-49-14_周期1_TEMP",
        "15号锅具_日期1-14-17-2-10_周期1_TEMP",
        "15号锅具_日期12-19-17-58-45_周期1_TEMP",
        "4号锅具_日期12-22-15-28-19_周期1_TEMP",
        "5号锅具_日期1-21-10-51-12_周期1_TEMP",
        "904号锅具__日期12-24-17-6-42_周期1_TEMP",
        "正常锅具_二阶段_日期1-12-16-36-20_周期1_TEMP",
        "正常锅具_状态1_状态2_日期1-12-10-13-33_周期1_TEMP",
        "正常锅恒功变换_周期1_TEMP"
    ],
    'test_groups': [
        "15号锅具__日期12-22-10-19-6_周期1_TEMP",
        "15号锅具_急升急降_日期1-20-16-20-35_周期1_TEMP",
        "16号锅具_中心鼓包偏锅急升_日期1-22-16-23-39_周期1_TEMP",
        "16号锅具_缓升缓降_日期1-19-14-58-39_周期1_TEMP",
        "1号锅具__日期12-25-10-30-39_周期1_TEMP",
        "1号锅具_日期1-6-16-16-35_周期1_TEMP",
        "4号锅具_日期12-31-10-29-4_周期1_TEMP",
        "5号锅具_大面积测温_日期1-21-11-28-20_周期1_TEMP",
        "903号锅具__日期12-29-13-54-21_周期1_TEMP",
        "正常锅具_日期12-31-17-29-36_周期1_TEMP"
    ]
}


class LSTMPredictor:
    def __init__(self, data_path, output_dir, look_back=60, hyperparams=None, val_ratio=0.1, test_ratio=0.1, random_state=42):
        self.data_path = data_path
        self.output_dir = output_dir
        self.look_back = look_back
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.random_state = random_state
        self.model = None
        self.scaler_X = None
        self.scaler_y = None
        self.feature_cols = None
        self.target_col = 'Target_Delta_S1'
        self.absolute_target_col = 'Target_Panel'
        self.anchor_feature_col = 'S1'
        self.split_mode = 'fixed_split_config'

        self.hp = hyperparams if hyperparams else {
            'units_1': 32,
            'dropout_1': 0.1,
            'units_2': 16,
            'dropout_2': 0.1,
            'dense_units': 16,
            'learning_rate': 0.0005,
            'weight_decay': 1e-4,
            'l2_reg': 1e-4,
            'batch_size': 256,
            'use_gru': True,
            'conv_filters': 16,
            'kernel_size': 3
        }

        os.makedirs(output_dir, exist_ok=True)

    def load_data(self):
        """加载原始数据，使用残差标签训练，并保留绝对温度评估所需辅助列。"""
        logger.info(f"正在加载训练数据: {self.data_path}")
        df = pd.read_csv(self.data_path, encoding='utf-8-sig')
        df.columns = [str(col).replace('\ufeff', '').strip() for col in df.columns]
        df = df.replace([np.inf, -np.inf], np.nan).dropna()

        target_col = self.target_col
        panel_target_col = self.absolute_target_col
        anchor_col = self.anchor_feature_col
        preferred_id_col = 'Sample_ID'

        required_cols = [target_col, panel_target_col, anchor_col]
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"缺少必要列: {missing_cols}")

        # 仅排除标签列，S1(anchor_col) 保留在特征中参与训练
        exclude_cols = [target_col, panel_target_col]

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
        panel_targets = df[[panel_target_col]].values.astype(np.float32)
        anchor_s1 = df[[anchor_col]].values.astype(np.float32)
        self.feature_cols = feature_cols

        logger.info(
            f"成功加载数据: rows={len(df)}, features={len(feature_cols)}, sample_groups={len(pd.unique(sample_ids))}, "
            f"target={target_col}, eval_restore={panel_target_col}={anchor_col}+Δ"
        )
        logger.info(f"训练输入特征列（含锚点列 {anchor_col}）: {feature_cols}")
        return X_raw, y_raw, sample_ids, feature_cols, panel_targets, anchor_s1

    def create_sequences(self, X, y, sample_ids, panel_targets=None, anchor_s1=None):
        """构建时序窗口，并确保窗口不跨 Sample_ID 连续块，同时保留绝对评估辅助列。"""
        Xs, ys, groups = [], [], []
        panel_ys, anchor_ys = [], []

        if len(sample_ids) == 0:
            return {
                'X_seq': np.array([], dtype=np.float32),
                'y_seq': np.array([], dtype=np.float32),
                'groups': np.array([]),
                'panel_seq': np.array([], dtype=np.float32),
                'anchor_seq': np.array([], dtype=np.float32)
            }

        block_start = 0
        total_blocks = 0

        for i in range(1, len(sample_ids) + 1):
            is_block_end = (i == len(sample_ids)) or (sample_ids[i] != sample_ids[block_start])
            if not is_block_end:
                continue

            curr_X = X[block_start:i]
            curr_y = y[block_start:i]
            curr_panel = panel_targets[block_start:i] if panel_targets is not None else None
            curr_anchor = anchor_s1[block_start:i] if anchor_s1 is not None else None
            curr_group = sample_ids[block_start]
            total_blocks += 1

            if len(curr_X) > self.look_back:
                for j in range(len(curr_X) - self.look_back):
                    target_idx = j + self.look_back
                    Xs.append(curr_X[j:target_idx])
                    ys.append(curr_y[target_idx])
                    groups.append(curr_group)
                    if curr_panel is not None:
                        panel_ys.append(curr_panel[target_idx])
                    if curr_anchor is not None:
                        anchor_ys.append(curr_anchor[target_idx])

            block_start = i

        logger.info(f"按连续样本块构造序列完成: contiguous_blocks={total_blocks}, sequences={len(Xs)}")
        return {
            'X_seq': np.array(Xs, dtype=np.float32),
            'y_seq': np.array(ys, dtype=np.float32),
            'groups': np.array(groups),
            'panel_seq': np.array(panel_ys, dtype=np.float32) if panel_ys else np.array([], dtype=np.float32),
            'anchor_seq': np.array(anchor_ys, dtype=np.float32) if anchor_ys else np.array([], dtype=np.float32)
        }

    def split_holdout_by_group(self, X_seq, y_seq, groups, panel_seq=None, anchor_seq=None):
        """按 val_ratio/test_ratio 对样本组随机划分 train/val/test，物理隔离不同组。"""
        unique_groups = np.array(sorted(pd.unique(groups)))
        if len(unique_groups) < 3:
            raise ValueError("至少需要 3 个不同的 Sample_ID 才能做 train/val/test 划分。")

        rng = np.random.default_rng(self.random_state)
        shuffled = rng.permutation(unique_groups)

        n_total = len(shuffled)
        n_test  = max(1, int(np.round(n_total * self.test_ratio)))
        n_val   = max(1, int(np.round(n_total * self.val_ratio)))
        n_train = n_total - n_val - n_test

        if n_train < 1:
            raise ValueError(f"样本组数量不足以划分，total={n_total}, val={n_val}, test={n_test}")

        train_groups = set(shuffled[:n_train])
        val_groups   = set(shuffled[n_train:n_train + n_val])
        test_groups  = set(shuffled[n_train + n_val:])

        train_mask = np.array([g in train_groups for g in groups])
        val_mask   = np.array([g in val_groups   for g in groups])
        test_mask  = np.array([g in test_groups  for g in groups])

        self.split_mode = 'random_group_split'
        logger.info(
            f"【随机分组划分】train_groups={len(train_groups)}, val_groups={len(val_groups)}, test_groups={len(test_groups)}"
        )
        logger.info(f"train序列数={np.sum(train_mask)}, val序列数={np.sum(val_mask)}, test序列数={np.sum(test_mask)}")
        return {
            'X_train': X_seq[train_mask],
            'y_train': y_seq[train_mask],
            'train_groups': groups[train_mask],
            'panel_train': panel_seq[train_mask] if panel_seq is not None and len(panel_seq) else None,
            'anchor_train': anchor_seq[train_mask] if anchor_seq is not None and len(anchor_seq) else None,
            'X_val': X_seq[val_mask],
            'y_val': y_seq[val_mask],
            'val_groups': groups[val_mask],
            'panel_val': panel_seq[val_mask] if panel_seq is not None and len(panel_seq) else None,
            'anchor_val': anchor_seq[val_mask] if anchor_seq is not None and len(anchor_seq) else None,
            'X_test': X_seq[test_mask],
            'y_test': y_seq[test_mask],
            'test_groups': groups[test_mask],
            'panel_test': panel_seq[test_mask] if panel_seq is not None and len(panel_seq) else None,
            'anchor_test': anchor_seq[test_mask] if anchor_seq is not None and len(anchor_seq) else None
        }

    def fit_scalers(self, X_train_seq, y_train):
        """仅基于训练集拟合 scaler。"""
        scaler_X = MinMaxScaler(feature_range=(0, 1))
        scaler_y = MinMaxScaler(feature_range=(0, 1))

        n_features = X_train_seq.shape[-1]
        scaler_X.fit(X_train_seq.reshape(-1, n_features))
        scaler_y.fit(y_train)
        return scaler_X, scaler_y

    def transform_sequences(self, X_seq, y_seq, scaler_X, scaler_y, chunk_size=8000):
        """分块原地变换：峰值额外内存仅 ~chunk_size 行，避免整体复制导致 OOM。"""
        s = X_seq.shape
        X_seq = X_seq.copy() if not X_seq.flags['WRITEABLE'] else X_seq
        for start in range(0, s[0], chunk_size):
            end = min(start + chunk_size, s[0])
            X_seq[start:end] = (
                scaler_X.transform(X_seq[start:end].reshape(-1, s[-1]))
                         .reshape(end - start, s[1], s[2])
                         .astype(np.float32)
            )
        y_scaled = scaler_y.transform(y_seq).astype(np.float32)
        return X_seq, y_scaled

    def build_model(self, input_shape):
        """更偏向快速迭代的轻量级 CNN-RNN 混合模型。"""
        from tensorflow.keras.models import Model

        inp = Input(shape=input_shape, name='sensor_input')

        x_cnn = Conv1D(
            filters=self.hp.get('conv_filters', 12),
            kernel_size=self.hp.get('kernel_size', 3),
            activation='relu',
            padding='same'
        )(inp)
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
        x = Dense(self.hp['dense_units'], activation='relu', kernel_regularizer=l2(self.hp['l2_reg']))(x_rnn)
        x = Dropout(self.hp['dropout_2'])(x)
        output = Dense(1, name='output')(x)

        optimizer = AdamW(
            learning_rate=self.hp['learning_rate'],
            weight_decay=self.hp['weight_decay']
        )

        model = Model(inputs=inp, outputs=output)
        model.compile(optimizer=optimizer, loss=asymmetric_residual_mae_loss, metrics=['mae'])
        return model

    def cosine_decay_scheduler(self, epoch, lr):
        """按当前训练总轮数自适应的余弦退火学习率调度。"""
        total_epochs = max(1, int(getattr(self, 'current_total_epochs', 20)))
        warmup_epochs = min(3, max(1, total_epochs // 10))
        decay_epochs = max(1, total_epochs - warmup_epochs)
        min_lr = max(1e-6, self.hp['learning_rate'] * 0.02)

        if epoch < warmup_epochs:
            return self.hp['learning_rate']

        progress = min(epoch - warmup_epochs, decay_epochs)
        cosine = 0.5 * (1 + np.cos(np.pi * progress / decay_epochs))
        return self.hp['learning_rate'] * cosine + min_lr

    def evaluate(self, X_test, y_test, history=None, save_plot=True, plot_name='prediction_comparison_custom.png', groups=None, per_sample_metrics_path=None, panel_targets=None, anchor_s1=None):
        """在真实温度单位下评估与可视化，并将残差预测还原为绝对面板温度。"""
        y_pred_scaled = self.model.predict(X_test, verbose=0)

        y_test_delta = self.scaler_y.inverse_transform(y_test).reshape(-1, 1)
        y_pred_delta = self.scaler_y.inverse_transform(y_pred_scaled).reshape(-1, 1)

        if panel_targets is None or anchor_s1 is None:
            raise ValueError("evaluate 需要提供 panel_targets 和 anchor_s1，用于残差还原绝对温度。")

        panel_targets = np.asarray(panel_targets).reshape(-1, 1)
        anchor_s1 = np.asarray(anchor_s1).reshape(-1, 1)

        y_test_inv = panel_targets
        y_pred_inv = anchor_s1 + y_pred_delta
        delta_mae = mean_absolute_error(y_test_delta, y_pred_delta)
        logger.info(f"残差空间评估 (Target_Delta_S1) - Delta MAE: {delta_mae:.4f} °C")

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

        per_sample_metrics = []
        if groups is not None:
            groups = np.asarray(groups)
            unique_groups = sorted(pd.unique(groups))
            for group_id in unique_groups:
                mask = (groups == group_id)
                y_true_group = y_test_inv[mask]
                y_pred_group = y_pred_inv[mask]
                y_true_delta_group = y_test_delta[mask]
                y_pred_delta_group = y_pred_delta[mask]
                group_high_mask = (y_true_group > 200).ravel()
                per_sample_metrics.append({
                    'Sample_ID': str(group_id),
                    'sequence_count': int(np.sum(mask)),
                    'mae': float(mean_absolute_error(y_true_group, y_pred_group)),
                    'rmse': float(np.sqrt(mean_squared_error(y_true_group, y_pred_group))),
                    'r2': float(r2_score(y_true_group, y_pred_group)) if len(y_true_group) > 1 else None,
                    'high_temp_mae': float(mean_absolute_error(y_true_group[group_high_mask], y_pred_group[group_high_mask])) if np.any(group_high_mask) else None,
                    'delta_mae': float(mean_absolute_error(y_true_delta_group, y_pred_delta_group)),
                    'max_target': float(np.max(y_true_group)),
                    'min_target': float(np.min(y_true_group))
                })

            if per_sample_metrics_path:
                with open(per_sample_metrics_path, 'w', encoding='utf-8') as f:
                    json.dump(per_sample_metrics, f, indent=4, ensure_ascii=False)
                logger.info(f"已保存逐样本 test 指标: {per_sample_metrics_path}")

        if save_plot:
            plt.figure(figsize=(15, 6))
            plt.plot(y_test_inv, label='Actual Panel Temp', color='black', alpha=0.8)
            plt.plot(y_pred_inv, label='Predicted Panel Temp (S1 + Delta)', color='#ff4d4d', linestyle='--', alpha=0.9)

            diff = np.abs(y_test_inv - y_pred_inv)
            max_diff_idx = int(np.argmax(diff))
            plt.scatter(max_diff_idx, y_pred_inv[max_diff_idx], color='blue', s=100, label='Max Error Point')

            plt.title(f'Restored Panel Prediction R2={r2:.3f}, MAE={mae:.2f}°C')
            plt.legend()
            plt.savefig(os.path.join(self.output_dir, plot_name))
            plt.close()

        return {
            'rmse': float(np.sqrt(mse)),
            'mae': float(mae),
            'r2': float(r2),
            'high_temp_mae': None if high_temp_mae is None else float(high_temp_mae),
            'delta_mae': float(delta_mae),
            'per_sample_metrics': per_sample_metrics
        }

    def compute_feature_importance(self, X_eval, panel_targets, anchor_s1,
                                   baseline_mae=None, save_path=None, perm_chunk_size=2048):
        """置乱重要性：按块打乱单个特征，避免一次性申请大块临时内存。"""
        if self.feature_cols is None:
            logger.warning("feature_cols 为空，跳过特征重要性计算")
            return []
        if X_eval is None or len(X_eval) == 0:
            logger.warning("评估集为空，跳过特征重要性计算")
            return []

        pt = np.asarray(panel_targets).reshape(-1, 1)
        a1 = np.asarray(anchor_s1).reshape(-1, 1)

        pred_scaled = self.model.predict(X_eval, verbose=0)
        pred_delta  = self.scaler_y.inverse_transform(pred_scaled).reshape(-1, 1)
        pred_abs    = a1 + pred_delta
        base_mae    = float(mean_absolute_error(pt, pred_abs)) if baseline_mae is None else float(baseline_mae)

        rng = np.random.default_rng(self.random_state)
        rows = []
        logger.info("开始计算特征重要性（置乱法，按MAE劣化降序）...")

        # 只申请一次工作副本，避免每个特征都复制完整 3D 张量
        X_perm = np.empty_like(X_eval)
        n_samples = X_eval.shape[0]

        for feat_idx, feat_name in enumerate(self.feature_cols):
            np.copyto(X_perm, X_eval)
            perm = rng.permutation(n_samples)
            for start in range(0, n_samples, perm_chunk_size):
                end = min(start + perm_chunk_size, n_samples)
                X_perm[start:end, :, feat_idx] = X_eval[perm[start:end], :, feat_idx]

            p_scaled = self.model.predict(X_perm, verbose=0)
            p_delta  = self.scaler_y.inverse_transform(p_scaled).reshape(-1, 1)
            p_abs    = a1 + p_delta
            perm_mae = float(mean_absolute_error(pt, p_abs))
            gain     = perm_mae - base_mae

            rows.append({
                'feature':           feat_name,
                'baseline_mae':      base_mae,
                'permuted_mae':      perm_mae,
                'mae_increase':      gain,
            })
            logger.info(f"  {feat_name:30s}: permuted_mae={perm_mae:.4f}, +{gain:.4f}")

        rows.sort(key=lambda x: x['mae_increase'], reverse=True)
        for rank, row in enumerate(rows, start=1):
            row['rank'] = rank

        if save_path:
            with open(save_path, 'w', encoding='utf-8') as f:
                json.dump(rows, f, indent=4, ensure_ascii=False)
            logger.info(f"已保存特征重要性排名: {save_path}")

        return rows

    def save_training_artifacts(self, model_path, scaler_x_path, scaler_y_path, config_path, metrics_path=None, extra_payload=None):
        """保存最终模型、scaler、超参和评估信息。"""
        self.model.save(model_path)
        joblib.dump(self.scaler_X, scaler_x_path)
        joblib.dump(self.scaler_y, scaler_y_path)

        def convert_to_serializable(obj):
            if isinstance(obj, (np.integer, np.int64, np.int32)):
                return int(obj)
            if isinstance(obj, (np.floating, np.float64, np.float32)):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            return obj

        payload = {
            'hyperparameters': {k: convert_to_serializable(v) for k, v in self.hp.items()},
            'look_back': self.look_back,
            'val_ratio': self.val_ratio,
            'test_ratio': self.test_ratio,
            'feature_cols': self.feature_cols,
            'target_col': self.target_col,
            'restored_eval_target_col': self.absolute_target_col,
            'restore_formula': 'Target_Panel = S1 + Predicted_Delta',
            'split_mode': self.split_mode
        }
        if extra_payload:
            payload.update(extra_payload)

        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(payload, f, indent=4, ensure_ascii=False)

        if metrics_path and extra_payload and 'metrics' in extra_payload:
            with open(metrics_path, 'w', encoding='utf-8') as f:
                json.dump(extra_payload['metrics'], f, indent=4, ensure_ascii=False)

    def optimize_hyperparameters(self, n_trials=8, epochs=4, patience=2):
        """快速版随机搜索：减少试验数、缩短训练轮数、收窄搜索空间。"""
        logger.info(f"启动快速超参数优化: {n_trials} 次试验, 每次最多 {epochs} epochs")

        search_space = {
            'units_1': [64, 72, 80],
            'dropout_1': [0.1, 0.15, 0.2],
            'units_2': [32, 40, 48],
            'dropout_2': [0.1, 0.15],
            'dense_units': [20, 24, 28],
            'learning_rate': [0.0008, 0.001, 0.0012],
            'weight_decay': [5e-5, 1e-4, 2e-4],
            'l2_reg': [1e-4, 2e-4, 5e-4],
            'batch_size': [256, 512],
            'conv_filters': [8, 12, 16],
            'kernel_size': [3, 5],
            'use_gru': [True]
        }

        X_raw, y_raw, ids, _, panel_targets, anchor_s1 = self.load_data()
        seq_data = self.create_sequences(X_raw, y_raw, ids, panel_targets=panel_targets, anchor_s1=anchor_s1)
        split_data = self.split_holdout_by_group(
            seq_data['X_seq'],
            seq_data['y_seq'],
            seq_data['groups'],
            panel_seq=seq_data['panel_seq'],
            anchor_seq=seq_data['anchor_seq']
        )
        X_train_raw = split_data['X_train']
        y_train_raw = split_data['y_train']
        train_groups = split_data['train_groups']
        X_val_raw = split_data['X_val']
        y_val_raw = split_data['y_val']
        val_groups = split_data['val_groups']

        logger.info(
            f"超参搜索采用随机分组划分: train_sequences={len(X_train_raw)}, val_sequences={len(X_val_raw)}, test_sequences={len(split_data['X_test'])}, "
            f"train_groups={len(np.unique(train_groups))}, val_groups={len(np.unique(val_groups))}, test_groups={len(np.unique(split_data['test_groups']))}"
        )

        # ── 搜索阶段子采样：look_back 大时尤为关键，避免每个 trial 重复申请大块内存 ──
        max_search_samples = 60000
        rng_sub = np.random.default_rng(42)
        if len(X_train_raw) > max_search_samples:
            idx = rng_sub.choice(len(X_train_raw), max_search_samples, replace=False)
            X_tr_s, y_tr_s = X_train_raw[idx], y_train_raw[idx]
            logger.info(f"搜索阶段对训练集子采样: {len(X_train_raw)} -> {max_search_samples}")
        else:
            X_tr_s, y_tr_s = X_train_raw, y_train_raw
        if len(X_val_raw) > 20000:
            idx_v = rng_sub.choice(len(X_val_raw), 20000, replace=False)
            X_va_s, y_va_s = X_val_raw[idx_v], y_val_raw[idx_v]
            logger.info(f"搜索阶段对验证集子采样: {len(X_val_raw)} -> 20000")
        else:
            X_va_s, y_va_s = X_val_raw, y_val_raw

        # ── Scaler 只 fit 一次，transform 也只做一次，循环内不再重复 ──────────
        scaler_X, scaler_y = self.fit_scalers(X_tr_s, y_tr_s)
        X_train, y_train = self.transform_sequences(X_tr_s, y_tr_s, scaler_X, scaler_y)
        X_val, y_val     = self.transform_sequences(X_va_s, y_va_s, scaler_X, scaler_y)
        logger.info(f"搜索划分(子采样后): train={len(X_train)}, val={len(X_val)}")

        panel_metrics_cb = PanelMetricsCallback(
            X_val=X_val,
            y_val_scaled=y_val,
            scaler_y=scaler_y,
            panel_targets=split_data['panel_val'][idx_v] if len(X_val_raw) > 20000 else split_data['panel_val'],
            anchor_s1=split_data['anchor_val'][idx_v] if len(X_val_raw) > 20000 else split_data['anchor_val']
        )

        best_score = float('inf')
        best_hp = self.hp.copy()

        for i in range(n_trials):
            current_hp = self.hp.copy()
            current_hp.update({k: random.choice(values) for k, values in search_space.items()})
            logger.info(f"Trial {i + 1}/{n_trials}: 测试参数 {current_hp}")

            self.hp = current_hp
            K.clear_session()
            model = self.build_model((X_train.shape[1], X_train.shape[2]))

            param_count = model.count_params()
            logger.info(f"    参数量: {param_count:,} (预估体积: ~{param_count * 4 / 1024:.1f} KB)")

            self.current_total_epochs = epochs
            callbacks = [
                panel_metrics_cb,
                EarlyStopping(monitor='val_panel_mae', patience=patience, mode='min', restore_best_weights=True),
                LearningRateScheduler(self.cosine_decay_scheduler),
                LRLogger()
            ]

            history = model.fit(
                X_train, y_train,
                epochs=epochs,
                batch_size=current_hp['batch_size'],
                validation_data=(X_val, y_val),
                callbacks=callbacks,
                verbose=2
            )

            val_panel_mae = float(np.min(history.history['val_panel_mae']))
            logger.info(f"Trial {i + 1} Result: best_val_panel_mae={val_panel_mae:.6f} °C")

            if val_panel_mae < best_score:
                best_score = val_panel_mae
                best_hp = current_hp.copy()
                logger.info(f"!!! 发现新最佳参数 (best_val_panel_mae: {best_score:.6f} °C) !!!")

            del model
            K.clear_session()

        logger.info(f"快速超参数优化完成。最佳配置: {best_hp}，best_val_panel_mae={best_score:.6f} °C")
        self.hp = best_hp
        return best_hp

    def summarize_split_distribution(self, y_values, groups, split_name, panel_values=None, anchor_values=None):
        """汇总指定数据划分的残差目标分布、绝对温度分布与高温占比。"""
        y_values = np.asarray(y_values).reshape(-1)
        groups = np.asarray(groups)
        target_for_summary = np.asarray(panel_values).reshape(-1) if panel_values is not None and len(panel_values) else y_values
        high_temp_mask = target_for_summary > 200
        summary = {
            'split_name': split_name,
            'sequence_count': int(len(y_values)),
            'group_count': int(len(pd.unique(groups))),
            'residual_target_min': float(np.min(y_values)),
            'residual_target_max': float(np.max(y_values)),
            'residual_target_mean': float(np.mean(y_values)),
            'residual_target_std': float(np.std(y_values)),
            'target_min': float(np.min(target_for_summary)),
            'target_max': float(np.max(target_for_summary)),
            'target_mean': float(np.mean(target_for_summary)),
            'target_std': float(np.std(target_for_summary)),
            'high_temp_count': int(np.sum(high_temp_mask)),
            'high_temp_ratio': float(np.mean(high_temp_mask)) if len(target_for_summary) > 0 else 0.0,
            'groups': sorted(pd.unique(groups).tolist())
        }
        if anchor_values is not None and len(anchor_values):
            anchor_values = np.asarray(anchor_values).reshape(-1)
            summary['s1_min'] = float(np.min(anchor_values))
            summary['s1_max'] = float(np.max(anchor_values))
            summary['s1_mean'] = float(np.mean(anchor_values))
            summary['s1_std'] = float(np.std(anchor_values))
        logger.info(
            f"{split_name} 分布统计: sequences={summary['sequence_count']}, groups={summary['group_count']}, "
            f"residual_mean={summary['residual_target_mean']:.2f}, panel_mean={summary['target_mean']:.2f}, "
            f"panel_max={summary['target_max']:.2f}, high_temp_ratio={summary['high_temp_ratio']:.4f}"
        )
        return summary

    def train_final_model(self, epochs=35, patience=8):
        """最终训练：按随机分组 holdout 划分训练，并以绝对温度验证指标选模。"""
        X_raw, y_raw, ids, _, panel_targets, anchor_s1 = self.load_data()
        seq_data = self.create_sequences(X_raw, y_raw, ids, panel_targets=panel_targets, anchor_s1=anchor_s1)
        split_data = self.split_holdout_by_group(
            seq_data['X_seq'],
            seq_data['y_seq'],
            seq_data['groups'],
            panel_seq=seq_data['panel_seq'],
            anchor_seq=seq_data['anchor_seq']
        )
        X_train_raw = split_data['X_train']
        y_train_raw = split_data['y_train']
        train_groups = split_data['train_groups']
        panel_train = split_data['panel_train']
        anchor_train = split_data['anchor_train']
        X_val_raw = split_data['X_val']
        y_val_raw = split_data['y_val']
        val_groups = split_data['val_groups']
        panel_val = split_data['panel_val']
        anchor_val = split_data['anchor_val']
        X_test_raw = split_data['X_test']
        y_test_raw = split_data['y_test']
        test_groups = split_data['test_groups']
        panel_test = split_data['panel_test']
        anchor_test = split_data['anchor_test']

        logger.info("开始最终训练（随机分组划分 train/val/test，不使用交叉验证）...")
        logger.info(
            f"训练/验证/测试划分: train_sequences={len(X_train_raw)}, val_sequences={len(X_val_raw)}, test_sequences={len(X_test_raw)}, "
            f"train_groups={len(np.unique(train_groups))}, val_groups={len(np.unique(val_groups))}, test_groups={len(np.unique(test_groups))}"
        )

        split_diagnostics = {
            'train': self.summarize_split_distribution(y_train_raw, train_groups, 'train', panel_values=panel_train, anchor_values=anchor_train),
            'val': self.summarize_split_distribution(y_val_raw, val_groups, 'val', panel_values=panel_val, anchor_values=anchor_val),
            'test': self.summarize_split_distribution(y_test_raw, test_groups, 'test', panel_values=panel_test, anchor_values=anchor_test)
        }

        self.scaler_X, self.scaler_y = self.fit_scalers(X_train_raw, y_train_raw)
        X_train, y_train = self.transform_sequences(X_train_raw, y_train_raw, self.scaler_X, self.scaler_y)
        X_val, y_val     = self.transform_sequences(X_val_raw, y_val_raw, self.scaler_X, self.scaler_y)
        # 延迟处理测试集：训练期间不占用 X_test 内存
        X_test_raw_hold, y_test_raw_hold = X_test_raw, y_test_raw
        X_test_raw = None
        y_test_raw = None

        K.clear_session()
        self.model = self.build_model((X_train.shape[1], X_train.shape[2]))

        param_count = self.model.count_params()
        logger.info(f"最终模型参数量: {param_count:,}")
        logger.info(f"预估 FP32 体积: ~{param_count * 4 / 1024:.1f} KB")

        panel_metrics_cb = PanelMetricsCallback(
            X_val=X_val,
            y_val_scaled=y_val,
            scaler_y=self.scaler_y,
            panel_targets=panel_val,
            anchor_s1=anchor_val
        )

        # ModelCheckpoint 保存 val_panel_mae 最低的那一轮权重（临时文件，训练后加载回来）
        ckpt_path = os.path.join(self.output_dir, '_best_ckpt_tmp.keras')
        self.current_total_epochs = epochs
        callbacks = [
            panel_metrics_cb,
            ModelCheckpoint(
                filepath=ckpt_path,
                monitor='val_panel_mae',
                mode='min',
                save_best_only=True,
                save_weights_only=False,
                verbose=1
            ),
            EarlyStopping(monitor='val_panel_mae', mode='min', patience=patience, restore_best_weights=True),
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

        # 从 checkpoint 加载最优权重（双保险：弥补 EarlyStopping 未触发时的边缘情况）
        if os.path.exists(ckpt_path):
            self.model.load_weights(ckpt_path)
            logger.info(f"已从 checkpoint 加载 val_panel_mae 最优权重: {ckpt_path}")
            try:
                os.remove(ckpt_path)
            except Exception:
                pass

        # 训练完成后再 transform 测试集，降低训练期间峰值内存
        X_test, y_test = self.transform_sequences(X_test_raw_hold, y_test_raw_hold, self.scaler_X, self.scaler_y)
        X_test_raw_hold = None
        y_test_raw_hold = None

        per_sample_metrics_path = os.path.join(self.output_dir, 'test_per_sample_metrics.json')
        metrics = self.evaluate(
            X_test,
            y_test,
            history=history,
            save_plot=True,
            plot_name='prediction_comparison_test.png',
            groups=test_groups,
            per_sample_metrics_path=per_sample_metrics_path,
            panel_targets=panel_test,
            anchor_s1=anchor_test
        )

        # ── 特征重要性（置乱法）────────────────────────────────────────
        fi_path = os.path.join(self.output_dir, 'feature_importance_ranking.json')
        feature_importance = self.compute_feature_importance(
            X_test, panel_test, anchor_test,
            baseline_mae=metrics['mae'],
            save_path=fi_path
        )
        metrics['feature_importance_top10'] = feature_importance[:10]

        best_val_panel_mae = float(np.min(history.history['val_panel_mae']))
        logger.info(f"最终训练完成，best_val_panel_mae={best_val_panel_mae:.6f} °C")
        logger.info("最终结果仅基于还原后的绝对温度 test 集汇报（S1 + Delta 还原）。")

        model_path = os.path.join(self.output_dir, 'best_lstm_model_holdout.keras')
        scaler_x_path = os.path.join(self.output_dir, 'scaler_X.pkl')
        scaler_y_path = os.path.join(self.output_dir, 'scaler_Y.pkl')
        config_path = os.path.join(self.output_dir, 'model_hyperparameters.json')
        metrics_path = os.path.join(self.output_dir, 'test_metrics.json')
        split_path = os.path.join(self.output_dir, 'split_diagnostics.json')

        with open(split_path, 'w', encoding='utf-8') as f:
            json.dump(split_diagnostics, f, indent=4, ensure_ascii=False)
        logger.info(f"已保存划分统计信息: {split_path}")

        self.save_training_artifacts(
            model_path=model_path,
            scaler_x_path=scaler_x_path,
            scaler_y_path=scaler_y_path,
            config_path=config_path,
            metrics_path=metrics_path,
            extra_payload={
                'best_val_panel_mae': best_val_panel_mae,
                'train_groups': sorted(pd.unique(train_groups).tolist()),
                'val_groups': sorted(pd.unique(val_groups).tolist()),
                'test_groups': sorted(pd.unique(test_groups).tolist()),
                'split_diagnostics': split_diagnostics,
                'metrics': metrics
            }
        )

        logger.info("已保存最终模型及预处理器...")
        logger.info(f"    - Model: {os.path.basename(model_path)}")
        logger.info(f"    - Scaler X: {os.path.basename(scaler_x_path)}")
        logger.info(f"    - Scaler Y: {os.path.basename(scaler_y_path)}")
        logger.info(f"    - Params: {os.path.basename(config_path)}")
        logger.info(f"    - Metrics: {os.path.basename(metrics_path)}")
        logger.info(f"    - Split diagnostics: {os.path.basename(split_path)}")
        logger.info(f"    - Per-sample test metrics: {os.path.basename(per_sample_metrics_path)}")
        logger.info(f"    - Feature importance: {os.path.basename(fi_path)}")
        logger.info(f"    - Best val_panel_mae: {best_val_panel_mae:.6f} °C")
        logger.info("特征重要性 Top10（MAE劣化降序）:")
        for row in feature_importance[:10]:
            logger.info(f"    #{row['rank']:02d}  {row['feature']:30s}  +{row['mae_increase']:.4f} °C MAE")

        return metrics


if __name__ == "__main__":
    print("=" * 50)
    print("   轻量级模型训练框架 (0416快速版)")
    print("=" * 50)

    DATA_FILE = r"F:\温度模型\面板温度实验数据汇总\4月新数据-汇总\特征0429\lstm_training_data_residual.csv"
    OUTPUT_DIR = r"F:\温度模型\面板温度实验数据汇总\4月新数据-汇总\特征0429\模型0430"

    ENABLE_OPT = False
    QUICK_SEARCH_TRIALS = 24
    QUICK_SEARCH_EPOCHS = 10
    QUICK_SEARCH_PATIENCE = 5
    FINAL_EPOCHS = 35
    FINAL_PATIENCE = 8
    VAL_RATIO = 0.1
    TEST_RATIO = 0.1

    if os.path.exists(DATA_FILE):
        print(f"\n>>> 加载数据: {DATA_FILE}")

        base_hp = {
            "units_1": 72,
            "dropout_1": 0.15,
            "units_2": 40,
            "dropout_2": 0.15,
            "dense_units": 24,
            "learning_rate": 0.001,
            "weight_decay": 0.0001,
            "l2_reg": 0.0002,
            "batch_size": 256,
            "use_gru": True,
            "conv_filters": 12,
            "kernel_size": 3
        }

        predictor = LSTMPredictor(
            data_path=DATA_FILE,
            output_dir=OUTPUT_DIR,
            look_back=60,
            hyperparams=base_hp,
            val_ratio=VAL_RATIO,
            test_ratio=TEST_RATIO,
            random_state=42
        )

        if ENABLE_OPT:
            print("\n>>> [快速模式] 正在进行超参数搜索（单seed、随机分组 train/val/test 划分、按val_panel_mae选优）...")
            print(f">>> 搜索配置: trials={QUICK_SEARCH_TRIALS}, epochs={QUICK_SEARCH_EPOCHS}, patience={QUICK_SEARCH_PATIENCE}, search_metric=val_panel_mae")
            predictor.optimize_hyperparameters(
                n_trials=QUICK_SEARCH_TRIALS,
                epochs=QUICK_SEARCH_EPOCHS,
                patience=QUICK_SEARCH_PATIENCE
            )
        else:
            print(f">>> [快速模式] 跳过搜索，使用微调后的默认参数: {base_hp}")

        print("\n>>> 开始正式训练...")
        print(f">>> 训练配置: final_epochs={FINAL_EPOCHS}, final_patience={FINAL_PATIENCE}, 单seed=42, batch_size={base_hp['batch_size']}, lr={base_hp['learning_rate']}")
        print(">>> 已启用: residual target训练 + S1+Delta 还原绝对温度 + 随机分组划分(val/test各10%) + val_panel_mae监控 + val_panel_mae选checkpoint/EarlyStopping + 自适应余弦退火 + 仅test汇报 + 保存Scaler + 导出逐样本指标"
        )
        predictor.train_final_model(epochs=FINAL_EPOCHS, patience=FINAL_PATIENCE)
    else:
        logger.error(f"数据文件未找到: {DATA_FILE}")
        logger.error("数据文件未找到")
