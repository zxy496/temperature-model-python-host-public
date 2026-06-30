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
from tensorflow.keras.callbacks import EarlyStopping, LearningRateScheduler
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

# 固定的train/val/test样本划分配置（来自0418基准实验）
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
        """加载原始数据，使用残差标签训练，并保留绝对温度评估所需辅助列。特征列按 CSV 原始顺序读取。"""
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
        logger.info(f"输入特征列按 CSV 原始顺序读取，共 {len(feature_cols)} 维: {feature_cols}")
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
        """按固定的Sample_ID列表做train/val/test划分，并同步辅助评估列。"""
        unique_groups = np.array(sorted(pd.unique(groups)))
        if len(unique_groups) < 3:
            raise ValueError("至少需要 3 个不同的 Sample_ID 才能做 train/val/test 划分。")

        # 使用固定的划分配置
        train_groups = set(FIXED_SPLIT_CONFIG['train_groups'])
        val_groups = set(FIXED_SPLIT_CONFIG['val_groups'])
        test_groups = set(FIXED_SPLIT_CONFIG['test_groups'])
        
        # 检查数据中的样本是否在配置中
        data_groups_set = set(unique_groups)
        configured_groups = train_groups | val_groups | test_groups
        
        missing_in_config = data_groups_set - configured_groups
        missing_in_data = configured_groups - data_groups_set
        
        if missing_in_config:
            logger.warning(f"数据中存在但未在固定配置中的样本组 ({len(missing_in_config)}个): {list(missing_in_config)[:5]}...")
            logger.warning("这些样本将被忽略，不参与训练！")
        
        if missing_in_data:
            logger.warning(f"固定配置中存在但数据中缺失的样本组 ({len(missing_in_data)}个): {list(missing_in_data)[:5]}...")
        
        # 只保留同时存在于配置和数据中的样本组
        train_groups = train_groups & data_groups_set
        val_groups = val_groups & data_groups_set
        test_groups = test_groups & data_groups_set

        if not train_groups or not val_groups or not test_groups:
            raise ValueError(
                f"固定划分后某个集合为空！train={len(train_groups)}, "
                f"val={len(val_groups)}, test={len(test_groups)}"
            )

        train_mask = np.array([g in train_groups for g in groups])
        val_mask = np.array([g in val_groups for g in groups])
        test_mask = np.array([g in test_groups for g in groups])

        if not np.any(train_mask) or not np.any(val_mask) or not np.any(test_mask):
            raise ValueError("固定划分后train/val/test某个集合的序列数为0，请检查配置。")

        logger.info(
            f"【固定划分】按0418基准配置划分: train_groups={len(train_groups)}, "
            f"val_groups={len(val_groups)}, test_groups={len(test_groups)}"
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

    def transform_sequences(self, X_seq, y_seq, scaler_X, scaler_y):
        """使用给定 scaler 变换 3D 序列和目标。"""
        original_shape = X_seq.shape
        X_scaled = scaler_X.transform(X_seq.reshape(-1, original_shape[-1])).reshape(original_shape)
        y_scaled = scaler_y.transform(y_seq)
        return X_scaled.astype(np.float32), y_scaled.astype(np.float32)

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
        """余弦退火学习率调度。"""
        warmup_epochs = 3
        decay_epochs = 20
        min_lr = 1e-7

        if epoch < warmup_epochs:
            return lr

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
            'restore_formula': 'Target_Panel = S1 + Predicted_Delta'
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
            'dropout_1': [0.1, 0.15],
            'units_2': [32, 40, 48],
            'dropout_2': [0.1],
            'dense_units': [20, 24, 28],
            'learning_rate': [0.001, 0.0015],
            'batch_size': [512],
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
            f"超参搜索采用固定 train/val 划分: train_sequences={len(X_train_raw)}, val_sequences={len(X_val_raw)}, "
            f"train_groups={len(np.unique(train_groups))}, val_groups={len(np.unique(val_groups))}"
        )

        best_score = float('inf')
        best_hp = self.hp.copy()

        for i in range(n_trials):
            current_hp = self.hp.copy()
            current_hp.update({k: random.choice(values) for k, values in search_space.items()})
            logger.info(f"Trial {i + 1}/{n_trials}: 测试参数 {current_hp}")

            self.hp = current_hp
            scaler_X, scaler_y = self.fit_scalers(X_train_raw, y_train_raw)
            X_train, y_train = self.transform_sequences(X_train_raw, y_train_raw, scaler_X, scaler_y)
            X_val, y_val = self.transform_sequences(X_val_raw, y_val_raw, scaler_X, scaler_y)

            K.clear_session()
            model = self.build_model((X_train.shape[1], X_train.shape[2]))

            param_count = model.count_params()
            logger.info(f"    参数量: {param_count:,} (预估体积: ~{param_count * 4 / 1024:.1f} KB)")

            callbacks = [
                EarlyStopping(monitor='val_loss', patience=patience, restore_best_weights=True),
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

            val_loss = float(np.min(history.history['val_loss']))
            logger.info(f"Trial {i + 1} Result: best_val_loss={val_loss:.6f}")

            if val_loss < best_score:
                best_score = val_loss
                best_hp = current_hp.copy()
                logger.info(f"!!! 发现新最佳参数 (best_val_loss: {best_score:.6f}) !!!")

            del model
            K.clear_session()

        logger.info(f"快速超参数优化完成。最佳配置: {best_hp}")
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

    def train_final_model(self, epochs=40, patience=8):
        """完整版最终训练：保留固定 holdout 评估方式，延长正式训练轮数。"""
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

        logger.info("开始最终训练（固定 train/val/test 分组，不使用交叉验证）...")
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
        X_val, y_val = self.transform_sequences(X_val_raw, y_val_raw, self.scaler_X, self.scaler_y)
        X_test, y_test = self.transform_sequences(X_test_raw, y_test_raw, self.scaler_X, self.scaler_y)

        K.clear_session()
        self.model = self.build_model((X_train.shape[1], X_train.shape[2]))

        param_count = self.model.count_params()
        logger.info(f"最终模型参数量: {param_count:,}")
        logger.info(f"预估 FP32 体积: ~{param_count * 4 / 1024:.1f} KB")

        callbacks = [
            EarlyStopping(monitor='val_loss', patience=patience, restore_best_weights=True),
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
        best_val_loss = float(np.min(history.history['val_loss']))
        logger.info(f"最终训练完成，best_val_loss={best_val_loss:.6f}")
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
                'best_val_loss': best_val_loss,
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
        logger.info(f"    - Best val_loss: {best_val_loss:.6f}")

        return metrics


if __name__ == "__main__":
    print("=" * 50)
    print("   0420模型训练框架 (固定最优超参数 + 完整版正式训练)")
    print("=" * 50)

    # 基于 0418 特征基线 + S_Median_Rise 增量实验
    DATA_FILE = r"F:\温度模型\面板温度实验数据汇总\长样本\特征0418_残差版\lstm_training_data_residual.csv"
    OUTPUT_DIR = r"F:\温度模型\面板温度实验数据汇总\长样本\特征0418_残差版\模型训练0423"

    # 已搜索得到的最优超参数（来自 0418 基线实验），直接固定，跳过搜索
    ENABLE_OPT = False
    FINAL_EPOCHS = 20
    FINAL_PATIENCE = 8

    if os.path.exists(DATA_FILE):
        print(f"\n>>> 加载数据: {DATA_FILE}")

        best_hp = {
            "units_1": 64,
            "dropout_1": 0.15,
            "units_2": 48,
            "dropout_2": 0.1,
            "dense_units": 20,
            "learning_rate": 0.001,
            "weight_decay": 0.0001,
            "l2_reg": 0.0001,
            "batch_size": 512,
            "use_gru": True,
            "conv_filters": 12,
            "kernel_size": 3
        }

        predictor = LSTMPredictor(
            data_path=DATA_FILE,
            output_dir=OUTPUT_DIR,
            look_back=60,
            hyperparams=best_hp,
            val_ratio=0.1,
            test_ratio=0.1,
            random_state=42
        )

        if ENABLE_OPT:
            print("\n>>> [快速模式] 正在进行超参数搜索（单seed、固定 train/val 分组）...")
            predictor.optimize_hyperparameters(n_trials=8, epochs=4, patience=2)
        else:
            print(f">>> [固定超参数模式] 直接使用最优超参: {best_hp}")

        print("\n>>> 开始正式训练...")
        print(f">>> 完整版训练配置: final_epochs={FINAL_EPOCHS}, final_patience={FINAL_PATIENCE}, 单seed=42")
        print(">>> 已启用: residual target训练 + S1+Delta 还原绝对温度 + 特征列按 CSV 原始顺序读取 + 固定 train/val/test 分组 + EarlyStopping + 最小val_loss选优 + 仅test汇报 + 保存Scaler + 导出逐样本指标"
        )
        predictor.train_final_model(epochs=FINAL_EPOCHS, patience=FINAL_PATIENCE)
    else:
        logger.error(f"数据文件未找到: {DATA_FILE}")
        logger.error("数据文件未找到")
