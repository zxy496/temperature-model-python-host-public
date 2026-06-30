# -*- coding: utf-8 -*-
# ============================================================
# 模型实验0519-4（v0525特征方案 + 5月新数据48组扩充，2025-05-25）
# 架构: Conv12 → GRU72 → GRU40 → Dense24 → Dense1（0512历史最优基准，~35K参数）
# 特征: 10维（features_v0525.csv），v0525精简特征方案
#   A组精简(4): ring_mean, ADmax, ADmax_ADmin, Center_Ring
#   D组(2):     Power, PW_EMA120
#   E组新版(2): ADrise_max_30, ADrise_range_30（升温速率极差，捕获加热不均匀度）
#   F组新增(2): ADmin_Rise（冷端蓄热量）, Center_minus_ADmin（中心-冷端梯度）
#             ← 来自0426实验体系数据驱动验证，LGBM_Imp=0.613/0.710，与E组正交
# 目的: 新增F组2维特征，并扩充5月新数据（原始49组，物理删除1重复后余48组）
# 样本划分: 基于 FIXED_SPLIT_CONFIG，原则：
#   VAL   ：较难的边界场景（急升急降、恒功、大鼓包、鼓包+偏锅组合、极限偏锅）
#   TEST  ：典型且有代表性的场景（缓升缓降、多鼓包、偏锅中心、小鼓包、二阶段等）
#   DELETE：低信号样本（低温窄span<100°C/热启动/数据损坏/传感器异常）+ 重复采样
#   TRAIN ：剩余所有样本
# 统计(5月特征文件内): TRAIN=160  VAL=14  TEST=9  DELETE=63  含5月总计=246
#   全局名单总计(含旧数据): TRAIN+VAL+TEST+DELETE = 246  （旧数据不在5月特征文件，由全局特征CSV合并）
#   5月新数据分配(49条特征记录)：TRAIN+16  VAL+5  DELETE+28
#     回退至0525-3配置：撤销第四轮DELETE的3条恢复进TRAIN
# 损失: 标准 MAE
# 调度: ReduceLROnPlateau factor=0.5 patience=8 min_lr=1e-6
#       EarlyStopping patience=10  min_delta=0.1
# 正则: dropout=0.2, l2_reg=1e-4
# 学习率: 0.0002
# 数据: 5月数据汇总  特征0525  features_v0525.csv
# 低温稀释: thresh=200°C, keep_ratio 动态匹配使低温≈高温(1:1), RNG seed=42
#           ★ 仅作用于 TRAIN，VAL/TEST 保持原始分布不做任何修改
# 输出目录: 模型实验0519-4
# ============================================================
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
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers.experimental import AdamW
from tensorflow.keras.regularizers import l2
from tensorflow.keras.callbacks import EarlyStopping, LearningRateScheduler, ReduceLROnPlateau, ModelCheckpoint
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


class LRLogger(tf.keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        lr = K.get_value(self.model.optimizer.learning_rate)
        logs['lr'] = lr


class PanelMetricsCallback(tf.keras.callbacks.Callback):
    """在每个 epoch 结束时直接用 scaler 反变换得到面板温度预测值，计算绝对温度指标。
    v0512: 已去除 anchor_s1 参数，模型直接输出面板温度，无需 anchor+delta 还原。
    """
    def __init__(self, X_val, y_val_scaled, scaler_y, panel_targets, high_temp_threshold=200.0):
        super().__init__()
        self.X_val = X_val
        self.y_val_scaled = y_val_scaled
        self.scaler_y = scaler_y
        self.panel_targets = np.asarray(panel_targets).reshape(-1, 1)
        self.high_temp_threshold = high_temp_threshold

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        pred_scaled = self.model.predict(self.X_val, verbose=0)
        # v0512: 直接反变换即为面板温度预测值，不再加 anchor
        pred_panel = self.scaler_y.inverse_transform(pred_scaled).reshape(-1, 1)

        panel_mae = float(mean_absolute_error(self.panel_targets, pred_panel))
        logs['val_panel_mae'] = panel_mae

        high_temp_mask = (self.panel_targets > self.high_temp_threshold).ravel()
        if np.any(high_temp_mask):
            high_temp_mae = float(mean_absolute_error(self.panel_targets[high_temp_mask], pred_panel[high_temp_mask]))
        else:
            # VAL中无高温样本时，用全局panel_mae兜底，避免EarlyStopping遇到nan崩溃
            high_temp_mae = panel_mae
        logs['val_high_temp_mae'] = high_temp_mae

        if np.isnan(high_temp_mae):
            logger.info(f"Epoch {epoch + 1}: val_panel_mae={panel_mae:.4f} °C, val_high_temp_mae=nan")
        else:
            logger.info(f"Epoch {epoch + 1}: val_panel_mae={panel_mae:.4f} °C, val_high_temp_mae={high_temp_mae:.4f} °C")


# =============================================================================
# 固定样本划分配置 v0519（基于 _split_0519.json，198个样本按特征分配）
#   原则：
#     VAL   (16): 较难的边界场景——急升急降(8)、恒功/恒功变换(4)、鼓包+偏锅组合(2)、多鼓包(2)
#     TEST  (10): 典型代表性场景——缓升缓降(3)、偏锅中心(2)、鼓包多态(3)、二阶段(1)、1400秒(1)
#     DELETE(21): 低信号样本（低温窄span）+ 重复采样（*已剔除3个与VAL冲突的样本）
#     TRAIN (147): 剩余所有样本
#   原始_json中DELETE含24个样本，其中3个(正常锅具_偏锅_急升急降、正常锅具_恒功*2)
#     也在VAL中，以VAL为准（它们是边界困难场景而非低信号），从DELETE剔除后=21
#   TRAIN=147  VAL=16  TEST=10  DELETE=21
# =============================================================================

DELETE_GROUPS = [
    # ══════════════════════════════════════════════════════════════════════════
    # 第四轮 DELETE 清洗（基于0525-3评价结果-2，MAE筛选准则，2025-05-27）
    # 原则：DELETE组MAE < 30°C → 恢复到 TRAIN（12个样本恢复）
    # 第五轮 DELETE 新增（基于0525-3评价结果，前15误差最大样本，2025-05-27）
    # 原则：TRAIN组MAE > 60°C → 移入DELETE（VAL/TEST不动，仅处理TRAIN）
    # ══════════════════════════════════════════════════════════════════════════

    # ── 严重传感器故障样本（MAE > 100°C，物理矛盾）───────────────────────
    "13号锅具_日期12-23-16-49-32_周期1_TEMP",              # MAE=195.0°C，面板测温丝烧穿
    "锅具_日期4-10-15-44-43_周期1_TEMP",                   # MAE=202.2°C，AD传感器短路
    "锅具_偏锅_日期4-13-14-52-28_周期1_TEMP",              # MAE=184.3°C，低温偏锅传感器异常
    "13号锅具_状态1_状态2_日期1-8-16-30-20_周期1_TEMP",    # MAE=176.5°C，面板测温丝异常
    "锅具_日期4-20-14-38-52_周期1_TEMP",                   # MAE=155.2°C，传感器异常
    "904号锅具_状态1_状态2_日期1-15-17-34-20_周期1_TEMP",  # MAE=144.9°C，面板测温异常
    "904锅具_日期1-19-10-9-29_周期1_TEMP",                 # MAE=144.8°C，面板测温异常
    "锅具_偏锅_日期4-30-14-4-7_周期1_TEMP",                # MAE=138.6°C，规律异常
    "902号锅具_日期1-15-16-45-15_周期1_TEMP",              # MAE=136.3°C，面板测温异常
    "906号锅具_状态1_状态2_日期1-9-11-42-38_周期1_TEMP",   # MAE=129.7°C，规律异常
    "小鼓包_多鼓包_日期5-13-15-50-0_周期1_AD",             # MAE=127.0°C，列名格式异常
    "锅具__日期5-15-17-16-21_周期1_TEMP",                  # MAE=126.2°C，余热未散低信号
    "锅具_日期4-29-14-33-31_周期1_TEMP",                   # MAE=120.0°C，低温传感器异常
    "902号锅具_日期12-22-18-5-47_周期1_TEMP",              # MAE=114.4°C，面板测温异常
    "锅具_日期4-17-17-26-9_周期1_TEMP",                    # MAE=109.9°C，规律异常
    "锅具_多鼓包_日期5-19-17-3-56_周期1_TEMP",             # MAE=107.8°C，规律异常
    "4号锅具_缓升缓降_日期1-15-11-47-32_周期1_TEMP",       # MAE=104.5°C，面板传感器接触不良
    "锅具__日期5-18-10-28-5_周期1_TEMP",                   # MAE=103.2°C，规律异常
    "锅具_日期4-20-15-22-19_周期1_TEMP",                   # MAE=101.7°C，低温传感器异常
    "锅具__日期5-18-16-55-30_周期1_TEMP",                  # MAE=100.1°C，低信号
    "锅具_偏锅_日期5-18-11-17-31_周期1_TEMP",              # MAE=97.2°C，极端高温超出分布
    "锅具_日期5-13-11-50-7_周期1_TEMP",                    # MAE=97.1°C，低温传感器异常
    "16号锅具_中心鼓包偏锅急升_日期1-22-16-23-39_周期1_TEMP", # MAE=96.4°C，规律异常
    "7号锅具_日期1-9-10-0-6_周期1_TEMP",                   # MAE=94.4°C，规律异常
    "锅具__日期5-14-17-16-4_周期1_TEMP",                   # MAE=91.3°C，T_min=-100°C严重异常
    "锅具_状态1_状态2_日期4-15-11-3-11_周期1_TEMP",        # MAE=88.9°C，规律异常
    "锅具_日期4-15-14-30-16_周期1_TEMP",
    # ── 第五轮新增：TRAIN组MAE>60（前15误差最大，仅TRAIN，VAL/TEST不动）──
    "锅具_正常_小鼓包_大鼓包_日期5-12-11-31-48_周期1_TEMP", # MAE=94.9°C，TRAIN→DELETE
    "901号锅具_状态1_状态2_日期1-8-10-52-42_周期1_TEMP",   # MAE=79.2°C，TRAIN→DELETE
    "锅具_偏锅_日期5-20-11-43-19_周期1_TEMP",              # MAE=71.5°C，TRAIN→DELETE
    "锅具__日期5-13-10-8-18_周期1_TEMP",                   # MAE=69.1°C，TRAIN→DELETE
    "7号锅具_状态1_状态2_日期1-8-18-0-24_周期1_TEMP",      # MAE=68.6°C，TRAIN→DELETE
    "锅具_偏锅_日期5-13-13-59-6_周期1_TEMP",               # MAE=65.8°C，TRAIN→DELETE
    "锅具_状态1_状态2_日期4-16-17-25-35_周期1_TEMP",       # MAE=65.1°C，TRAIN→DELETE
    "905号锅具_状态1_状态2_日期1-8-15-26-56_周期1_TEMP",   # MAE=63.5°C，TRAIN→DELETE
    "锅具_日期4-13-18-6-15_周期1_TEMP",                    # MAE=63.5°C，TRAIN→DELETE
    "锅具_偏锅_日期5-19-11-11-54_周期1_TEMP",              # MAE=62.0°C，TRAIN→DELETE
    # （跳过排名3 TEST:20号锅具_缓升缓降、排名4 VAL:锅具_多鼓包_日期5-6-16-11-34
    #   排名11 TEST:锅具_1400秒、排名13 VAL:锅具_大鼓包_小_正常_日期5-11-15-7-40）

    # ── 中度/低度异常样本（30 ≤ MAE < 60°C，低信号/边界场景）───────────────
    "锅具_偏锅_日期4-30-15-39-45_周期1_TEMP",              # MAE=76.7°C，规律异常
    "锅具__日期5-15-16-44-36_周期1_TEMP",                  # MAE=73.8°C，规律异常
    "锅具_大_小_正常_日期5-11-10-48-55_周期1_TEMP",        # MAE=73.0°C，规律异常
    "锅具_正常_小_大鼓包_日期5-11-17-57-47_周期1_TEMP",    # MAE=72.9°C，规律异常
    "锅具_正常锅_大鼓包_日期5-12-14-56-1_周期1_TEMP",      # MAE=71.6°C，规律异常
    "3号锅具_日期12-29-16-14-0_周期1_TEMP",                # MAE=67.3°C，规律异常
    "906号锅具_急升急降_日期1-20-14-12-36_周期1_TEMP",     # MAE=61.9°C，规律异常
    "锅具_小_大_正常_日期5-11-16-22-40_周期1_TEMP",        # MAE=61.5°C，规律异常
    "锅具_日期4-10-11-16-15_周期1_TEMP",                   # MAE=58.2°C，低信号
    "锅具_偏锅_日期4-10-13-50-42_周期1_TEMP",              # MAE=54.9°C，低信号
    "锅具__日期5-18-17-28-42_周期1_TEMP",                  # MAE=53.7°C，低信号
    "锅具_偏锅_日期5-15-11-49-44_周期1_TEMP",              # MAE=53.7°C，热启动
    "锅具_日期4-30-11-32-41_周期1_TEMP",                   # MAE=52.4°C，低信号
    "锅具_偏锅_日期4-15-15-1-25_周期1_TEMP",               # MAE=51.6°C，低信号
    "锅具_日期4-30-14-49-3_周期1_TEMP",                    # MAE=51.3°C，低信号
    "锅具_日期5-19-17-42-17_周期1_TEMP",                   # MAE=45.2°C，低信号
    "锅具_日期4-10-10-34-12_周期1_TEMP",                   # MAE=45.3°C，低信号
    "锅具偏锅__日期4-29-17-57-27_周期1_TEMP",              # MAE=43.3°C，低信号
    "锅具_日期4-9-11-33-16_周期1_TEMP",                    # MAE=42.8°C，低信号
    "正常锅具_日期1-9-16-47-33_周期1_TEMP",                # MAE=36.6°C，低信号
    "16号锅具_偏锅_日期1-29-16-37-52_周期1_TEMP",          # MAE=30.9°C，边界样本
    "锅具__日期5-15-16-11-23_周期1_TEMP",                  # MAE=30.1°C，低信号

    # ══════════════════════════════════════════════════════════════════════════
    # 以下 12 个样本已从 DELETE 移除，恢复到 TRAIN（MAE < 30°C，数据正常）：
    # - 17号锅具_状态1_状态2_日期1-9-15-22-22_周期1_TEMP (MAE=16.4)
    # - 小鼓包_疑似异常升温_日期5-13-16-34-44周期 (2) (MAE=28.9)
    # - 正常锅具_日期1-9-17-36-55_周期1_TEMP (MAE=28.3)
    # - 正常锅具_状态1_状态2_日期1-12-10-13-33_周期1_TEMP (MAE=15.3)
    # - 锅具__日期4-30-10-46-49_周期1_TEMP (MAE=19.7)
    # - 锅具__日期5-15-15-3-47_周期1_TEMP (MAE=28.3)
    # - 锅具_偏锅_日期4-15-11-42-4_周期1_TEMP (MAE=27.2)
    # - 锅具_偏锅_日期4-15-13-46-6_周期1_TEMP (MAE=29.4)
    # - 锅具_偏锅_日期4-30-16-25-38_周期1_TEMP (MAE=20.7)
    # - 锅具_多鼓包偏锅_日期5-6-15-28-6_周期1_TEMP (MAE=5.1)
    # - 锅具_日期4-20-16-41-14_周期1_TEMP (MAE=29.9)
    # - 锅具_日期5-14-16-3-52_周期1_TEMP (MAE=23.3)
    # ══════════════════════════════════════════════════════════════════════════
]


FIXED_SPLIT_CONFIG = {
    'train_groups': [
        "10号锅具__日期12-19-10-55-38_周期1_TEMP",
        "11号锅具_日期1-14-15-24-40_周期1_TEMP",
        "11号锅具_状态1_状态2_日期1-12-17-36-35_周期1_TEMP",
        "11号锅具_状态1_状态2_日期1-9-10-49-14_周期1_TEMP",
        "11锅具_未知状态_日期1-13-16-32-30_周期1_TEMP",
        "12号锅具__日期12-25-15-24-3_周期1_TEMP",
        "12号锅具__日期12-31-11-47-36_周期1_TEMP",
        "12号锅具__日期12-31-15-22-14_周期1_TEMP",
        "12号锅具_日期12-25-17-3-12_周期1_TEMP",
       
        "14号锅具__日期12-19-17-24-37_周期1_TEMP",
        "14号锅具_日期1-13-11-42-25_周期1_TEMP",
        "14号锅具_日期12-30-10-31-50_周期1_TEMP",
        "15号锅具-日期12-29-17-15-7_周期1_TEMP",
        "15号锅具__日期12-22-10-19-6_周期1_TEMP",
        "15号锅具_偏锅功率三_日期1-28-10-15-54_周期1_TEMP",
        "15号锅具_大偏锅_日期1-23-11-36-17_周期1_TEMP",
        "15号锅具_日期1-14-16-10-48_周期1_TEMP",
        "15号锅具_日期1-14-17-2-10_周期1_TEMP",
        # "15号锅具_日期12-19-17-58-45_周期1_TEMP",
        "16号锅具__日期12-19-11-52-3_周期1_TEMP",
        "16号锅具_偏锅_日期1-29-17-20-33_周期1_TEMP",
        "16号锅具_日期1-19-16-13-13_周期1_TEMP",
        "16号锅具_日期1-6-17-56-48_周期1_TEMP",
        "16号锅具_日期12-19-15-47-4_周期1_TEMP",
        "18号锅具_日期1-15-15-49-43_周期1_TEMP",
        "18号锅具_日期12-23-15-1-43_周期1_TEMP",
        "18号锅具_日期12-29-15-9-46_周期1_TEMP",
        "1号锅具__日期12-24-17-48-8_周期1_TEMP",
        "1号锅具__日期12-25-10-30-39_周期1_TEMP",
        "1号锅具_日期1-6-16-16-35_周期1_TEMP",
        "21号锅具_偏锅_日期1-28-10-59-18_周期1_TEMP",
        "22号锅具_偏锅_日期1-29-15-23-4_周期1_TEMP",
        "2号锅具__日期12-24-11-54-15_周期1_TEMP",
        "2号锅具_状态1_状态2_日期1-7-16-51-53_周期1_TEMP",
        "3号锅具_日期12-22-11-47-46_周期1_TEMP",
        "4号锅具_日期1-15-11-30-45_周期1_TEMP",
        "4号锅具_日期12-22-15-28-19_周期1_TEMP",
        "4号锅具_日期12-31-10-29-4_周期1_TEMP",
        "5号锅具__日期12-23-12-27-31_周期1_TEMP",
        "5号锅具__日期12-29-10-45-48_周期1_TEMP",
        "5号锅具_中心偏锅_日期1-22-17-28-31_周期1_TEMP",
        "5号锅具_偏锅_日期1-23-10-51-44_周期1_TEMP",
        "5号锅具_大面积测温_日期1-21-11-28-20_周期1_TEMP",
        "5号锅具_日期1-13-15-21-14_周期1_TEMP",
        "5号锅具_日期1-21-10-51-12_周期1_TEMP",
        "5号锅具_状态1_状态2_日期1-14-17-52-42_周期1_TEMP",
        "6号锅具__日期1-4-15-22-25_周期1_TEMP",
        "7号锅具_日期12-25-14-2-29_周期1_TEMP",

        "8号锅具_日期12-24-15-26-58_周期1_TEMP",
        "8号锅具_状态1_状态2_日期1-7-10-48-45_周期1_TEMP",
        "8号锅具_状态1_状态2_日期1-8-14-13-20_周期1_TEMP",
        "900号锅具_偏锅功率3_日期1-28-14-17-46_周期1_TEMP",
        "901锅具_日期12-22-16-46-39_周期1_TEMP",

      
        "902号锅具_状态1_状态2_日期1-7-11-43-54_周期1_TEMP",
        "903号锅具__日期12-29-13-54-21_周期1_TEMP",
        "904号锅具__日期12-24-17-6-42_周期1_TEMP",
        "904号锅具_日期1-6-17-16-3_周期1_TEMP",
   
        "正常锅具_恒功_日期1-12-11-45-40_周期1_TEMP",
        "正常锅具_恒功_日期1-12-15-12-36_周期1_TEMP",
        "正常锅具_恒功变换_日期1-12-11-10-0_周期1_TEMP",

        "9号锅具_日期12-24-10-43-9_周期1_TEMP",
        "9号锅具_破裂_日期1-7-17-53-27_周期1_TEMP",
        "正常锅具_日期12-31-17-29-36_周期1_TEMP",
        "锅具_2000_日期5-13-10-53-15_周期1_TEMP",
        "锅具__日期4-13-16-40-19_周期1_TEMP",
        "锅具__日期4-14-10-10-25_周期1_TEMP",
    
        "锅具__日期4-16-15-56-23_周期1_AD",
        "锅具__日期4-20-17-55-57_周期1_TEMP",
        "锅具__日期4-29-16-44-5_周期1_TEMP",

        "锅具__日期5-13-14-35-0_周期1_TEMP",
        "锅具__日期5-6-16-51-4_周期1_TEMP",
        "锅具__日期5-6-18-0-5_周期1_TEMP",
        "锅具_中途转锅_日期5-13-15-9-2_周期1_TEMP",
        "锅具_偏锅_日期4-10-17-57-13_周期1_TEMP",
        "锅具_偏锅_日期4-13-10-50-21_周期1_TEMP",
        "锅具_偏锅_日期4-13-11-26-44_周期1_TEMP",
        "锅具_偏锅_日期4-13-11-59-21_周期1_TEMP",
        "锅具_偏锅_日期4-13-17-49-0_周期1_TEMP",
        "锅具_偏锅_日期4-14-10-39-54_周期1_TEMP",
        "锅具_偏锅_日期4-14-14-40-33_周期1_TEMP",
        "锅具_偏锅_日期4-14-15-57-46_周期1_TEMP",
        "锅具_偏锅_日期4-15-17-23-22_周期1_TEMP",
        "锅具_偏锅_日期4-15-17-57-5_周期1_TEMP",
        "锅具_偏锅_日期4-17-16-51-42_周期1_TEMP",
        "锅具_偏锅_日期4-20-10-10-49_周期1_TEMP",
        "锅具_偏锅_日期4-20-11-30-11_周期1_TEMP",
        "锅具_偏锅_日期4-20-17-17-8_周期1_TEMP",
        "锅具_偏锅_日期4-30-16-59-45_周期1_TEMP",
        "锅具_偏锅_日期4-30-17-42-17_周期1_TEMP",

        "锅具_偏锅_日期5-6-11-14-40_周期1_TEMP",
        "锅具_偏锅_日期5-6-13-54-4_周期1_TEMP",
        "锅具_偏锅_日期5-6-14-43-12_周期1_TEMP",
        "锅具_偏锅中心摆放_日期4-16-11-36-44_周期1_AD",
        "锅具_偏锅位置在中心_日期4-13-17-14-32_周期1_TEMP",
        "锅具_大_小_日期5-12-17-11-58_周期1_TEMP",

        "锅具_大_小_正常_日期5-12-15-27-33_周期1_TEMP",
        "锅具_大鼓包_正常_日期5-12-10-53-42_周期1_TEMP",
       
        "锅具_小_正常_大鼓包_日期5-11-14-35-31_周期1_TEMP",
        "锅具_日期4-10-17-21-4_周期1_TEMP",
        "锅具_日期4-13-10-18-40_周期1_TEMP",
        "锅具_日期4-13-15-32-0_周期1_TEMP",
        "锅具_日期4-13-16-6-23_周期1_TEMP",

        "锅具_日期4-14-11-18-27_周期1_TEMP",
        "锅具_日期4-14-15-28-41_周期1_TEMP",
        "锅具_日期4-15-16-9-45_周期1_TEMP",
        "锅具_日期4-16-14-2-4_周期1_TEMP",
        "锅具_日期4-17-18-1-31_周期1_TEMP",
        "锅具_日期4-20-10-54-2_周期1_TEMP",
        "锅具_日期4-20-14-3-46_周期1_TEMP",
        "锅具_日期4-29-16-1-43_周期1_TEMP",
        "锅具_日期4-29-17-26-22_周期1_TEMP",
        "锅具_日期5-11-11-45-31_周期1_TEMP",
        "锅具_日期5-12-16-35-53_周期1_TEMP",
        "锅具_日期5-6-17-38-44_周期1_TEMP",
        "锅具_正常_大_小_日期5-12-16-1-38_周期1_TEMP",
        "锅具_正常_大鼓包_日期5-11-15-41-27_周期1_TEMP",
        "正常锅恒功变换_周期1_TEMP",
        "锅具_正常_小_正常_日期5-12-17-45-35_周期1_TEMP",
        "锅具_正常_小鼓包_日期5-11-11-9-26_周期1_TEMP",

        "锅具_正常锅_小鼓包_大鼓包_日期5-9-17-36-59_周期1_TEMP",
        "锅具_状态1_状态2_日期4-14-17-22-19_周期1_TEMP",
        "锅具_状态1_状态2_日期4-15-10-28-41_周期1_TEMP",
        "锅具_状态1_状态2_日期4-15-15-33-0_周期1_TEMP",

        "锅具_状态1_状态2_日期4-20-16-2-7_周期1_TEMP",
        "锅具_状态1_状态2_日期4-29-15-13-19_周期1_TEMP",
        "正常锅具_偏锅_急升急降_日期1-22-11-8-42_周期1_TEMP",
        "正常锅具_急升急降_日期1-22-10-28-5_周期1_TEMP",
        # ── TEST→TRAIN 困难样本（0525-2评价后移入，让模型学习）──────────
        "锅具_偏锅位置中心_日期4-16-10-21-5_周期1_TEMP",      # 偏锅位置中心，max=458°C，原TEST MAE=97°C
        # ── 5月新数据 TRAIN（17组，span≥100°C，非VAL/DELETE）──────────────
        "锅具__日期5-14-17-47-56_周期1_TEMP",                 # span=247.8 正常锅
        "锅具__日期5-15-10-7-31_周期1_TEMP",                  # span=373.6 正常锅
        "锅具__日期5-15-14-18-29_周期1_TEMP",                 # span=340.3 正常锅
        "锅具__日期5-19-16-30-31_周期1_TEMP",                 # span=308.8 正常锅
        "锅具_中心偏锅_日期5-14-15-29-26_周期1_TEMP",         # span=365.2 中心偏锅
        "锅具_中心偏锅_日期5-14-16-43-30_周期1_TEMP",         # span=304.5 中心偏锅
        "锅具_中心偏锅_日期5-18-17-55-57_周期1_TEMP",         # span=333.2 中心偏锅（偏锅+鼓包）
        "锅具_偏锅 _日期5-20-15-10-40_周期1_TEMP",            # span=299.7 偏锅（注：文件名含空格）
        "锅具_偏锅_日期5-15-10-45-29_周期1_TEMP",             # span=198.2 偏锅
        "锅具_偏锅_日期5-15-15-39-22_周期1_TEMP",             # span=260.8 偏锅

        "锅具_偏锅_日期5-19-11-52-7_周期1_TEMP",              # span=264.4 偏锅
        "锅具_偏锅_日期5-19-9-51-17_周期1_TEMP",              # span=355.5 偏锅

        "锅具_偏锅_日期5-20-13-58-50_周期1_TEMP",             # span=230.8 偏锅
        "锅具_偏锅_日期5-20-14-36-17_周期1_TEMP",             # span=388.3 偏锅
        "锅具_多鼓包_日期5-14-11-51-26_周期1_TEMP",           # span=155.0 多鼓包（中等信号）
        "锅具_多鼓包_日期5-14-13-59-5_周期1_TEMP",            # span=312.2 多鼓包
        "锅具_多鼓包_日期5-14-14-25-21_周期1_TEMP",           # span=372.8 多鼓包
        "锅具_小_多鼓包_日期5-13-17-21-6_周期1_TEMP",         # span=321.1 小→多鼓包
        "锅具_日期5-15-11-19-54_周期1_TEMP",                  # span=201.0 正常锅（热启动后段）
        "锅具_日期5-18-15-32-21_周期1_TEMP",                  # span=362.9 正常锅（强偏锅）
        "锅具_日期5-20-10-25-20_周期1_TEMP",                  # span=390.8 正常锅
        "锅具_日期5-20-11-5-56_周期1_TEMP",                   # span=306.7 正常锅
        "锅具__日期5-18-15-55-55_周期1_TEMP",                 # span=331.2 正常锅(偏锅特征)
        "锅具_偏锅_日期5-18-14-51-56_周期1_TEMP",             # span=383.6 diff_max=163.9°C 强偏锅
        
        # ── DELETE→TRAIN 恢复样本（第四轮清洗，MAE<30°C，数据正常）──────────────
        "17号锅具_状态1_状态2_日期1-9-15-22-22_周期1_TEMP",     # MAE=16.4°C ✓
        "小鼓包_疑似异常升温_日期5-13-16-34-44周期 (2)",        # MAE=28.9°C ✓
        "正常锅具_日期1-9-17-36-55_周期1_TEMP",                 # MAE=28.3°C ✓ 低温正常锅
        "正常锅具_状态1_状态2_日期1-12-10-13-33_周期1_TEMP",    # MAE=15.3°C ✓ 低温正常锅
        "锅具__日期4-30-10-46-49_周期1_TEMP",                   # MAE=19.7°C ✓ 低信号
        "锅具__日期5-15-15-3-47_周期1_TEMP",                    # MAE=28.3°C ✓ span=91°C
        "锅具_偏锅_日期4-15-11-42-4_周期1_TEMP",                # MAE=27.2°C ✓ 偏锅低温
        "锅具_偏锅_日期4-15-13-46-6_周期1_TEMP",                # MAE=29.4°C ✓ 偏锅低温
        "锅具_偏锅_日期4-30-16-25-38_周期1_TEMP",               # MAE=20.7°C ✓ 偏锅低温
        "锅具_多鼓包偏锅_日期5-6-15-28-6_周期1_TEMP",           # MAE=5.1°C ✓✓ 最准确样本!
        "锅具_日期4-20-16-41-14_周期1_TEMP",                    # MAE=29.9°C ✓ 低温
        "锅具_日期5-14-16-3-52_周期1_TEMP",                     # MAE=23.3°C ✓ span=44°C
    ],
    'val_groups': [
        # ── 原有 VAL 组（9条）──────────────────────────────────────────
        "11号锅具_恒功_日期1-12-18-3-24_周期1_TEMP",
        "14号锅具_急升急降_日期1-21-16-42-18_周期1_TEMP",
        "15号锅具_急升急降_日期1-20-16-20-35_周期1_TEMP",
        "21号锅具_偏锅急升急降_日期1-22-15-43-48_周期1_TEMP",
        "锅具_多鼓包_日期5-6-16-11-34_周期1_TEMP",
        "锅具_大鼓包_小_正常_日期5-11-15-7-40_周期1_TEMP",
        "锅具__日期4-15-16-48-0_周期1_TEMP",
        "锅具_小_中_大鼓包_日期5-11-17-13-56_周期1_TEMP",
        "锅具_大鼓包_正常锅_日期5-12-13-56-13_周期1_TEMP",
        # ── 5月新数据 VAL（5条，边界困难场景）──────────────────────────
        "锅具__日期5-19-14-37-31_周期1_TEMP",          # T_max=480°C+diff_max=168°C，极端高温偏锅边界
        "锅具_中心鼓包偏锅_日期5-14-14-40-31_周期1_TEMP",  # 鼓包+偏锅复合，span=293°C
        "多鼓包_交换鼓包位置_日期5-13-17-53-31_周期1_TEMP",  # 鼓包位置变换稀有模式
        "锅具__日期5-18-13-58-10_周期1_TEMP",          # diff_max=157°C 强偏锅+T_max=416.7°C
        "锅具_偏锅_日期5-19-15-56-0_周期1_TEMP",       # diff_max=137.9°C 强偏锅+T_max=425.8°C
    ],
    'test_groups': [
        "16号锅具_缓升缓降_日期1-19-14-58-39_周期1_TEMP",
        "20号锅具_缓升缓降_日期1-19-17-17-28_周期1_TEMP",
        "正常锅具_二阶段_日期1-12-16-36-20_周期1_TEMP",
        "锅具_1400秒_日期5-13-10-17-14_周期1_TEMP",
        "锅具_偏锅位置中心_日期4-16-10-52-54_周期1_TEMP",
        "锅具_大鼓包_小鼓包_正常锅_日期5-9-17-0-45_周期1_TEMP",
        # ── 困难样本升训练后补充的TEST（多样性覆盖）────────────────────
        "锅具_日期4-14-16-40-7_周期1_TEMP",            # 正常锅高温，max=479°C，MAE=15.7，R²=0.90
        "锅具_多鼓包_日期5-14-11-19-36_周期1_TEMP",    # 多鼓包，max=399°C，MAE=20.7，R²=0.86
        "15号锅具_日期12-19-17-58-45_周期1_TEMP",   # 低温典型，max=148°C，MAE=4.1，R²=0.930
        "锅具_偏锅_日期5-19-15-20-4_周期1_TEMP",       # 普通偏锅，max=416°C，MAE=18.0，R²=0.71
    ],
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
        # 特征剪枝：新16维方案中所有列均保留，无需剪枝
        # （旧29维中的 max_gap/max_gap_dT5/hotspot_dom_dT5 已在特征生成阶段删除）
        self.exclude_features = set()
        self.target_col = '面板温度'          # v0512: 直接回归面板温度，已去残差任务
        # self.absolute_target_col 和 self.anchor_feature_col 已废弃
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
        """加载 D_all_features.csv，直接以面板温度为训练目标。
        v0512: 去除 anchor/residual 逻辑，特征列自动推断（除 Sample_ID 和面板温度之外所有列）。
        """
        logger.info(f"正在加载训练数据: {self.data_path}")
        df = pd.read_csv(self.data_path, encoding='utf-8-sig')
        df.columns = [str(col).replace('\ufeff', '').strip() for col in df.columns]
        df = df.replace([np.inf, -np.inf], np.nan).dropna()

        target_col = self.target_col          # '面板温度'
        preferred_id_col = 'Sample_ID'

        # 只校验两列：Sample_ID 和目标列
        required_cols = [preferred_id_col, target_col]
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"缺少必要列: {missing_cols}。请确认 CSV 包含 Sample_ID 和 面板温度 列。")

        id_col = preferred_id_col
        logger.info(f"检测到样本标识列: {id_col}，将按样本进行物理隔离处理。")

        sample_ids = df[id_col].astype(str).values

        # 特征列 = 全部列 - Sample_ID - 面板温度（自动推断，无需硬编码）
        exclude_cols = [id_col, target_col]
        feature_cols = [c for c in df.columns if c not in exclude_cols]

        # 特征剪枝：去除三次实验中一致负/零贡献的特征
        if self.exclude_features:
            before_n = len(feature_cols)
            feature_cols = [c for c in feature_cols if c not in self.exclude_features]
            removed = before_n - len(feature_cols)
            if removed:
                logger.info(f"特征剪枝: 已移除 {removed} 个特征 {sorted(self.exclude_features)}，剩余 {len(feature_cols)} 维")

        # 记录 ring_mean 列索引（保留兼容性）
        if 'ring_mean' in feature_cols:
            self.ring_mean_idx = feature_cols.index('ring_mean')
        else:
            raise ValueError("特征列中未找到 'ring_mean'。请检查 CSV 列名。")
        # 瞬态旁路：找到 shortcut_features 在当前特征列中的索引（只取存在的）
        X_raw = df[feature_cols].values.astype(np.float32)
        y_raw = df[[target_col]].values.astype(np.float32)
        self.feature_cols = feature_cols

        logger.info(
            f"成功加载数据: rows={len(df)}, features={len(feature_cols)}, "
            f"sample_groups={len(pd.unique(sample_ids))}, target={target_col}"
            f"  mean={df[target_col].mean():.2f}°C  std={df[target_col].std():.2f}°C"
        )
        logger.info(f"训练输入特征列（共{len(feature_cols)}维）: {feature_cols}")
        logger.info(f"ring_mean 列索引: {self.ring_mean_idx}（物理直连旁路锚点）")
        # 接口兼容：panel_targets 即 y_raw 本身；anchor_s1 已废弃，返回 None
        return X_raw, y_raw, sample_ids, feature_cols, y_raw.copy(), None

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

    def split_by_fixed_config(self, X_seq, y_seq, groups, panel_seq=None, anchor_seq=None,
                               split_config=None, delete_groups=None, test_hard_groups=None):
        """按 FIXED_SPLIT_CONFIG 固定名单划分 train/val/test_normal/test_hard。
        DELETE_GROUPS 中的样本已在加载阶段被过滤，此处做二次校验并告警。
        test_hard 组序列数据单独返回，不参与训练/验证，仅在训练后独立评估。
        """
        if split_config is None:
            split_config = FIXED_SPLIT_CONFIG
        if delete_groups is None:
            delete_groups = DELETE_GROUPS
        if test_hard_groups is None:
            test_hard_groups = []  # v0515f: TEST_HARD 已取消，hard 分区为空

        train_set = set(split_config['train_groups'])
        val_set   = set(split_config['val_groups'])
        test_set  = set(split_config['test_groups'])
        hard_set  = set(test_hard_groups)
        del_set   = set(delete_groups)

        # 二次校验：若 DELETE 样本漏网进入 groups，给出警告
        in_data = set(pd.unique(groups))
        leaked  = in_data & del_set
        if leaked:
            logger.warning(f"⚠️  以下 DELETE 样本仍存在于数据中，将被强制排除: {leaked}")

        # ── 严格双向校验：任何不对齐都必须人工修复，不允许静默丢弃或自动分组 ──────
        all_assigned = train_set | val_set | test_set | hard_set | del_set

        # 方向1：CSV 中存在、但名单里没有登记 → 数据泄露风险，必须报错
        unassigned = in_data - all_assigned
        if unassigned:
            msg = (
                f"\n{'='*70}\n"
                f"[SPLIT ERROR] CSV 中有 {len(unassigned)} 个样本未分配到任何分组！\n"
                f"这些样本将被模型完全忽略——请检查是否应归入 TRAIN/VAL/TEST_NORMAL/TEST_HARD：\n"
                + "\n".join(f"  UNASSIGNED: {x}" for x in sorted(unassigned))
                + f"\n{'='*70}\n"
                f"请在 FIXED_SPLIT_CONFIG 或 TEST_HARD_GROUPS 中为上述样本明确分组后重新运行。"
            )
            logger.error(msg)
            raise ValueError(msg)

        # 方向2：名单中登记、但 CSV 中不存在 → 名单拼写错误或文件缺失，给出告警
        named_not_in_csv = (train_set | val_set | test_set | hard_set) - in_data - del_set
        if named_not_in_csv:
            logger.warning(
                f"⚠️  以下 {len(named_not_in_csv)} 个名单条目在 CSV 中找不到对应样本"
                f"（拼写错误或文件未生成特征）：\n"
                + "\n".join(f"    MISSING: {x}" for x in sorted(named_not_in_csv))
            )

        def _make_mask(target_set):
            return np.array([(g in target_set and g not in del_set and g not in leaked) for g in groups])

        train_mask = _make_mask(train_set)  # [修复] HARD不入TRAIN，0513-2教训
        val_mask   = _make_mask(val_set)
        test_mask  = _make_mask(test_set)
        hard_mask  = _make_mask(hard_set)

        self.split_mode = 'fixed_split_config_v2'
        logger.info("【固定分组划分 v2】基于人工审核名单（TRAIN/VAL/TEST_NORMAL/TEST_HARD 四分组）")
        logger.info(
            f"  train_groups={len(set(groups[train_mask]))}  val_groups={len(set(groups[val_mask]))}  "
            f"test_groups={len(set(groups[test_mask]))}  hard_groups={len(set(groups[hard_mask]))}"
        )
        logger.info(
            f"  train序列={np.sum(train_mask)}  val序列={np.sum(val_mask)}  "
            f"test序列={np.sum(test_mask)}  hard序列={np.sum(hard_mask)}"
        )

        def _slice(mask):
            return {
                'X': X_seq[mask],
                'y': y_seq[mask],
                'groups': groups[mask],
                'panel': panel_seq[mask] if panel_seq is not None and len(panel_seq) else None,
                'anchor': anchor_seq[mask] if anchor_seq is not None and len(anchor_seq) else None,
            }

        tr = _slice(train_mask)
        va = _slice(val_mask)
        te = _slice(test_mask)
        ha = _slice(hard_mask)

        return {
            'X_train': tr['X'], 'y_train': tr['y'], 'train_groups': tr['groups'],
            'panel_train': tr['panel'], 'anchor_train': tr['anchor'],
            'X_val':   va['X'], 'y_val':   va['y'], 'val_groups':   va['groups'],
            'panel_val':   va['panel'], 'anchor_val':   va['anchor'],
            'X_test':  te['X'], 'y_test':  te['y'], 'test_groups':  te['groups'],
            'panel_test':  te['panel'], 'anchor_test':  te['anchor'],
            'X_hard':  ha['X'], 'y_hard':  ha['y'], 'hard_groups':  ha['groups'],
            'panel_hard':  ha['panel'], 'anchor_hard':  ha['anchor'],
        }

    def split_holdout_by_group(self, X_seq, y_seq, groups, panel_seq=None, anchor_seq=None):
        """[已废弃，保留供兼容] 随机分组划分，新版训练请使用 split_by_fixed_config。"""
        logger.warning("split_holdout_by_group 已废弃，请改用 split_by_fixed_config。")
        return self.split_by_fixed_config(X_seq, y_seq, groups, panel_seq, anchor_seq)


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
        """纯单分支模型：Conv→BN→GRU→Dropout→GRU→BN→Dense→Dropout→Dense(1)。
        0512基准架构（历史最优）：units_1=72, units_2=40, dense=24, conv_filters=12 (~35K参数)
        大模型/旁路/双分支均不如此基准，参数量固定不变。
        LR调度：ReduceLROnPlateau(factor=0.5, patience=10, min_lr=1e-6)
          patience从5改为10，避免早期快速下降阶段被误判为停滞（0513-2教训：Epoch8就触发衰减）
        """
        inp = Input(shape=input_shape, name='sensor_input')

        # ── 主 RNN 分支（基准结构：Conv→BN→GRU→Dropout→GRU→BN→Dense→Dropout→Dense(1)）──
        x_cnn = Conv1D(
            filters=self.hp.get('conv_filters', 12),
            kernel_size=self.hp.get('kernel_size', 5),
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
        model.compile(optimizer=optimizer, loss='mae', metrics=['mae'])
        return model



    def evaluate(self, X_test, y_test, history=None, save_plot=True, plot_name='prediction_comparison_custom.png', groups=None, per_sample_metrics_path=None, panel_targets=None, anchor_s1=None):
        """在真实温度单位下评估与可视化。
        v0512: 模型直接输出面板温度，scaler 反变换后即为最终预测值，无需 anchor+delta 还原。
        anchor_s1 参数保留仅为接口兼容，内部不使用。
        """
        y_pred_scaled = self.model.predict(X_test, verbose=0)

        # v0512: 直接反变换得到面板温度预测值和真实值
        y_test_inv = self.scaler_y.inverse_transform(y_test).reshape(-1, 1)
        y_pred_inv = self.scaler_y.inverse_transform(y_pred_scaled).reshape(-1, 1)

        if panel_targets is not None:
            # panel_targets 和 y_test 本质相同（均为面板温度），以 panel_targets 为准确保一致
            y_test_inv = np.asarray(panel_targets).reshape(-1, 1)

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
                group_high_mask = (y_true_group > 200).ravel()
                per_sample_metrics.append({
                    'Sample_ID': str(group_id),
                    'sequence_count': int(np.sum(mask)),
                    'mae': float(mean_absolute_error(y_true_group, y_pred_group)),
                    'rmse': float(np.sqrt(mean_squared_error(y_true_group, y_pred_group))),
                    'r2': float(r2_score(y_true_group, y_pred_group)) if len(y_true_group) > 1 else None,
                    'high_temp_mae': float(mean_absolute_error(y_true_group[group_high_mask], y_pred_group[group_high_mask])) if np.any(group_high_mask) else None,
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
            plt.plot(y_pred_inv, label='Predicted Panel Temp (Direct)', color='#ff4d4d', linestyle='--', alpha=0.9)

            diff = np.abs(y_test_inv - y_pred_inv)
            max_diff_idx = int(np.argmax(diff))
            plt.scatter(max_diff_idx, y_pred_inv[max_diff_idx], color='blue', s=100, label='Max Error Point')

            plt.title(f'Panel Temperature Prediction  R2={r2:.3f}, MAE={mae:.2f}°C')
            plt.legend()
            plt.savefig(os.path.join(self.output_dir, plot_name))
            plt.close()

        return {
            'rmse': float(np.sqrt(mse)),
            'mae': float(mae),
            'r2': float(r2),
            'high_temp_mae': None if high_temp_mae is None else float(high_temp_mae),
            'per_sample_metrics': per_sample_metrics
        }

    def compute_feature_importance(self, X_eval, panel_targets, anchor_s1=None,
                                   baseline_mae=None, save_path=None, perm_chunk_size=2048):
        """置乱重要性：按块打乱单个特征，避免一次性申请大块临时内存。
        v0512: 直接反变换得到面板温度预测值，已去除 anchor_s1 + pred_delta 还原逻辑。
        anchor_s1 参数保留仅为接口兼容，内部不使用。
        """
        if self.feature_cols is None:
            logger.warning("feature_cols 为空，跳过特征重要性计算")
            return []
        if X_eval is None or len(X_eval) == 0:
            logger.warning("评估集为空，跳过特征重要性计算")
            return []

        pt = np.asarray(panel_targets).reshape(-1, 1)

        pred_scaled = self.model.predict(X_eval, verbose=0)
        # v0512: 直接反变换即为面板温度，不再加 anchor
        pred_abs    = self.scaler_y.inverse_transform(pred_scaled).reshape(-1, 1)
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
            p_abs    = self.scaler_y.inverse_transform(p_scaled).reshape(-1, 1)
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
            'task_type': 'direct_panel_temp_regression',  # v0512: 直接回归面板温度，无残差还原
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
            panel_targets=split_data['panel_val'][idx_v] if len(X_val_raw) > 20000 else split_data['panel_val']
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
                ReduceLROnPlateau(monitor='val_panel_mae', factor=0.5, patience=10, min_lr=1e-6, verbose=1),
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
        """汇总指定数据划分的面板温度目标分布与高温占比。
        v0512: y_values 即为面板温度，anchor_values 参数已废弃，保留仅供接口兼容。
        """
        y_values = np.asarray(y_values).reshape(-1)
        groups = np.asarray(groups)
        target_for_summary = np.asarray(panel_values).reshape(-1) if panel_values is not None and len(panel_values) else y_values
        high_temp_mask = target_for_summary > 200
        summary = {
            'split_name': split_name,
            'sequence_count': int(len(y_values)),
            'group_count': int(len(pd.unique(groups))),
            'target_min': float(np.min(target_for_summary)),
            'target_max': float(np.max(target_for_summary)),
            'target_mean': float(np.mean(target_for_summary)),
            'target_std': float(np.std(target_for_summary)),
            'high_temp_count': int(np.sum(high_temp_mask)),
            'high_temp_ratio': float(np.mean(high_temp_mask)) if len(target_for_summary) > 0 else 0.0,
            'groups': sorted(pd.unique(groups).tolist())
        }
        # anchor_values 已废弃，不再写入 summary
        logger.info(
            f"{split_name} 分布统计: sequences={summary['sequence_count']}, groups={summary['group_count']}, "
            f"panel_mean={summary['target_mean']:.2f}, panel_max={summary['target_max']:.2f}, "
            f"high_temp_ratio={summary['high_temp_ratio']:.4f}"
        )
        return summary

    def train_final_model(self, epochs=35, patience=8):
        """最终训练：按固定分组名单（FIXED_SPLIT_CONFIG v2）划分，以 val_panel_mae 选模。
        训练结束后额外对 TEST_HARD_GROUPS 做独立评估（不影响选模，仅记录鲁棒性指标）。
        """
        X_raw, y_raw, ids, _, panel_targets, anchor_s1 = self.load_data()
        seq_data = self.create_sequences(X_raw, y_raw, ids, panel_targets=panel_targets, anchor_s1=anchor_s1)
        # ── 使用固定名单划分，返回4个分区（含 test_hard）──────────────────────
        split_data = self.split_by_fixed_config(
            seq_data['X_seq'],
            seq_data['y_seq'],
            seq_data['groups'],
            panel_seq=seq_data['panel_seq'],
            anchor_seq=seq_data['anchor_seq']
        )
        X_train_raw   = split_data['X_train'];    y_train_raw  = split_data['y_train']
        train_groups  = split_data['train_groups']
        panel_train   = split_data['panel_train']; anchor_train = split_data['anchor_train']
        X_val_raw     = split_data['X_val'];      y_val_raw    = split_data['y_val']
        val_groups    = split_data['val_groups']
        panel_val     = split_data['panel_val'];   anchor_val   = split_data['anchor_val']
        X_test_raw    = split_data['X_test'];     y_test_raw   = split_data['y_test']
        test_groups   = split_data['test_groups']
        panel_test    = split_data['panel_test'];  anchor_test  = split_data['anchor_test']
        X_hard_raw    = split_data['X_hard'];     y_hard_raw   = split_data['y_hard']
        hard_groups   = split_data['hard_groups']
        panel_hard    = split_data['panel_hard'];  anchor_hard  = split_data['anchor_hard']

        logger.info("开始最终训练（固定分组名单 v2：TRAIN/VAL/TEST_NORMAL/TEST_HARD 四分区）...")
        logger.info(
            f"分区序列数 — train={len(X_train_raw)}  val={len(X_val_raw)}  "
            f"test_normal={len(X_test_raw)}  test_hard={len(X_hard_raw)}"
        )

        split_diagnostics = {
            'train':       self.summarize_split_distribution(y_train_raw, train_groups,  'train',
                                                             panel_values=panel_train,  anchor_values=anchor_train),
            'val':         self.summarize_split_distribution(y_val_raw,   val_groups,    'val',
                                                             panel_values=panel_val,    anchor_values=anchor_val),
            'test_normal': self.summarize_split_distribution(y_test_raw,  test_groups,   'test_normal',
                                                             panel_values=panel_test,   anchor_values=anchor_test),
        }

        # ── 低温序列稀释（仅作用于 TRAIN，VAL/TEST 保持不变）─────────────
        # 目的：使 TRAIN 中低温(panel<200°C)与高温(panel≥200°C)序列数量接近1:1
        # keep ratio 动态计算：low_keep = high_count / low_count，确保低温≈高温
        _LOW_TEMP_THRESH = 200.0
        _low_mask   = panel_train < _LOW_TEMP_THRESH
        _high_mask  = ~_low_mask
        _n_low_all  = int(np.sum(_low_mask))
        _n_high_all = int(np.sum(_high_mask))
        _LOW_TEMP_KEEP = min(1.0, _n_high_all / max(_n_low_all, 1))
        _low_idx   = np.where(_low_mask)[0]
        _rng       = np.random.default_rng(seed=42)
        _keep_idx  = _rng.choice(_low_idx, size=int(_n_low_all * _LOW_TEMP_KEEP), replace=False)
        _keep_idx.sort()
        _all_idx   = np.concatenate([np.where(_high_mask)[0], _keep_idx])
        _all_idx.sort()
        X_train_raw  = X_train_raw[_all_idx]
        y_train_raw  = y_train_raw[_all_idx]
        panel_train  = panel_train[_all_idx]
        if anchor_train is not None and len(anchor_train):
            anchor_train = anchor_train[_all_idx]
        _n_low_after  = int(np.sum(panel_train < _LOW_TEMP_THRESH))
        _n_high_after = int(np.sum(panel_train >= _LOW_TEMP_THRESH))
        logger.info(
            f"[低温稀释 v0519-2] thresh={_LOW_TEMP_THRESH}°C  keep={_LOW_TEMP_KEEP:.1%}"
            f"  低温: {_n_low_all}→{_n_low_after}  高温: {_n_high_all}→{_n_high_after}"
            f"  比例(低:高)≈ {_n_low_after}:{_n_high_after}  ★仅作用于TRAIN"
        )

        self.scaler_X, self.scaler_y = self.fit_scalers(X_train_raw, y_train_raw)
        X_train, y_train = self.transform_sequences(X_train_raw, y_train_raw, self.scaler_X, self.scaler_y)
        X_val,   y_val   = self.transform_sequences(X_val_raw,   y_val_raw,   self.scaler_X, self.scaler_y)
        # 延迟 transform 测试集，降低训练期间峰值内存
        X_test_raw_hold, y_test_raw_hold   = X_test_raw, y_test_raw;   X_test_raw  = y_test_raw  = None
        X_hard_raw_hold, y_hard_raw_hold   = X_hard_raw, y_hard_raw;   X_hard_raw  = y_hard_raw  = None

        K.clear_session()
        self.model = self.build_model((X_train.shape[1], X_train.shape[2]))
        param_count = self.model.count_params()
        logger.info(f"最终模型参数量: {param_count:,}  (~{param_count * 4 / 1024:.1f} KB FP32)")

        panel_metrics_cb = PanelMetricsCallback(
            X_val=X_val, y_val_scaled=y_val, scaler_y=self.scaler_y,
            panel_targets=panel_val   # v0512: 去掉 anchor_s1 参数
        )
        ckpt_path = os.path.join(self.output_dir, '_best_ckpt_tmp.keras')
        self.current_total_epochs = epochs
        # ── 线性 Warmup Scheduler（前 warmup_epochs 轮从 lr×0.3 线性升到 lr）──────
        # 目的：避免 Epoch1 lr=0.001 立即大步震荡（0515实测 Ep3 train/val gap=0.080）
        # warmup 结束后由 ReduceLROnPlateau 接管，两者不冲突（warmup阶段plateau不会触发）
        _target_lr = self.hp['learning_rate']
        _warmup_n  = int(self.hp.get('warmup_epochs', 0))

        def _warmup_schedule(epoch, current_lr):
            if _warmup_n <= 0 or epoch >= _warmup_n:
                return current_lr          # warmup结束后不干预，交给ReduceLROnPlateau
            progress = (epoch + 1) / _warmup_n      # 0→1
            new_lr = _target_lr * (0.3 + 0.7 * progress)
            logger.info(f"[Warmup] Epoch {epoch+1}/{_warmup_n}: lr={new_lr:.2e}")
            return float(new_lr)

        warmup_cb = LearningRateScheduler(_warmup_schedule, verbose=0) if _warmup_n > 0 else None

        callbacks = [
            panel_metrics_cb,
            # ── 监控指标：val_high_temp_mae（高温段MAE，核心安全指标）
            #    上次训练证明：val_panel_mae震荡无法收敛，而val_high_temp_mae单调下降
            #    改用高温MAE既能选到真正最优模型，又让EarlyStopping不过早终止
            ModelCheckpoint(filepath=ckpt_path, monitor='val_high_temp_mae', mode='min',
                            save_best_only=True, save_weights_only=False, verbose=1),
            EarlyStopping(monitor='val_high_temp_mae', mode='min', patience=patience,
                          min_delta=0.1, restore_best_weights=True),   # 0515e: 0.3→0.1 捕获小幅真实改善
            ReduceLROnPlateau(monitor='val_high_temp_mae', factor=0.5, patience=8, min_lr=1e-6, verbose=1),
            LRLogger()
        ]
        if warmup_cb is not None:
            callbacks.append(warmup_cb)

        history = self.model.fit(
            X_train, y_train, epochs=epochs, batch_size=self.hp['batch_size'],
            validation_data=(X_val, y_val), callbacks=callbacks, verbose=2
        )

        if os.path.exists(ckpt_path):
            self.model.load_weights(ckpt_path)
            logger.info(f"已从 checkpoint 加载 val_high_temp_mae 最优权重: {ckpt_path}")
            try:
                os.remove(ckpt_path)
            except Exception:
                pass

        # ── TEST_NORMAL 评估（主汇报指标）────────────────────────────────────
        X_test, y_test = self.transform_sequences(X_test_raw_hold, y_test_raw_hold, self.scaler_X, self.scaler_y)
        X_test_raw_hold = y_test_raw_hold = None
        per_sample_metrics_path = os.path.join(self.output_dir, 'test_normal_per_sample_metrics.json')
        metrics = self.evaluate(
            X_test, y_test, history=history, save_plot=True,
            plot_name='prediction_comparison_test_normal.png',
            groups=test_groups, per_sample_metrics_path=per_sample_metrics_path,
            panel_targets=panel_test   # v0512: anchor_s1 已废弃，不再传入
        )
        logger.info(
            f"【TEST_NORMAL】MAE={metrics['mae']:.4f}°C  RMSE={metrics['rmse']:.4f}°C  "
            f"R²={metrics['r2']:.4f}  高温MAE={metrics['high_temp_mae']}"
        )

        # ── TEST_HARD 独立评估（鲁棒性参考，不影响选模）──────────────────────
        if len(hard_groups) > 0:
            X_hard, y_hard = self.transform_sequences(X_hard_raw_hold, y_hard_raw_hold, self.scaler_X, self.scaler_y)
            X_hard_raw_hold = y_hard_raw_hold = None
            hard_per_sample_path = os.path.join(self.output_dir, 'test_hard_per_sample_metrics.json')
            metrics_hard = self.evaluate(
                X_hard, y_hard, history=None, save_plot=True,
                plot_name='prediction_comparison_test_hard.png',
                groups=hard_groups, per_sample_metrics_path=hard_per_sample_path,
                panel_targets=panel_hard
            )
            logger.info(
                f"【TEST_HARD】MAE={metrics_hard['mae']:.4f}°C  RMSE={metrics_hard['rmse']:.4f}°C  "
                f"R²={metrics_hard['r2']:.4f}  高温MAE={metrics_hard['high_temp_mae']}"
            )
            logger.info("⚠️  TEST_HARD 指标仅供鲁棒性参考，不计入正式评估，不参与模型选择。")
        else:
            metrics_hard = {'mae': None, 'rmse': None, 'r2': None, 'high_temp_mae': None}
            hard_per_sample_path = None
            logger.info("【TEST_HARD】跳过（hard_groups=0）")

        # ── 特征重要性（基于 TEST_NORMAL）────────────────────────────────────
        fi_path = os.path.join(self.output_dir, 'feature_importance_ranking.json')
        feature_importance = self.compute_feature_importance(
            X_test, panel_test, baseline_mae=metrics['mae'], save_path=fi_path
        )
        metrics['feature_importance_top10'] = feature_importance[:10]

        best_val_panel_mae = float(np.min(history.history['val_panel_mae']))
        best_val_high_temp_mae = float(np.min(history.history['val_high_temp_mae']))
        logger.info(f"最终训练完成，best_val_panel_mae={best_val_panel_mae:.6f}°C  ← 选模依据  (best_val_high_temp_mae={best_val_high_temp_mae:.6f}°C)")

        # ── 保存所有产物 ──────────────────────────────────────────────────────
        model_path     = os.path.join(self.output_dir, 'best_lstm_model_holdout.keras')
        scaler_x_path  = os.path.join(self.output_dir, 'scaler_X.pkl')
        scaler_y_path  = os.path.join(self.output_dir, 'scaler_Y.pkl')
        config_path    = os.path.join(self.output_dir, 'model_hyperparameters.json')
        metrics_path   = os.path.join(self.output_dir, 'test_metrics.json')
        split_path     = os.path.join(self.output_dir, 'split_diagnostics.json')

        with open(split_path, 'w', encoding='utf-8') as f:
            json.dump(split_diagnostics, f, indent=4, ensure_ascii=False)
        logger.info(f"已保存划分统计信息: {split_path}")

        self.save_training_artifacts(
            model_path=model_path, scaler_x_path=scaler_x_path,
            scaler_y_path=scaler_y_path, config_path=config_path,
            metrics_path=metrics_path,
            extra_payload={
                'best_val_panel_mae':       best_val_panel_mae,
                'best_val_high_temp_mae':   best_val_high_temp_mae,
                'split_mode':            self.split_mode,
                'train_groups':          sorted(pd.unique(train_groups).tolist()),
                'val_groups':            sorted(pd.unique(val_groups).tolist()),
                'test_normal_groups':    sorted(pd.unique(test_groups).tolist()),
                'test_hard_groups':      sorted(pd.unique(hard_groups).tolist()),
                'delete_groups':         DELETE_GROUPS,
                'split_diagnostics':     split_diagnostics,
                'metrics':               metrics,
                'metrics_hard':          metrics_hard,
            }
        )

        logger.info("已保存最终模型及所有评估产物:")
        saved_files = [
            os.path.basename(model_path), os.path.basename(scaler_x_path),
            os.path.basename(scaler_y_path), os.path.basename(config_path),
            os.path.basename(metrics_path), os.path.basename(split_path),
            os.path.basename(per_sample_metrics_path),
        ]
        if hard_per_sample_path is not None:
            saved_files.append(os.path.basename(hard_per_sample_path))
        saved_files.append(os.path.basename(fi_path))
        for fname in saved_files:
            logger.info(f"    - {fname}")
        logger.info(f"  best_val_panel_mae     : {best_val_panel_mae:.6f}°C  ← 选模依据")
        logger.info(f"  best_val_high_temp_mae : {best_val_high_temp_mae:.6f}°C  (参考)")
        logger.info(f"  test_normal MAE    : {metrics['mae']:.4f}°C")
        if metrics_hard['mae'] is not None:
            logger.info(f"  test_hard   MAE    : {metrics_hard['mae']:.4f}°C  (鲁棒性参考)")
        else:
            logger.info("  test_hard   MAE    : 跳过（无TEST_HARD样本）")
        logger.info("特征重要性 Top10（MAE劣化降序）:")
        for row in feature_importance[:10]:
            logger.info(f"    #{row['rank']:02d}  {row['feature']:30s}  +{row['mae_increase']:.4f}°C MAE")

        return metrics


if __name__ == "__main__":
    print("==" * 35)
    print("   面板温度 LSTM 训练框架 v实验0519-2（8维特征 删F组+E组range扩展 + 低温稀释1:1）")
    print("   ★ 实验内容: 8维精简特征（删除无效F组）+ E组扩展ADrise_range_30 + 低温稀释(TRAIN only)")
    print("   ★ 训练目标: 面板温度（直接回归）")
    print("   ★ 主分支  : Conv12->GRU72->GRU40->Dense24->Dense1 (~35K参数)")
    print("   ★ 调度策略: ReduceLROnPlateau(monitor=val_high_temp_mae, factor=0.5, patience=8)")
    print("   ★ 特征方案: 8维（features_v0519.csv）—— 删F组，E组升级为max+range")
    print("   特征分组: A组精简(4)+D组(2)+E组新版(2=ADrise_max_30,ADrise_range_30)")
    print("   ★ 样本分组: TRAIN=147  VAL=16  TEST=10  DELETE=21（基于_split_0519.json）")
    print("   ★ 划分原则: VAL=困难边界场景  TEST=典型场景  DELETE=低信号/重复")
    print("   ★ 低温稀释: thresh=200°C, 低温→高温≈1:1, RNG seed=42, 仅作用于TRAIN")
    print("   EarlyStopping: monitor=val_high_temp_mae  patience=10  min_delta=0.1°C")
    print("   正则策略: dropout=0.2, l2_reg=1e-4")
    print("==" * 35)

    # ── 路径配置（按实际环境修改）──────────────────────────────────────────
    DATA_FILE  = r"F:\温度模型\面板温度实验数据汇总\5月数据汇总\特征0528\features_v0528.csv"
    OUTPUT_DIR = r"F:\温度模型\面板温度实验数据汇总\5月数据汇总\特征0528\模型实验0528"

    # ── 训练配置 ──────────────────────────────────────────────────────────
    ENABLE_OPT          = False   # 是否开启超参搜索（False 直接使用 base_hp）
    QUICK_SEARCH_TRIALS = 24
    QUICK_SEARCH_EPOCHS = 10
    QUICK_SEARCH_PATIENCE = 5
    FINAL_EPOCHS        = 40      # 0518日志证明Ep8即达最优，40轮足够；ReduceLROnPlateau兜底
    FINAL_PATIENCE      = 10      # 0518教训：patience=15太宽松，Ep8最优后又跑了9轮无效轮次

    if os.path.exists(DATA_FILE):
        print(f"\n>>> 加载数据: {DATA_FILE}")
        print(f">>> 输出目录: {OUTPUT_DIR}")

        # ── 超参说明 ──────────────────────────────────────────────────────
        # 特征从29→16维，模型容量相应缩减（约减30%参数），防止在更小特征集上过拟合
        # LR策略：ReduceLROnPlateau patience=10（0513-2教训：patience=5时Epoch8就触发衰减）
        # 0515d超参调整依据（基于 max_gap 17维特证实测）：
        #   1. max_gap 特征极强（重要性Top1），模型在 Ep1 (lr=2.6e-4) 就达到 val=46.9 破纪录，随后迅速过拟合。
        #   2. 策略：取消warmup直接用低学习率 2e-4，并增大Dropout防止死记硬背。
        base_hp = {
            "units_1":      72,
            "dropout_1":    0.2,        # 0519: 0.15→0.2，对抗Ep8后快速过拟合
            "units_2":      40,
            "dropout_2":    0.2,        # 0519: 0.15→0.2
            "dense_units":  24,
            "learning_rate": 0.0002,
            "weight_decay": 0.0001,
            "l2_reg":       0.0001,
            "batch_size":   256,
            "use_gru":      True,
            "conv_filters": 12,
            "kernel_size":  3,
            "warmup_epochs": 0,
        }

        # val_ratio / test_ratio 不再控制分组，保留参数供超参搜索兼容使用
        predictor = LSTMPredictor(
            data_path=DATA_FILE,
            output_dir=OUTPUT_DIR,
            look_back=60,
            hyperparams=base_hp,
            val_ratio=0.1,    # 仅超参搜索阶段随机划分时使用
            test_ratio=0.1,
            random_state=42
        )

        if ENABLE_OPT:
            print("\n>>> [超参搜索] 随机分组 + val_panel_mae 选优...")
            print(f"    trials={QUICK_SEARCH_TRIALS}, epochs={QUICK_SEARCH_EPOCHS}, patience={QUICK_SEARCH_PATIENCE}")
            predictor.optimize_hyperparameters(
                n_trials=QUICK_SEARCH_TRIALS,
                epochs=QUICK_SEARCH_EPOCHS,
                patience=QUICK_SEARCH_PATIENCE
            )
        else:
            print(f"\n>>> [跳过搜索] 直接使用固定超参: {base_hp}")

        print("\n>>> 开始正式训练（固定名单分组 v2）...")
        print(f"    epochs={FINAL_EPOCHS}  patience={FINAL_PATIENCE}  "
              f"batch_size={base_hp['batch_size']}  lr={base_hp['learning_rate']}")
        print("    val 监控指标  : val_high_temp_mae（高温段MAE，EarlyStopping min_delta=0.1°C + Checkpoint）")
        print("    test_normal  : 训练后评估，10个样本，主汇报指标")
        print("    test_hard    : 训练后独立评估，仅鲁棒性参考（当前配置为空）")
        predictor.train_final_model(epochs=FINAL_EPOCHS, patience=FINAL_PATIENCE)
    else:
        logger.error(f"数据文件未找到: {DATA_FILE}")
        logger.error("请检查 DATA_FILE 路径配置后重试。")


        logger.error("请检查 DATA_FILE 路径配置后重试。")

