# -*- coding: utf-8 -*-
# ============================================================
# 旁路实验  模型试验0512系列（0512-2 ~ 0512-5）
# 架构: Conv8 → GRU64 → GRU32 → Dense16（主分支）
#       + ring_mean/Power/PW_EMA120/ring_mean_dT5 → 瞬态物理直连旁路（shortcut）
# 特征: 26维（去除 max_gap / max_gap_dT5 / hotspot_dom_dT5）
# 分组: TRAIN=93  VAL=23  TEST_NORMAL=13  TEST_HARD=19（仅评估）
# 调度: 余弦退火 lr 0.001→1e-5  EarlyStopping patience=15
# 结果: 各子版本 MAE 58~54°C，全部劣于基线 0512，旁路结构无正向效果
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
from tensorflow.keras.layers import Conv1D, GRU, LSTM, Dense, Dropout, BatchNormalization, Input, Add, Flatten
from tensorflow.keras.models import Model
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
# 固定样本划分配置 v3（基于模型评价结果人工审核确认，2025-05-07）
# TRAIN=95 / VAL=23 / TEST_NORMAL=12 / TEST_HARD=23 / DELETE=6（已排除）
# 共保留样本150个（目录152个CSV - 2个无效分配），6个异常/崩溃样本已从原始数据中删除
# v0507变更：新增3个物理标注异常样本至DELETE，对应从TEST_HARD(-2)/TEST_NORMAL(-1)中移除
# =============================================================================

# ---------- 6个确认删除的样本（加载数据时自动过滤，不进入任何分组）----------
# 修改说明（v0507）：新增3个物理标注异常样本
#   14号锅具_日期1-13-10-53-7  同锅同日另一个MAE=3.7°C，此样本MAE=115°C，推断测温点位移位
#   锅具_日期4-9-11-58-0       span=14°C MAE=71°C R²=-685，极端窄幅预测崩溃
#   锅具_日期4-16-16-40-26_AD  max=141°C MAE=215°C，预测误差超过实际温度，不可解释
DELETE_GROUPS = [
    "15号锅具_急升急降日期1-21-15-56-57_周期1_TEMP",   # F类 MAE=56.94 R²=-85.22 低温窄幅整段高估
    "锅具_偏锅_日期4-10-14-28-17_周期1_TEMP",           # F类 MAE=65.16 R²=-96.49 初始帧即偏离
    "锅具_日期4-14-17-53-27_周期1_TEMP",                # F类 MAE=97.04 R²=-457.83 信号近似水平线全程高估
    "14号锅具_日期1-13-10-53-7_周期1_TEMP",             # 物理标注异常 MAE=115°C，同锅同日另样本MAE=3.7°C，文件已删除
    "锅具_日期4-9-11-58-0_周期1_TEMP",                  # 极端窄幅崩溃 span=14°C MAE=71°C R²=-685，文件已删除
    "锅具_日期4-16-16-40-26_周期1_AD",                  # 不可解释 max=141°C MAE=215°C R²=-145，文件已删除
    "5号锅具_中心偏锅_日期1-22-17-28-31_周期1_TEMP",    # 数据质量问题，已删除（v0507）
    "4号锅具_日期1-15-11-30-45_周期1_TEMP",             # 数据质量问题，已删除（v0507）
]

# ---------- TRAIN 95个：A类24 + B类40 + C类18 + G类5(鲁棒性增强) + H类8 ----------
FIXED_SPLIT_CONFIG = {
    'train_groups': [
        # A类 稳定主干（MAE<=8，中低温，曲线形态可学习）
        "15号锅具_日期1-14-17-2-10_周期1_TEMP",
        "15号锅具_急升急降_日期1-20-16-20-35_周期1_TEMP",
        "4号锅具_日期12-31-10-29-4_周期1_TEMP",
        "锅具_状态1_状态2_日期4-15-10-28-41_周期1_TEMP",
        "4号锅具_日期12-22-15-28-19_周期1_TEMP",
        "14号锅具_急升急降_日期1-21-16-42-18_周期1_TEMP",
        "锅具_日期4-20-15-22-19_周期1_TEMP",
        "18号锅具_日期12-29-15-9-46_周期1_TEMP",
        "21号锅具_偏锅急升急降_日期1-22-15-43-48_周期1_TEMP",
        "锅具__日期4-20-17-55-57_周期1_TEMP",
        "锅具_日期4-13-15-32-0_周期1_TEMP",
        "5号锅具__日期12-23-12-27-31_周期1_TEMP",
        "5号锅具_日期12-23-13-49-19_周期1_TEMP",
        "16号锅具_偏锅_日期1-29-17-20-33_周期1_TEMP",
        "901号锅具_状态1_状态2_日期1-8-10-52-42_周期1_TEMP",
        "锅具_状态1_状态2_日期4-20-16-2-7_周期1_TEMP",
        "16号锅具_日期12-19-15-47-4_周期1_TEMP",
        "锅具_偏锅_日期4-13-17-49-0_周期1_TEMP",
        "锅具__日期4-15-16-48-0_周期1_TEMP",
        "锅具_日期4-20-14-38-52_周期1_TEMP",
        "锅具_日期4-13-16-6-23_周期1_TEMP",
        "正常锅恒功变换_周期1_TEMP",
        "15号锅具_日期12-19-17-58-45_周期1_TEMP",
        "5号锅具_状态1_状态2_日期1-14-17-52-42_周期1_TEMP",
        # B类 高温宽幅主工况（max>=250°C 或 span>=150°C，MAE<=30）
        "锅具_状态1_状态2_日期4-16-17-25-35_周期1_TEMP",
        "14号锅具__日期12-19-17-24-37_周期1_TEMP",
        "2号锅具__日期12-24-11-54-15_周期1_TEMP",
        "15号锅具-日期12-29-17-15-7_周期1_TEMP",
        "锅具_日期4-14-16-40-7_周期1_TEMP",
        "16号锅具__日期12-19-11-52-3_周期1_TEMP",
        "锅具__日期4-16-15-56-23_周期1_AD",
        "锅具_偏锅位置中心_日期4-16-10-52-54_周期1_TEMP",
        "锅具_日期4-13-10-18-40_周期1_TEMP",
        "9号锅具_日期12-24-10-43-9_周期1_TEMP",
        "锅具_偏锅位置中心_日期4-16-10-21-5_周期1_TEMP",
        "8号锅具_状态1_状态2_日期1-8-14-13-20_周期1_TEMP",
        "9号锅具_破裂_日期1-7-17-53-27_周期1_TEMP",
        "15号锅具__日期12-22-10-19-6_周期1_TEMP",
        "900号锅具_偏锅功率3_日期1-28-14-17-46_周期1_TEMP",
        "902号锅具_日期12-22-18-5-47_周期1_TEMP",
        "11号锅具_状态1_状态2_日期1-9-10-49-14_周期1_TEMP",
        "904号锅具__日期12-24-17-6-42_周期1_TEMP",
        "11锅具_未知状态_日期1-13-16-32-30_周期1_TEMP",
        "903号锅具__日期12-29-13-54-21_周期1_TEMP",
        "901锅具_日期12-22-16-46-39_周期1_TEMP",
        "6号锅具__日期1-4-15-22-25_周期1_TEMP",
        "8号锅具_日期12-24-15-26-58_周期1_TEMP",
        "锅具_日期4-10-17-21-4_周期1_TEMP",
        "锅具_偏锅_日期4-17-16-51-42_周期1_TEMP",
        "锅具_日期4-17-18-1-31_周期1_TEMP",
        "906号锅具_急升急降_日期1-20-14-12-36_周期1_TEMP",
        "1号锅具__日期12-24-17-48-8_周期1_TEMP",
        "21号锅具_偏锅_日期1-28-10-59-18_周期1_TEMP",
        "锅具_偏锅_日期4-14-15-57-46_周期1_TEMP",
        "11号锅具_日期1-14-15-24-40_周期1_TEMP",
        "12号锅具__日期12-31-11-47-36_周期1_TEMP",
        "锅具_偏锅_日期4-13-10-50-21_周期1_TEMP",
        "锅具_偏锅_日期4-13-11-59-21_周期1_TEMP",
        "11号锅具_状态1_状态2_日期1-12-17-36-35_周期1_TEMP",
        "锅具_偏锅中心摆放_日期4-16-11-36-44_周期1_AD",
        "8号锅具_状态1_状态2_日期1-7-10-48-45_周期1_TEMP",
        "1号锅具_日期1-6-16-16-35_周期1_TEMP",
        "11号锅具_恒功_日期1-12-18-3-24_周期1_TEMP",
        "锅具_偏锅_日期4-13-11-26-44_周期1_TEMP",
        # C类 低温窄幅普通（max<=130°C，span<=70°C，MAE<=15）
        "15号锅具_大偏锅_日期1-23-11-36-17_周期1_TEMP",
        "正常锅具_急升急降_日期1-22-10-28-5_周期1_TEMP",
        "正常锅具_日期12-31-17-29-36_周期1_TEMP",
        # "正常锅具_恒功变换_日期1-12-11-10-0_周期1_TEMP",  # 已移入VAL（v0506）
        "16号锅具_偏锅_日期1-29-16-37-52_周期1_TEMP",
        "正常锅具_日期1-9-16-47-33_周期1_TEMP",
        "锅具_偏锅位置在中心_日期4-13-17-14-32_周期1_TEMP",
        "4号锅具_缓升缓降_日期1-15-11-47-32_周期1_TEMP",
        "15号锅具_日期1-14-16-10-48_周期1_TEMP",
        "正常锅具_状态1_状态2_日期1-12-10-13-33_周期1_TEMP",
        "正常锅具_偏锅_急升急降_日期1-22-11-8-42_周期1_TEMP",
        "锅具_日期4-13-18-6-15_周期1_TEMP",
        # "正常锅具_日期1-9-17-36-55_周期1_TEMP",           # 已移入VAL（v0506）
        "正常锅具_恒功_日期1-12-15-12-36_周期1_TEMP",
        "5号锅具_大面积测温_日期1-21-11-28-20_周期1_TEMP",
        "锅具_日期4-20-16-41-14_周期1_TEMP",
        "锅具_偏锅_日期4-15-11-42-4_周期1_TEMP",
        "锅具_日期4-15-14-30-16_周期1_TEMP",
        # G类 高温宽幅困难（MAE>30）—— 少量进TRAIN增强鲁棒性
        "锅具_偏锅_日期4-20-11-30-11_周期1_TEMP",
        "12号锅具__日期12-25-15-24-3_周期1_TEMP",
        "锅具_日期4-20-14-3-46_周期1_TEMP",
        "锅具_日期4-20-10-54-2_周期1_TEMP",
        "锅具_偏锅_日期4-14-10-39-54_周期1_TEMP",
        # H类 中温中幅过渡（MAE<=35，不属于B/C/A/G）
        "锅具_偏锅_日期4-15-17-57-5_周期1_TEMP",
        "锅具_偏锅_日期4-20-17-17-8_周期1_TEMP",
        "正常锅具_二阶段_日期1-12-16-36-20_周期1_TEMP",
        "16号锅具_日期1-6-17-56-48_周期1_TEMP",
        "锅具_日期4-10-15-44-43_周期1_TEMP",
        "锅具_偏锅_日期4-13-14-52-28_周期1_TEMP",
        "18号锅具_日期12-23-15-1-43_周期1_TEMP",
        "14号锅具_日期1-13-11-42-25_周期1_TEMP",
    ],

    # ---------- VAL 23个：A类4 + B类10 + C类5 + H类4 ----------
    # 修改说明（v0506）：
    #   ✗ 移出3个VAL困难样本（原导致val_panel_mae虚高，EarlyStopping第4轮即停）：
    #       7号锅具_日期1-9-10-0-6              VAL中MAE=123°C → 移入TEST_HARD
    #       13号锅具_状态1_状态2_日期1-8        VAL中MAE=167°C → 移入TEST_HARD
    #       902号锅具_日期1-15-16-45-15         VAL中MAE=123°C → 移入TEST_HARD
    #   ✓ 补入3个干净样本（保持VAL总数23个不变）：
    #       5号锅具_日期1-13-15-21-14           B类高温宽幅 R²=0.64 MAE~39°C
    #       正常锅具_恒功变换_日期1-12-11-10-0  H类中温恒功变换 MAE~24°C
    #       正常锅具_日期1-9-17-36-55           C类低温 MAE~42°C
    'val_groups': [
        # A类
        "锅具_偏锅_日期4-15-17-23-22_周期1_TEMP",
        "5号锅具__日期12-29-10-45-48_周期1_TEMP",
        "锅具_状态1_状态2_日期4-15-15-33-0_周期1_TEMP",
        "锅具__日期4-13-16-40-19_周期1_TEMP",
        # B类（共10个：保留原9个干净B类，补入1个高温B类）
        "1号锅具__日期12-25-10-30-39_周期1_TEMP",
        "10号锅具__日期12-19-10-55-38_周期1_TEMP",
        "12号锅具__日期12-31-15-22-14_周期1_TEMP",
        "锅具_状态1_状态2_日期4-14-17-22-19_周期1_TEMP",
        "锅具_偏锅_日期4-10-17-57-13_周期1_TEMP",
        "906号锅具_状态1_状态2_日期1-9-11-42-38_周期1_TEMP",
        "12号锅具_日期12-25-17-3-12_周期1_TEMP",
        "锅具_日期4-14-11-18-27_周期1_TEMP",
        "7号锅具_状态1_状态2_日期1-8-18-0-24_周期1_TEMP",
        "5号锅具_日期1-13-15-21-14_周期1_TEMP",              # 新补入：B类高温宽幅 R²=0.64
        # C类
        "5号锅具_日期1-21-10-51-12_周期1_TEMP",
        "正常锅具_恒功_日期1-12-11-45-40_周期1_TEMP",
        "5号锅具_偏锅_日期1-23-10-51-44_周期1_TEMP",
        "锅具_日期4-10-10-34-12_周期1_TEMP",
        "锅具_偏锅_日期4-10-13-50-42_周期1_TEMP",
        # H类（共4个：保留原2个，新补入2个）
        "15号锅具_偏锅功率三_日期1-28-10-15-54_周期1_TEMP",
        "16号锅具_日期1-19-16-13-13_周期1_TEMP",
        "正常锅具_恒功变换_日期1-12-11-10-0_周期1_TEMP",     # 新补入：H类恒功变换 MAE~24°C
        "正常锅具_日期1-9-17-36-55_周期1_TEMP",              # 新补入：C类低温 MAE~42°C
    ],

    # ---------- TEST_NORMAL 13个：A类3 + B类7 + C类3 ----------
    # 修改说明（v0506）：
    #   ✗ 移出3个极端高温样本（训练集S1_max=299°C，这些样本面板温超500°C，属于区间外推）：
    #       13号锅具_日期12-23-16-49-32          MAE=159°C max=570°C → 移入TEST_HARD
    #       904锅具_日期1-19-10-9-29             MAE=147°C max=593°C → 移入TEST_HARD
    #       904号锅具_状态1_状态2_日期1-15-17-34  MAE=126°C max=606°C → 移入TEST_HARD
    'test_groups': [
        # A类
        "16号锅具_缓升缓降_日期1-19-14-58-39_周期1_TEMP",
        "16号锅具_中心鼓包偏锅急升_日期1-22-16-23-39_周期1_TEMP",
        "锅具_日期4-15-16-9-45_周期1_TEMP",
        # B类（共7个：移出904号_状态1_状态2极端高温后保留7个）
        "7号锅具_日期12-25-14-2-29_周期1_TEMP",
        "锅具_偏锅_日期4-20-10-10-49_周期1_TEMP",
        "2号锅具_状态1_状态2_日期1-7-16-51-53_周期1_TEMP",
        "902号锅具_状态1_状态2_日期1-7-11-43-54_周期1_TEMP",
        "905号锅具_状态1_状态2_日期1-8-15-26-56_周期1_TEMP",
        "锅具_日期4-14-15-28-41_周期1_TEMP",
        "锅具_日期4-16-14-2-4_周期1_TEMP",
        # C类（保留MAE较合理、span>20的C类样本）
        # 移除说明（v0507）：锅具_日期4-9-11-58-0 文件已删除，从此分组移除
        "锅具_日期4-10-11-16-15_周期1_TEMP",
        "锅具_日期4-9-11-33-16_周期1_TEMP",
        "17号锅具_状态1_状态2_日期1-9-15-22-22_周期1_TEMP",
    ],
}

# ---------- TEST_HARD 22个：E类3 + G类8 + H类7 + 极端高温3（坏样本+极端样本，单独评估）----------
# 此组不参与EarlyStopping/选模，训练结束后单独跑，指标仅用于鲁棒性参考
# 修改说明（v0507）：3个样本因文件删除/数据质量问题移除（25→22个）
#   锅具_日期4-9-11-58-0：文件已删除
#   5号锅具_中心偏锅_日期1-22：数据质量问题，已删除
#   4号锅具_日期1-15-11-30-45：数据质量问题，已删除
TEST_HARD_GROUPS = [
    # E类 低温窄幅敏感（MAE>15，低温）
    "锅具_偏锅_日期4-15-13-46-6_周期1_TEMP",           # MAE=15.85 R²=-163.03 span=7°C
    "18号锅具_日期1-15-15-49-43_周期1_TEMP",            # MAE=15.95 R²=-2.68
    "锅具_状态1_状态2_日期4-15-11-3-11_周期1_TEMP",     # MAE=19.11 R²=-38.10
    # "锅具_日期4-9-11-58-0_周期1_TEMP",                # 文件已删除（v0507移除，原MAE=23.26 R²=-62.51 span=14°C）
    # G类 高温宽幅失效（MAE>38）
    "14号锅具_日期12-30-10-31-50_周期1_TEMP",           # MAE=38.07 R²=0.55
    "3号锅具_日期12-22-11-47-46_周期1_TEMP",            # MAE=65.14 R²=0.07 high_temp_mae=87.1
    "20号锅具_缓升缓降_日期1-19-17-17-28_周期1_TEMP",   # MAE=68.30 R²=-1.75
    "锅具__日期4-14-10-10-25_周期1_TEMP",               # MAE=78.81 R²=-0.39
    "904号锅具_日期1-6-17-16-3_周期1_TEMP",             # MAE=87.49 R²=-0.48
    "锅具_偏锅_日期4-14-14-40-33_周期1_TEMP",           # MAE=103.05 R²=-2.62
    "锅具_日期4-17-17-26-9_周期1_TEMP",                 # MAE=134.09 R²=-9.93
    # H类 中温中幅失效（MAE>60）
    "3号锅具_日期12-29-16-14-0_周期1_TEMP",             # MAE=60.73 R²=-3.60 high_temp_mae=87.3
    "22号锅具_偏锅_日期1-29-15-23-4_周期1_TEMP",        # MAE=73.00 R²=-24.37
    # 移除说明（v0507）：以下2个样本文件已删除，从TEST_HARD移除
    # "14号锅具_日期1-13-10-53-7_周期1_TEMP",           # 物理标注异常，文件已删除
    # "锅具_日期4-16-16-40-26_周期1_AD",                # 不可解释误差，文件已删除
    # C类极端窄幅（span<=7°C，R²极端负，移入hard）
    "锅具_偏锅_日期4-15-15-1-25_周期1_TEMP",            # MAE=9.90 R²=-37.28 span=6.87°C
    # ── 从VAL移入（v0506新增）：原VAL困难样本，不再参与选模 ─────────────
    "7号锅具_日期1-9-10-0-6_周期1_TEMP",                # 原VAL MAE=123°C R²=-4.66 max=337°C
    "13号锅具_状态1_状态2_日期1-8-16-30-20_周期1_TEMP", # 原VAL MAE=167°C R²=-7.46 max=383°C
    "902号锅具_日期1-15-16-45-15_周期1_TEMP",           # 原VAL MAE=123°C R²=-1.14 max=540°C
    # ── 从TEST_NORMAL移入（v0506新增）：极端高温样本，参考鲁棒性 ────────
    "13号锅具_日期12-23-16-49-32_周期1_TEMP",           # 原TEST MAE=159°C max=570°C
    "904锅具_日期1-19-10-9-29_周期1_TEMP",              # 原TEST MAE=147°C max=593°C
    "904号锅具_状态1_状态2_日期1-15-17-34-20_周期1_TEMP", # 原TEST MAE=126°C max=606°C（v0506新增）
]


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
        self.ring_mean_idx = None       # load_data 后设置（兼容保留）
        # 特征剪枝：三次实验中一致负/零贡献的特征，训练时从特征列中移除
        self.exclude_features = {'max_gap', 'max_gap_dT5', 'hotspot_dom_dT5'}
        # 瞬态物理旁路：取最后 3 步中这 4 个关键物理特征
        self.shortcut_features = ['ring_mean', 'Power', 'PW_EMA120', 'ring_mean_dT5']
        self.shortcut_indices = None    # load_data 后按实际特征列索引填入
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
        self.shortcut_indices = [feature_cols.index(f) for f in self.shortcut_features
                                 if f in feature_cols]
        missing_sc = [f for f in self.shortcut_features if f not in feature_cols]
        if missing_sc:
            logger.warning(f"瞬态旁路: 以下特征不存在，已跳过: {missing_sc}")
        sc_names = [feature_cols[i] for i in self.shortcut_indices]
        logger.info(f"瞬态旁路特征（{len(sc_names)}个）: {sc_names}  索引={self.shortcut_indices}")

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
            test_hard_groups = TEST_HARD_GROUPS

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

        # 统计未被任何分组覆盖的样本（方便排查遗漏）
        all_assigned = train_set | val_set | test_set | hard_set | del_set
        unassigned = in_data - all_assigned
        if unassigned:
            logger.warning(f"⚠️  以下样本未分配到任何分组，将被忽略: {sorted(unassigned)}")

        def _make_mask(target_set):
            return np.array([(g in target_set and g not in del_set and g not in leaked) for g in groups])

        train_mask = _make_mask(train_set)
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

    def compute_sample_weights(self, panel_targets,
                               low_temp_threshold=150.0, low_temp_weight=2.0,
                               mid_temp_threshold=200.0, mid_temp_weight=1.3):
        """不加权：所有样本权重统一为 1.0，恢复标准 MAE 训练。"""
        p = np.asarray(panel_targets).reshape(-1)
        w = np.ones(len(p), dtype=np.float32)
        logger.info(f"样本权重统计: 不加权模式，全部 w=1.0（共{len(p)}个序列）")
        return w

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
        """基准小模型 + ring_mean 物理直连旁路（shortcut branch）。
        主 RNN 分支学习面板温度的非线性校正，旁路分支提供 ring_mean→面板温度的线性基准。
        两路输出经 Add 层合并，让梯度同时通过两条路径反传，提升训练稳定性。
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
        rnn_out = Dense(1, name='rnn_out')(x)

        # ── 瞬态物理直连旁路（最后 3 步 × 4 关键物理特征）──────────────────────
        # 设计意图：为模型提供「当下物理刺激」的快速通道，与 GRU 时序分支互补
        #   ring_mean     : 当前线盘均温（绝对温度基准，最强直接相关量）
        #   Power         : 当前加热功率（瞬时能量输入）
        #   PW_EMA120     : 功率慢变趋势（长期加热状态，避免功率毛刺干扰）
        #   ring_mean_dT5 : 线盘温升斜率（热动态方向：正在升温/降温/稳定）
        # 取最后 3 步使旁路能感知微弱的趋势，而不只是单个瞬时值
        sc_indices = self.shortcut_indices   # load_data 后设置的 Python int list
        sc_steps = 3
        sc_in = inp[:, -sc_steps:, :]                          # (batch, 3, 26)
        sc_sel = tf.gather(sc_in, sc_indices, axis=2)          # (batch, 3, n_sc)
        sc_flat = Flatten(name='sc_flat')(sc_sel)              # (batch, 3*n_sc)
        sc = Dense(16, activation='relu', name='sc_dense')(sc_flat)
        sc_out = Dense(1, name='sc_out')(sc)

        # ── 加法融合：主 RNN 预测 + ring_mean 线性基准 ──────────────────────
        output = Add(name='output')([rnn_out, sc_out])

        optimizer = AdamW(
            learning_rate=self.hp['learning_rate'],
            weight_decay=self.hp['weight_decay']
        )

        model = Model(inputs=inp, outputs=output)
        model.compile(optimizer=optimizer, loss=asymmetric_residual_mae_loss, metrics=['mae'])
        return model

    def cosine_decay_scheduler(self, epoch, lr):
        """按当前训练总轮数自适应的余弦退火学习率调度。
        min_lr 下限设为 lr*0.01（~1e-5），让模型在低学习率区域充分精细化。
        """
        total_epochs = max(1, int(getattr(self, 'current_total_epochs', 20)))
        warmup_epochs = min(3, max(1, total_epochs // 10))
        decay_epochs = max(1, total_epochs - warmup_epochs)
        # 下限从 lr*0.02 改为 lr*0.01，给低lr区域更多探索空间
        min_lr = max(1e-6, self.hp['learning_rate'] * 0.01)

        if epoch < warmup_epochs:
            return self.hp['learning_rate']

        progress = min(epoch - warmup_epochs, decay_epochs)
        cosine = 0.5 * (1 + np.cos(np.pi * progress / decay_epochs))
        return self.hp['learning_rate'] * cosine + min_lr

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
            'test_hard':   self.summarize_split_distribution(y_hard_raw,  hard_groups,   'test_hard',
                                                             panel_values=panel_hard,   anchor_values=anchor_hard),
        }

        self.scaler_X, self.scaler_y = self.fit_scalers(X_train_raw, y_train_raw)
        X_train, y_train = self.transform_sequences(X_train_raw, y_train_raw, self.scaler_X, self.scaler_y)
        X_val,   y_val   = self.transform_sequences(X_val_raw,   y_val_raw,   self.scaler_X, self.scaler_y)
        # ── 低温段样本加权（等效于在损失上加权）────────────────────────────
        train_sample_weights = self.compute_sample_weights(panel_train)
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
        callbacks = [
            panel_metrics_cb,
            # ── 监控指标：val_panel_mae（全局面板温度MAE）
            #    更稳定，覆盖全温度段，不受高温子集噪声主导
            ModelCheckpoint(filepath=ckpt_path, monitor='val_panel_mae', mode='min',
                            save_best_only=True, save_weights_only=False, verbose=1),
            EarlyStopping(monitor='val_panel_mae', mode='min', patience=patience,
                          min_delta=0.3, restore_best_weights=True),
            LearningRateScheduler(self.cosine_decay_scheduler),
            LRLogger()
        ]

        history = self.model.fit(
            X_train, y_train, epochs=epochs, batch_size=self.hp['batch_size'],
            validation_data=(X_val, y_val), callbacks=callbacks, verbose=2,
            sample_weight=train_sample_weights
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
        X_hard, y_hard = self.transform_sequences(X_hard_raw_hold, y_hard_raw_hold, self.scaler_X, self.scaler_y)
        X_hard_raw_hold = y_hard_raw_hold = None
        hard_per_sample_path = os.path.join(self.output_dir, 'test_hard_per_sample_metrics.json')
        metrics_hard = self.evaluate(
            X_hard, y_hard, history=None, save_plot=True,
            plot_name='prediction_comparison_test_hard.png',
            groups=hard_groups, per_sample_metrics_path=hard_per_sample_path,
            panel_targets=panel_hard   # v0512: anchor_s1 已废弃，不再传入
        )
        logger.info(
            f"【TEST_HARD】MAE={metrics_hard['mae']:.4f}°C  RMSE={metrics_hard['rmse']:.4f}°C  "
            f"R²={metrics_hard['r2']:.4f}  高温MAE={metrics_hard['high_temp_mae']}"
        )
        logger.info("⚠️  TEST_HARD 指标仅供鲁棒性参考，不计入正式评估，不参与模型选择。")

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
        for fname in [
            os.path.basename(model_path), os.path.basename(scaler_x_path),
            os.path.basename(scaler_y_path), os.path.basename(config_path),
            os.path.basename(metrics_path), os.path.basename(split_path),
            os.path.basename(per_sample_metrics_path), os.path.basename(hard_per_sample_path),
            os.path.basename(fi_path),
        ]:
            logger.info(f"    - {fname}")
        logger.info(f"  best_val_panel_mae     : {best_val_panel_mae:.6f}°C  ← 选模依据")
        logger.info(f"  best_val_high_temp_mae : {best_val_high_temp_mae:.6f}°C  (参考)")
        logger.info(f"  test_normal MAE    : {metrics['mae']:.4f}°C")
        logger.info(f"  test_hard   MAE    : {metrics_hard['mae']:.4f}°C  (鲁棒性参考)")
        logger.info("特征重要性 Top10（MAE劣化降序）:")
        for row in feature_importance[:10]:
            logger.info(f"    #{row['rank']:02d}  {row['feature']:30s}  +{row['mae_increase']:.4f}°C MAE")

        return metrics


if __name__ == "__main__":
    print("=" * 70)
    print("   面板温度 LSTM 训练框架 v试验0512-5")
    print("   ★ 实验内容: 直接回归 + 瞬态物理直连旁路 + 特征剪枝 + 参数量~70K")
    print("   ★ 训练目标: 面板温度（直接回归）")
    print("   ★ 主分支  : Conv12->GRU100->GRU64->Dense32->Dense1  参数~70K（v0512-4基准35K×2）")
    print("   ★ 旁路分支: 最后3步×[ring_mean,Power,PW_EMA120,ring_mean_dT5]->Flatten->Dense16->Dense1")
    print("   ★ 特征剪枝: 去除 max_gap / max_gap_dT5 / hotspot_dom_dT5（3次实验一致负/零贡献）")
    print("   特征集: 26维（D_all_features_balanced.csv，AD槽位均衡）")
    print("   TRAIN=95  VAL=23  TEST_NORMAL=13  TEST_HARD=22  DELETE=8")
    print("   EarlyStopping: monitor=val_panel_mae  patience=15  min_delta=0.3°C")
    print("   余弦退火: lr 0.001 → ~1e-5  epochs=60")
    print("=" * 70)

    # ── 路径配置（按实际环境修改）──────────────────────────────────────────
    DATA_FILE  = r"F:\温度模型\面板温度实验数据汇总\4月新数据-汇总\特征0511\D_all_features_balanced.csv"
    OUTPUT_DIR = r"F:\温度模型\面板温度实验数据汇总\4月新数据-汇总\特征0511\模型试验0512-5"

    # ── 训练配置 ──────────────────────────────────────────────────────────
    ENABLE_OPT          = False   # 是否开启超参搜索（False 直接使用 base_hp）
    QUICK_SEARCH_TRIALS = 24
    QUICK_SEARCH_EPOCHS = 10
    QUICK_SEARCH_PATIENCE = 5
    FINAL_EPOCHS        = 60      # 60轮：让余弦退火走完主要下降段（前30轮lr从1e-3降至~5e-4）
    FINAL_PATIENCE      = 15     # 15轮：配合val_high_temp_mae，避免噪声提前停止

    if os.path.exists(DATA_FILE):
        print(f"\n>>> 加载数据: {DATA_FILE}")
        print(f">>> 输出目录: {OUTPUT_DIR}")

        base_hp = {
            "units_1":      100,       # 72→100，GRU第一层（~70K总参数）
            "dropout_1":    0.15,
            "units_2":      64,        # 40→64，GRU第二层
            "dropout_2":    0.15,
            "dense_units":  32,        # 24→32，全连接层
            "learning_rate": 0.001,   # 超参搜索最优：0.001 → 0.0012
            "weight_decay": 0.0001,
            "l2_reg":       0.0002,
            "batch_size":   512,       # 恢复512，步数减半，速度翻倍
            "use_gru":      True,
            "conv_filters": 12,
            "kernel_size":  5          # 超参搜索最优：3 → 5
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
        print("    val 监控指标  : val_panel_mae（全局MAE，EarlyStopping min_delta=0.3°C + Checkpoint）")
        print("    test_normal  : 训练后评估，14个样本，主汇报指标")
        print("    test_hard    : 训练后独立评估，24个困难/失效样本，仅鲁棒性参考")
        predictor.train_final_model(epochs=FINAL_EPOCHS, patience=FINAL_PATIENCE)
    else:
        logger.error(f"数据文件未找到: {DATA_FILE}")
        logger.error("请检查 DATA_FILE 路径配置后重试。")
