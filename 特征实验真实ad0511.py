# -*- coding: utf-8 -*-
"""
Option D 全特征生成 v0511（纯CSV输出，无绘图）
输出：OUTPUT_DIR/D_all_features.csv
特征维数：29维 + Sample_ID + 面板温度
"""

import os
import glob
import logging
import numpy as np
import pandas as pd
from scipy.stats import kurtosis as sp_kurtosis

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ======================================================================
#  ★★★  可自由修改的目录配置区  ★★★
# ======================================================================
INPUT_DIR  = r'F:\温度模型\面板温度实验数据汇总\4月新数据-汇总'
OUTPUT_DIR = r'F:\温度模型\面板温度实验数据汇总\4月新数据-汇总\特征0511'
# ======================================================================


# ── 列名常量（如原始CSV列名不同，在此修改）────────────────────────────
TARGET_COL = '面板温度'
CENTER_COL = '(主)AD7_温度'
POWER_COL  = '加热功率'
RING_COLS  = ['AD{}_温度'.format(i) for i in range(1, 7)]


def load_csv(path):
    """尝试多种编码读取，校验必要列后返回 DataFrame"""
    required = [TARGET_COL, CENTER_COL, POWER_COL] + RING_COLS
    for enc in ['utf-8', 'utf-8-sig', 'gbk', 'gb18030']:
        try:
            df = pd.read_csv(path, encoding=enc)
            if all(c in df.columns for c in required):
                return df
        except Exception:
            continue
    return None


def build_features(df, sample_id):
    """构建29维特征，返回含 Sample_ID 和目标列的 DataFrame"""
    feat = pd.DataFrame(index=df.index)
    ra   = df[RING_COLS].values    # shape (N, 6)

    # A组：背景温度基准
    ring_mean   = ra.mean(axis=1)
    ring_median = np.median(ra, axis=1)
    feat['ring_mean']    = ring_mean
    feat['ring_median']  = ring_median
    feat['ADmax']        = ra.max(axis=1)
    feat['ADmin']        = ra.min(axis=1)
    feat['ADmax_ADmin']  = ra.max(axis=1) - ra.min(axis=1)
    feat['Ring_Std']     = ra.std(axis=1)
    feat['AD7_temp']     = df[CENTER_COL].values
    feat['Center_Ring']  = df[CENTER_COL].values - ring_mean

    # B组：残差方向特征
    for i in range(6):
        feat['AD{}_res'.format(i + 1)] = ra[:, i] - ring_mean

    # C组：热点核心特征
    feat['ADmax_excess']      = ra.max(axis=1) - ring_median
    sorted_ra = np.sort(ra, axis=1)[:, ::-1]
    feat['max_gap']           = sorted_ra[:, 0] - sorted_ra[:, 1]
    res_med = ra - ring_median[:, None]
    sq_sum  = (res_med ** 2).sum(axis=1).clip(1e-6)
    feat['hotspot_dominance'] = (res_med.max(axis=1) ** 2) / sq_sum
    feat['res_kurtosis']      = [float(sp_kurtosis(row)) for row in res_med]
    feat['mean_median_gap']   = ring_mean - ring_median

    # D组：功率特征
    feat['Power']     = df[POWER_COL].values
    feat['PW_EMA120'] = df[POWER_COL].ewm(span=120, adjust=False).mean().values

    # E组：5步差分动态特征
    def _diff5(arr):
        return pd.Series(arr).diff(5).fillna(0).values

    feat['ring_mean_dT5']    = _diff5(ring_mean)
    feat['AD7_dT5']          = _diff5(df[CENTER_COL].values)
    feat['Center_Ring_dT5']  = _diff5(feat['Center_Ring'].values)
    feat['Ring_Std_dT5']     = _diff5(feat['Ring_Std'].values)
    feat['PW_dT5']           = _diff5(df[POWER_COL].values)
    feat['ADmax_excess_dT5'] = _diff5(feat['ADmax_excess'].values)
    feat['max_gap_dT5']      = _diff5(feat['max_gap'].values)
    feat['hotspot_dom_dT5']  = _diff5(feat['hotspot_dominance'].values)

    # 目标列 + 来源标记
    feat[TARGET_COL] = df[TARGET_COL].values
    feat.insert(0, 'Sample_ID', sample_id)

    return feat


if __name__ == '__main__':
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print('=' * 60)
    print('Option D 特征生成 v0511（纯CSV输出）')
    print('  输入目录 : ' + INPUT_DIR)
    print('  输出目录 : ' + OUTPUT_DIR)
    print('=' * 60)

    csvs = sorted(glob.glob(os.path.join(INPUT_DIR, '*.csv')))
    if not csvs:
        print('>>> 错误：输入目录下未找到任何 CSV 文件')
        exit()
    print('Found CSVs: {}'.format(len(csvs)))

    all_feat_df = []

    for i, path in enumerate(csvs):
        df = load_csv(path)
        if df is None:
            print('[{}/{}] SKIP（缺少必要列）: {}'.format(i+1, len(csvs), os.path.basename(path)))
            continue
        sample_id = os.path.splitext(os.path.basename(path))[0]
        feat = build_features(df, sample_id)
        all_feat_df.append(feat)
        print('[{}/{}] OK  shape={}  {}'.format(i+1, len(csvs), feat.shape, sample_id))

    if not all_feat_df:
        print('>>> 错误：未能生成任何特征数据，请检查输入文件列名')
        exit()

    full_df  = pd.concat(all_feat_df, ignore_index=True)
    csv_path = os.path.join(OUTPUT_DIR, 'D_all_features.csv')
    full_df.to_csv(csv_path, index=False, encoding='utf-8-sig')

    print('\n' + '-' * 60)
    print('>>> 输出文件 : ' + csv_path)
    print('>>> 数据形状 : {}'.format(full_df.shape))
    print('>>> 列名列表 :')
    for j, col in enumerate(full_df.columns):
        print('      {:02d}. {}'.format(j + 1, col))
    print('-' * 60)
    print('Done.')