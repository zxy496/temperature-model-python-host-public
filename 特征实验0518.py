# -*- coding: utf-8 -*-
"""
新特征方案 v0518（19维）纯CSV输出，无绘图
──────────────────────────────────────────────────────────────
在 v0516（17维）基础上，将 F组 替换为电流/功率比特征（3维）：

A组(6维) 背景基准：ring_mean, ring_median, ADmax, ADmax_ADmin,
                   Ring_Std, Center_Ring
  删除原29维中的 ADmin（=ADmax - ADmax_ADmin，线性依赖）
  删除原29维中的 AD7_temp（=Center_Ring + ring_mean，线性依赖）

B组(6维) 槽位残差：AD1_res ~ AD6_res = ADi_温度 - ring_mean
  公式与旧版相同，列名相同

C组(1维) 热点强度：ADmax_excess = ADmax - ring_median
  删除 max_gap（top1-top2）：与锅具摆放偏心程度耦合，
  旋转均衡无法消除位置偏见，属干扰特征。

D组(2维) 功率：Power, PW_EMA120
  与旧版相同

E组(1维) 局部升温速率：ADrise_max_30
  = max(ADi.diff(30) for i in 1~6)
  捕捉任意槽位30步内的最快升温速率（热点迁移信号）
  替换原29维中整组8个dT5动态特征

F组(3维) 电流/功率比（偏锅电气特征）：ip_ratio, ip_ratio_ema, ip_ratio_std30
  物理原理：偏锅 → 线圈与锅底电磁耦合变差 → 同功率下逆变器以更低电流驱动
            → 电流/功率比（I/P）在偏锅时系统性偏低，且波动更大。
  实测验证（90样本，正常n=63 / 偏锅n=27，Cohen's d）：
    ip_ratio_ema  d=0.69  正常均值=2.18  偏锅均值=2.10  ✅
    ip_ratio_std  d=0.57  正常std更小    偏锅std更大    ✅
    15号大偏锅专项：ip_median 1.53 vs 正常 2.15-2.18（差异 -29%）

  ip_ratio        = 电流 / (加热功率 + 1e-3)   逐行瞬时值
  ip_ratio_ema    = ip_ratio 的 EMA(span=120)   慢速平滑，反映当前耦合效率水平
  ip_ratio_std30  = ip_ratio 的 30步滚动标准差  反映I/P波动，偏锅时更大

  注：Power≈0（待机/关火）时 ip_ratio 数值会虚高，
      但 EMA 和滚动std会被零功率段拉低/平滑，不构成方向性噪声；
      模型可通过 Power 列直接屏蔽低功率段。

  旧特征 ADmax_ADmin_per_power（1维）已废弃：
    该特征在低功率段会产生极端大值（千倍量级噪声），
    样本均值完全被低功率待机行主导，无法区分偏锅方向。

输出：OUTPUT_DIR/features_v0518.csv
列顺序：Sample_ID, A×6, B×6, C×1, D×2, E×1, F×3, 面板温度  共21列
──────────────────────────────────────────────────────────────
"""

import os
import glob
import logging
import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ======================================================================
#  ★★★  可自由修改的目录配置区  ★★★
# ======================================================================
INPUT_DIR  = r'F:\温度模型\面板温度实验数据汇总\五月新数据-副本'
OUTPUT_DIR = r'F:\温度模型\面板温度实验数据汇总\五月新数据-副本\特征0518'
# ======================================================================

ADRISE_STEP   = 30   # E组差分步长（秒），根据figA扫描结果选定
IP_EMA_SPAN   = 120  # F组 ip_ratio_ema 的 EMA span
IP_STD_WINDOW = 30   # F组 ip_ratio_std30 的滚动窗口

# ── 列名常量（如原始CSV列名不同，在此修改）──────────────────────────────
TARGET_COL  = '面板温度'
CENTER_COL  = '(主)AD7_温度'
POWER_COL   = '加热功率'
CURRENT_COL = '电流'
RING_COLS   = ['AD{}_温度'.format(i) for i in range(1, 7)]


def load_csv(path):
    """尝试多种编码读取，校验必要列后返回 DataFrame"""
    required = [TARGET_COL, CENTER_COL, POWER_COL, CURRENT_COL] + RING_COLS
    for enc in ['utf-8', 'utf-8-sig', 'gbk', 'gb18030']:
        try:
            df = pd.read_csv(path, encoding=enc)
            if all(c in df.columns for c in required):
                return df
        except Exception:
            continue
    return None


def build_features(df, sample_id):
    """
    构建19维特征，返回含 Sample_ID 和目标列的 DataFrame。

    列顺序（21列）：
      Sample_ID |  A×6  |  B×6  |  C×1  |  D×2  |  E×1  |  F×3  | 面板温度
    """
    feat = pd.DataFrame(index=df.index)
    ra   = df[RING_COLS].values    # shape (N, 6)

    # ── A组：背景温度基准（6维）────────────────────────────────────────
    ring_mean   = ra.mean(axis=1)
    ring_median = np.median(ra, axis=1)
    feat['ring_mean']    = ring_mean
    # feat['ring_median']  = ring_median
    feat['ADmax']        = ra.max(axis=1)
    feat['ADmax_ADmin']  = ra.max(axis=1) - ra.min(axis=1)
    feat['Ring_Std']     = ra.std(axis=1)
    feat['Center_Ring']  = df[CENTER_COL].values - ring_mean
    # 说明：ADmin 删除（=ADmax - ADmax_ADmin，线性冗余）
    #       AD7_temp 删除（=Center_Ring + ring_mean，线性冗余）

    # ── B组：槽位残差（6维）────────────────────────────────────────────
    # ADi_res = ADi_温度 - ring_mean
    # 物理意义：第i槽位相对环形平均的偏离，正=局部热点，负=局部冷区
    for i in range(6):
        feat['AD{}_res'.format(i + 1)] = ra[:, i] - ring_mean

    # ── C组：热点强度（1维）────────────────────────────────────────────
    feat['ADmax_excess'] = ra.max(axis=1) - ring_median
    # 说明：ADmax_excess（绝对热点强度）保留
    #       max_gap（top1-top2）删除：与锅具摆放偏心耦合，属位置干扰特征，
    #       旋转均衡无法消除，已在0515d中确认并永久删除。

    # ── D组：功率特征（2维）────────────────────────────────────────────
    feat['Power']     = df[POWER_COL].values
    feat['PW_EMA120'] = df[POWER_COL].ewm(span=120, adjust=False).mean().values

    # ── E组：局部升温速率（1维）────────────────────────────────────────
    # ADrise_max_30 = max(AD1~AD6 各自的30步差分)
    # 物理意义：捕捉任意槽位30秒内最快升温速率，
    #           热点迁移至某槽位时该槽位 diff(30) 会突然飙升
    rise_mat = np.zeros((len(df), 6))
    for i in range(6):
        rise_mat[:, i] = (pd.Series(ra[:, i], index=df.index)
                          .diff(ADRISE_STEP)
                          .fillna(0)
                          .values)
    feat['ADrise_max_{}'.format(ADRISE_STEP)] = rise_mat.max(axis=1)

    # ── F组：电流/功率比（3维）──────────────────────────────────────────
    # 物理依据：偏锅 → 线圈与锅底电磁耦合变差 → 同功率下电流更低
    #   ip_ratio       = 电流 / (加热功率 + 1e-3)   逐行瞬时值
    #   ip_ratio_ema   = ip_ratio 的 EMA(span=120)   慢速平滑耦合效率水平
    #   ip_ratio_std30 = ip_ratio 的30步滚动标准差   偏锅时波动更大
    # 注：加 1e-3 防止 Power=0 时除零
    pwr_safe  = pd.to_numeric(df[POWER_COL],   errors='coerce').fillna(0).values
    curr      = pd.to_numeric(df[CURRENT_COL], errors='coerce').fillna(0).values
    ip_ratio  = curr / (pwr_safe + 1e-3)
    ip_series = pd.Series(ip_ratio, index=df.index)
    feat['ip_ratio']       = ip_ratio
    feat['ip_ratio_ema']   = ip_series.ewm(span=IP_EMA_SPAN, adjust=False).mean().values
    feat['ip_ratio_std30'] = ip_series.rolling(IP_STD_WINDOW, min_periods=1).std().fillna(0).values

    # ── 目标列 + 来源标记────────────────────────────────────────────────
    feat[TARGET_COL] = df[TARGET_COL].values
    feat.insert(0, 'Sample_ID', sample_id)

    return feat


if __name__ == '__main__':
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print('=' * 60)
    print('新特征方案 v0518（19维）')
    print('  A(6)+B(6)+C(1)+D(2)+E(1)+F(3=ip_ratio/ema/std30)  ADRISE_STEP={}'.format(ADRISE_STEP))
    print('  输入目录 : ' + INPUT_DIR)
    print('  输出目录 : ' + OUTPUT_DIR)
    print('=' * 60)

    csvs = sorted(glob.glob(os.path.join(INPUT_DIR, '*.csv')))
    if not csvs:
        csvs = sorted(glob.glob(os.path.join(INPUT_DIR, '**', '*.csv')))
    if not csvs:
        print('>>> 错误：输入目录下未找到任何 CSV 文件')
        raise SystemExit(1)
    print('Found CSVs: {}'.format(len(csvs)))

    all_feat_df = []
    skipped     = []

    for i, path in enumerate(csvs):
        df = load_csv(path)
        if df is None:
            skipped.append(path)
            print('[{}/{}] SKIP（缺少必要列）: {}'.format(
                i + 1, len(csvs), os.path.basename(path)))
            continue
        sample_id = os.path.splitext(os.path.basename(path))[0]
        feat = build_features(df, sample_id)
        all_feat_df.append(feat)
        print('[{}/{}] OK  shape={}  {}'.format(
            i + 1, len(csvs), feat.shape, sample_id))

    if not all_feat_df:
        print('>>> 错误：未能生成任何特征数据，请检查输入文件列名')
        raise SystemExit(1)

    full_df  = pd.concat(all_feat_df, ignore_index=True)
    csv_path = os.path.join(OUTPUT_DIR, 'features_v0518.csv')
    full_df.to_csv(csv_path, index=False, encoding='utf-8-sig')

    print('\n' + '-' * 60)
    print('>>> 输出文件 : ' + csv_path)
    print('>>> 数据形状 : {}'.format(full_df.shape))
    print('>>> 列名列表 :')
    for j, col in enumerate(full_df.columns):
        print('      {:02d}. {}'.format(j + 1, col))
    if skipped:
        print('\n>>> 跳过文件 ({} 个):'.format(len(skipped)))
        for p in skipped:
            print('      ' + p)
    print('-' * 60)
    print('Done.')



