# -*- coding: utf-8 -*-
"""
验证数据绘图.py  v2
子图1：AD1~AD7 原始AD值 + 真实面板温度(右轴) + AI预测(右轴)
子图2：功率 & 电流
子图3：传感器热场分布 —— 6路AD的 min/mean/max填充带 + 各路散点（每8帧抽样）
       右轴：ADmax/ring_mean 比值（孤立程度指标）
子图4：AI误差分析 —— (AI预测 - 真实面板温) 随时间变化 + ADstd/mean相对离散度
"""

import os
import re
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

matplotlib.rcParams['font.family'] = 'Microsoft YaHei'
matplotlib.rcParams['axes.unicode_minus'] = False

COL_TICK   = 1
COL_AD1    = 3     # AD1~AD6: 索引 3~8
COL_AD7    = 9
COL_POWER  = 10
COL_CURR   = 11
COL_PANEL  = 21    # 真实面板温度
COL_AIPRED = 52    # AI预测值

DATA_DIR = r'F:\温度模型\0529验证数据'
WARMUP_SEC = 60

RING_COLORS = ['#e41a1c','#377eb8','#4daf4a','#984ea3','#ff7f00','#a65628']
CENTER_COLOR = '#f781bf'
PANEL_COLOR  = '#000000'
AI_COLOR     = '#d62728'
POWER_COLOR  = '#0080ff'

EXPERIMENTS = [
    ('大鼓包摆放盲区实验2_周期1_TEMP.csv', '大鼓包盲区实验2（低功率）'),
    ('大鼓包盲区实验3_周期1_TEMP.csv',      '大鼓包盲区实验3（高温）'),
    ('大鼓包模型正压传感器实验_周期1_TEMP.csv', '大鼓包正压传感器（对照）'),
    ('多鼓包盲区摆放_周期1_TEMP.csv',       '多鼓包盲区摆放'),
    ('大鼓包压在盲区_周期1_TEMP.csv',       '大鼓包压在盲区'),
    ('正常锅盲区摆放_周期1_TEMP.csv',       '正常锅盲区摆放'),
]


def load_csv(path):
    df = pd.read_csv(path, header=0, encoding='gbk',
                     on_bad_lines='skip', low_memory=False)
    df.columns = list(range(len(df.columns)))
    df = df.apply(pd.to_numeric, errors='coerce')
    df.dropna(subset=[COL_TICK], inplace=True)
    df = df[df[COL_TICK] > 0].reset_index(drop=True)
    return df


def plot_one(axes, df, title, warmup=60):
    ax_ad, ax_power, ax_dist, ax_err = axes
    t = df[COL_TICK].values

    # ── 子图1：AD原始值 + 面板温度(右轴) + AI预测(右轴) ──────────────────────
    for i in range(6):
        col = COL_AD1 + i
        vals = df[col].values.astype(float)
        vals[vals <= 0] = np.nan
        ax_ad.plot(t, vals, color=RING_COLORS[i], lw=0.9,
                   alpha=0.75, label=f'AD{i+1}(环)')
    ad7 = df[COL_AD7].values.astype(float)
    ad7[ad7 <= 0] = np.nan
    ax_ad.plot(t, ad7, color=CENTER_COLOR, lw=1.2, ls='--', alpha=0.9,
               label='AD7(中心)')

    ax_r1 = ax_ad.twinx()
    panel = df[COL_PANEL].values.astype(float)
    panel[panel < 0] = np.nan
    ax_r1.plot(t, panel, color=PANEL_COLOR, lw=2.2, label='真实面板温度(℃)')
    ai_csv = df[COL_AIPRED].values.astype(float)
    ai_csv[ai_csv < 0] = np.nan
    ai_csv[t <= 50] = np.nan
    ax_r1.plot(t, ai_csv, color=AI_COLOR, lw=1.6, ls='-.', alpha=0.85,
               label='AI预测(℃)')
    ax_r1.set_ylabel('面板温度 (℃)', fontsize=9)

    ax_ad.axvspan(0, warmup, alpha=0.08, color='gray', label='预热期')
    ax_ad.set_ylabel('原始 AD 值', fontsize=9)
    ax_ad.set_title(title, fontsize=11, fontweight='bold')
    ax_ad.grid(True, lw=0.4, alpha=0.5)
    lines_l, lbl_l = ax_ad.get_legend_handles_labels()
    lines_r, lbl_r = ax_r1.get_legend_handles_labels()
    ax_ad.legend(lines_l + lines_r, lbl_l + lbl_r,
                 fontsize=6.5, ncol=4, loc='upper left', framealpha=0.6)

    # ── 子图2：功率 & 电流 ───────────────────────────────────────────────────
    power = df[COL_POWER].values.astype(float)
    ax_power.fill_between(t, 0, power, color=POWER_COLOR, alpha=0.35, label='功率(W)')
    ax_power.plot(t, power, color=POWER_COLOR, lw=1.0)
    ax_power.set_ylabel('功率 (W)', fontsize=9, color=POWER_COLOR)
    ax_power.tick_params(axis='y', labelcolor=POWER_COLOR)
    ax_c = ax_power.twinx()
    curr = df[COL_CURR].values.astype(float)
    ax_c.plot(t, curr, color='orange', lw=0.9, ls='--', alpha=0.8, label='电流(A)')
    ax_c.set_ylabel('电流 (A)', fontsize=8, color='orange')
    ax_c.tick_params(axis='y', labelcolor='orange')
    ax_power.axvspan(0, warmup, alpha=0.08, color='gray')
    ax_power.grid(True, lw=0.4, alpha=0.5)
    l1, lb1 = ax_power.get_legend_handles_labels()
    l2, lb2 = ax_c.get_legend_handles_labels()
    ax_power.legend(l1 + l2, lb1 + lb2, fontsize=7, loc='upper left', framealpha=0.6)

    # ── 子图3：传感器热场分布 ─────────────────────────────────────────────────
    ad_cols = [COL_AD1 + i for i in range(6)]
    ad_mat = df[ad_cols].values.astype(float)
    ad_mat[ad_mat <= 0] = np.nan

    ad_min  = np.nanmin(ad_mat, axis=1)
    ad_mean = np.nanmean(ad_mat, axis=1)
    ad_max  = np.nanmax(ad_mat, axis=1)
    ad_std  = np.nanstd(ad_mat, axis=1)

    # 第二大值
    ad_2nd = np.full(len(t), np.nan)
    for ri, row in enumerate(ad_mat):
        valid = np.sort(row[~np.isnan(row)])
        if len(valid) >= 2:
            ad_2nd[ri] = valid[-2]

    # 绘制 min~max 填充带、mean 线、max 线
    ax_dist.fill_between(t, ad_min, ad_max, color='#aec7e8', alpha=0.45,
                         label='AD min~max 范围')
    ax_dist.fill_between(t, ad_mean - ad_std, ad_mean + ad_std,
                         color='#1f77b4', alpha=0.30, label='AD mean±std')
    ax_dist.plot(t, ad_mean, color='#1f77b4', lw=1.4, label='ring_mean')
    ax_dist.plot(t, ad_max,  color='#d62728', lw=1.5, label='ADmax')
    ax_dist.plot(t, ad_2nd,  color='#ff9896', lw=1.0, ls='--', label='AD2nd')

    # 每8帧抽样画各路散点，颜色同子图1
    stride = max(1, len(t) // 80)
    for i in range(6):
        col_i = COL_AD1 + i
        vals_i = df[col_i].values.astype(float)
        vals_i[vals_i <= 0] = np.nan
        ax_dist.scatter(t[::stride], vals_i[::stride],
                        color=RING_COLORS[i], s=6, alpha=0.5, zorder=3)

    ax_dist.set_ylabel('原始 AD 值', fontsize=9)
    ax_dist.axvspan(0, warmup, alpha=0.08, color='gray')
    ax_dist.grid(True, lw=0.4, alpha=0.5)

    # 右轴：ADmax/ring_mean 孤立度比值
    ax_r3 = ax_dist.twinx()
    with np.errstate(divide='ignore', invalid='ignore'):
        isolation = np.where(ad_mean > 0, ad_max / ad_mean, np.nan)
    ax_r3.plot(t, isolation, color='purple', lw=1.2, ls=':', alpha=0.85,
               label='ADmax/mean 孤立度')
    ax_r3.axhline(y=1.5, color='purple', lw=0.7, ls='--', alpha=0.5)
    ax_r3.set_ylabel('孤立度 (ADmax/mean)', fontsize=8, color='purple')
    ax_r3.tick_params(axis='y', labelcolor='purple')
    ax_r3.set_ylim(bottom=0.8)

    l3, lb3 = ax_dist.get_legend_handles_labels()
    l4, lb4 = ax_r3.get_legend_handles_labels()
    ax_dist.legend(l3 + l4, lb3 + lb4, fontsize=6.5, ncol=3,
                   loc='upper left', framealpha=0.6)

    # ── 子图4：AI误差 + 相对离散度 ───────────────────────────────────────────
    panel_clean = panel.copy()
    ai_clean    = ai_csv.copy()
    err = np.where(
        ~np.isnan(panel_clean) & ~np.isnan(ai_clean) & (t > 50),
        ai_clean - panel_clean, np.nan)

    ax_err.axhline(0, color='gray', lw=0.8, ls='--')
    ax_err.fill_between(t, 0, err,
                        where=(err > 0), color='#ff7f0e', alpha=0.4,
                        label='AI高估(正误差)')
    ax_err.fill_between(t, 0, err,
                        where=(err < 0), color='#1f77b4', alpha=0.4,
                        label='AI低估(负误差)')
    ax_err.plot(t, err, color='#333333', lw=0.9, alpha=0.7)
    ax_err.set_ylabel('AI误差 (℃)\n(AI - 真实)', fontsize=9)
    ax_err.axvspan(0, warmup, alpha=0.08, color='gray')
    ax_err.grid(True, lw=0.4, alpha=0.5)

    # 右轴：相对离散度 CV = std/mean
    ax_r4 = ax_err.twinx()
    with np.errstate(divide='ignore', invalid='ignore'):
        cv = np.where(ad_mean > 0, ad_std / ad_mean, np.nan)
    ax_r4.plot(t, cv, color='green', lw=1.2, ls=':', alpha=0.8,
               label='CV = std/mean（离散度）')
    ax_r4.set_ylabel('CV = std/mean', fontsize=8, color='green')
    ax_r4.tick_params(axis='y', labelcolor='green')
    ax_r4.set_ylim(bottom=0)

    ax_err.set_xlabel('采样帧 (秒)', fontsize=9)
    l5, lb5 = ax_err.get_legend_handles_labels()
    l6, lb6 = ax_r4.get_legend_handles_labels()
    ax_err.legend(l5 + l6, lb5 + lb6, fontsize=7, ncol=2,
                  loc='upper left', framealpha=0.6)

    for ax in [ax_ad, ax_power, ax_dist, ax_err]:
        ax.set_xlim(left=0)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=10))


def main():
    out_dir = os.path.join(DATA_DIR, 'plots')
    os.makedirs(out_dir, exist_ok=True)

    for exp_idx, (csv_name, title) in enumerate(EXPERIMENTS):
        csv_path = os.path.join(DATA_DIR, csv_name)
        if not os.path.exists(csv_path):
            print(f'  [跳过] {csv_path}')
            continue

        df = load_csv(csv_path)

        fig, axes = plt.subplots(
            4, 1, figsize=(22, 17),
            gridspec_kw={'height_ratios': [3.5, 1.5, 2.5, 2.0]},
        )
        fig.suptitle(f'0529 验证数据  ·  {title}',
                     fontsize=13, fontweight='bold')

        plot_one(axes, df, title, WARMUP_SEC)

        plt.tight_layout(rect=[0, 0, 1, 0.97], h_pad=2.2)
        safe = title.replace('/', '-').replace('\\', '-').replace(':', '')
        out_path = os.path.join(out_dir, f'{exp_idx+1:02d}_{safe}.png')
        plt.savefig(out_path, dpi=140, bbox_inches='tight')
        plt.close(fig)
        print(f'  [OK] {title}  rows={len(df)}')

    print(f'\n全部图片已保存: {out_dir}')


if __name__ == '__main__':
    main()