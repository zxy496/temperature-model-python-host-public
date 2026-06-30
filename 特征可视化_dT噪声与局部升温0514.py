# -*- coding: utf-8 -*-
# 可视化实验：① ADmax_excess_dT10/15/30 噪声对比
#             ② 单传感器局部快速升温现象
#             ③ 新候选特征 ADrise_max / ADrise_std 信息量
# 数据: F:/温度模型/面板温度实验数据汇总/五月新数据-副本
# 输出: F:/温度模型/面板温度实验数据汇总/特征分析0514/

import os, glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
from scipy.stats import pearsonr

rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
rcParams['axes.unicode_minus'] = False

# ── 列名常量 ────────────────────────────────────────────────────────────────────
T     = chr(0x6e29) + chr(0x5ea6)
PW    = chr(0x52a0) + chr(0x70ed) + chr(0x529f) + chr(0x7387)
LB    = chr(0x9762) + chr(0x677f) + T
CT    = chr(0x28) + chr(0x4e3b) + chr(0x29) + 'AD7_' + T
RINGS = ['AD' + str(i) + '_' + T for i in range(1, 7)]

INPUT_DIR  = r'F:\温度模型\面板温度实验数据汇总\五月新数据-副本'
OUTPUT_DIR = r'F:\温度模型\面板温度实验数据汇总\特征分析0514'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── 数据加载 ─────────────────────────────────────────────────────────────────────
def load_all_csvs():
    files = glob.glob(os.path.join(INPUT_DIR, '**', '*.csv'), recursive=True)
    frames = []
    for fp in sorted(files):
        for enc in ['utf-8-sig', 'utf-8', 'gbk']:
            try:
                df = pd.read_csv(fp, encoding=enc)
                need = [LB, CT, PW] + RINGS
                if all(c in df.columns for c in need):
                    df['_src'] = os.path.basename(fp)
                    frames.append(df)
                    break
            except Exception:
                continue
    if not frames:
        raise FileNotFoundError(f'未找到有效CSV: {INPUT_DIR}')
    out = pd.concat(frames, ignore_index=True)
    print(f'加载完成: {len(frames)} 个文件, {len(out)} 行')
    return out


# ── 特征计算 ──────────────────────────────────────────────────────────────────────
def compute_features(df):
    ra          = df[RINGS].values
    ring_mean   = ra.mean(axis=1)
    ring_median = np.median(ra, axis=1)
    ad_max      = ra.max(axis=1)

    feat = pd.DataFrame(index=df.index)
    feat['ring_mean']    = ring_mean
    feat['ring_median']  = ring_median
    feat['ADmax']        = ad_max
    feat['Center_Ring']  = df[CT].values - ring_mean
    feat['ADmax_excess'] = ad_max - ring_median
    feat[LB]             = df[LB].values

    # ADmax_excess 三种步长的差分
    ae = pd.Series(feat['ADmax_excess'].values, index=df.index)
    feat['dT10'] = ae.diff(10).fillna(0)
    feat['dT15'] = ae.diff(15).fillna(0)
    feat['dT30'] = ae.diff(30).fillna(0)

    # 各传感器15步升温速率
    rise_cols = []
    for i, col in enumerate(RINGS):
        name = f'AD{i+1}_rise15'
        feat[name] = pd.Series(ra[:, i], index=df.index).diff(15).fillna(0)
        rise_cols.append(name)
    feat['ADrise_max']    = feat[rise_cols].max(axis=1)
    feat['ADrise_std']    = feat[rise_cols].std(axis=1)
    # 升温最快的槽位编号(0~5)
    feat['ADrise_argmax'] = feat[rise_cols].values.argmax(axis=1)

    feat['_src'] = df['_src'].values
    return feat


# ══════════════════════════════════════════════════════════════════════════════
# 图1：ADmax_excess_dT10 / dT15 / dT30 噪声对比
#   方法：取所有样本拼接后，画三列的时序段（随机选3个文件各200步）
#         + 画三列各自与面板温度的散点图 + Pearson r
# ══════════════════════════════════════════════════════════════════════════════
def fig1_dt_noise_compare(feat):
    srcs = feat['_src'].unique()
    chosen = srcs[:min(3, len(srcs))]

    fig, axes = plt.subplots(3, 4, figsize=(20, 12))
    dt_cols   = ['dT10', 'dT15', 'dT30']
    dt_labels = ['dT10 (10步=10秒)', 'dT15 (15步=15秒)', 'dT30 (30步=30秒)']
    colors    = ['#e74c3c', '#2980b9', '#27ae60']

    for row, (dcol, dlbl, col) in enumerate(zip(dt_cols, dt_labels, colors)):
        # 左三列：每个文件取200步时序
        for ci, src in enumerate(chosen):
            seg = feat[feat['_src'] == src].reset_index(drop=True)
            mid = len(seg) // 2
            s, e = mid, min(mid + 200, len(seg))
            ax = axes[row, ci]
            ax.plot(seg[dcol].iloc[s:e].values, color=col, lw=0.8, alpha=0.85)
            ax.axhline(0, color='k', lw=0.5, ls='--')
            ax.set_title(f'{src[:20]}\n{dlbl}', fontsize=7)
            ax.set_xlabel('时间步'); ax.set_ylabel('°C/步')
            # 在图上标注std
            ax.text(0.97, 0.95, f'std={seg[dcol].std():.2f}°C',
                    transform=ax.transAxes, ha='right', va='top', fontsize=8,
                    bbox=dict(fc='white', alpha=0.7))

        # 最右列：与面板温度的散点图
        ax = axes[row, 3]
        samp = feat.sample(min(5000, len(feat)), random_state=42)
        mask = samp[dcol].abs() < samp[dcol].abs().quantile(0.99)  # 去极端值
        x = samp.loc[mask, dcol].values
        y = samp.loc[mask, LB].values
        valid = np.isfinite(x) & np.isfinite(y)
        ax.scatter(x[valid][::5], y[valid][::5], s=1, alpha=0.2, color=col)
        r, _ = pearsonr(x[valid], y[valid])
        ax.set_title(f'{dlbl}\n与面板温度 Pearson r={r:.3f}', fontsize=8)
        ax.set_xlabel(dcol); ax.set_ylabel('面板温度 °C')

    fig.suptitle('图1: ADmax_excess 三种差分步长的噪声与预测力对比\n'
                 '时序越平滑=噪声越小；散点越线性+|r|越大=预测力越强', fontsize=11, fontweight='bold')
    fig.tight_layout()
    path = os.path.join(OUTPUT_DIR, 'fig1_dT_noise_compare.png')
    fig.savefig(path, dpi=130, bbox_inches='tight')
    plt.close(fig)
    print(f'fig1 saved: {path}')

    # 打印各步长 std 和 Pearson r 汇总
    print('\n── dT 步长对比汇总 ──')
    for dcol in dt_cols:
        vals = feat[dcol].values
        y    = feat[LB].values
        mask = np.isfinite(vals) & np.isfinite(y)
        r, _ = pearsonr(vals[mask], y[mask])
        print(f'  {dcol}: std={feat[dcol].std():.3f}°C  |r|={abs(r):.4f}')


# ══════════════════════════════════════════════════════════════════════════════
# 图2：局部热点迁移现象可视化
#   找出 ADrise_argmax 发生明显跳变的片段（局部热点换位事件）
#   画出：各 ADi 原始温度曲线 + 升温速率 + 面板温度
# ══════════════════════════════════════════════════════════════════════════════
def fig2_local_rise_event(df, feat):
    # 找 ADrise_max 最大的前3个文件
    rise_by_src = feat.groupby('_src')['ADrise_max'].max().sort_values(ascending=False)
    top_srcs = rise_by_src.index[:3].tolist()

    fig, axes = plt.subplots(len(top_srcs), 3, figsize=(20, 5 * len(top_srcs)))
    ad_colors = ['#e74c3c','#e67e22','#f1c40f','#2ecc71','#3498db','#9b59b6']

    for row, src in enumerate(top_srcs):
        mask_src = feat['_src'] == src
        f_sub    = feat[mask_src].reset_index(drop=True)
        d_sub    = df[df['_src'] == src].reset_index(drop=True)

        # 找 ADrise_max 最大的位置作为事件中心
        peak_idx = int(f_sub['ADrise_max'].idxmax())
        s = max(0, peak_idx - 60)
        e = min(len(f_sub), peak_idx + 120)
        t = np.arange(s, e)

        # 子图A：各ADi原始温度
        ax0 = axes[row, 0]
        for i, col in enumerate(RINGS):
            ax0.plot(t, d_sub[col].iloc[s:e].values, color=ad_colors[i], lw=1.2, label=f'AD{i+1}')
        ax0.plot(t, d_sub[CT].iloc[s:e].values, 'k--', lw=1.5, label='AD7(中心)')
        ax0.plot(t, d_sub[LB].iloc[s:e].values, 'k-', lw=2, label='面板温度')
        ax0.axvline(peak_idx, color='red', ls=':', lw=1.5, label='升温峰值')
        ax0.legend(fontsize=6, ncol=2); ax0.grid(True, alpha=0.3)
        ax0.set_title(f'{src}\nA: 原始温度曲线（事件窗口）', fontsize=8)
        ax0.set_xlabel('时间步'); ax0.set_ylabel('°C')

        # 子图B：各ADi_rise15（升温速率）
        ax1 = axes[row, 1]
        for i in range(6):
            ax1.plot(t, f_sub[f'AD{i+1}_rise15'].iloc[s:e].values,
                     color=ad_colors[i], lw=1.0, label=f'AD{i+1}_rise15')
        ax1.axhline(0, color='k', lw=0.5, ls='--')
        ax1.axvline(peak_idx, color='red', ls=':', lw=1.5)
        ax1.legend(fontsize=6, ncol=2); ax1.grid(True, alpha=0.3)
        ax1.set_title('B: 各槽位15步升温速率\n→ 局部热点迁移时，某一 ADi 速率突出上升', fontsize=8)
        ax1.set_xlabel('时间步'); ax1.set_ylabel('°C/15步')

        # 子图C：ADrise_max、ADrise_std 与面板温度
        ax2 = axes[row, 2]
        ax2.plot(t, f_sub['ADrise_max'].iloc[s:e].values, color='#e74c3c', lw=1.2, label='ADrise_max')
        ax2.plot(t, f_sub['ADrise_std'].iloc[s:e].values, color='#3498db', lw=1.2, label='ADrise_std')
        ax2_r = ax2.twinx()
        ax2_r.plot(t, f_sub[LB].iloc[s:e].values, 'k-', lw=1.5, alpha=0.5, label='面板温度')
        ax2.axvline(peak_idx, color='red', ls=':', lw=1.5)
        ax2.legend(fontsize=7, loc='upper left'); ax2_r.legend(fontsize=7, loc='upper right')
        ax2.grid(True, alpha=0.3)
        ax2.set_title('C: ADrise_max / ADrise_std 聚合特征\n→ 捕捉"任意槽位最快升温速率"', fontsize=8)
        ax2.set_xlabel('时间步'); ax2.set_ylabel('°C/15步'); ax2_r.set_ylabel('面板温度 °C')

    fig.suptitle('图2: 局部热点迁移事件\n'
                 'ADi_rise15 = 各槽位15步差分升温速率  ADrise_max = 最快槽位速率  ADrise_std = 速率离散度',
                 fontsize=11, fontweight='bold')
    fig.tight_layout()
    path = os.path.join(OUTPUT_DIR, 'fig2_local_rise_event.png')
    fig.savefig(path, dpi=130, bbox_inches='tight')
    plt.close(fig)
    print(f'fig2 saved: {path}')


# ══════════════════════════════════════════════════════════════════════════════
# 图3：新候选特征信息量评估
#   对比：ADmax_excess_dT15（旧方案）vs ADrise_max（新方案）vs ADrise_std
#   方法：与面板温度的散点图 + Pearson r + 分温度段的 r
# ══════════════════════════════════════════════════════════════════════════════
def fig3_new_feature_candidates(feat):
    candidates = {
        'ADmax_excess_dT15\n（旧：最热点热量的变化速率）': 'dT15',
        'ADrise_max\n（新：最快升温槽位的速率）':          'ADrise_max',
        'ADrise_std\n（新：升温速率的离散程度）':          'ADrise_std',
    }
    y_all = feat[LB].values
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    for ax, (title, col) in zip(axes, candidates.items()):
        x = feat[col].values
        valid = np.isfinite(x) & np.isfinite(y_all)
        xv, yv = x[valid], y_all[valid]

        # 去掉1%极端值后散点
        p1, p99 = np.percentile(xv, 1), np.percentile(xv, 99)
        mask2 = (xv >= p1) & (xv <= p99)
        ax.scatter(xv[mask2][::8], yv[mask2][::8], s=1, alpha=0.15, color='#2980b9')

        r_all, _ = pearsonr(xv, yv)
        # 分温度段
        r_by_seg = {}
        for lo, hi, lbl in [(0, 150, '<150°C'), (150, 300, '150~300°C'), (300, 999, '>300°C')]:
            seg = (yv >= lo) & (yv < hi)
            if seg.sum() > 20:
                r_seg, _ = pearsonr(xv[seg], yv[seg])
                r_by_seg[lbl] = r_seg

        info = f'全局 r={r_all:.3f}\n' + '\n'.join(f'{k}: r={v:.3f}' for k, v in r_by_seg.items())
        ax.text(0.97, 0.03, info, transform=ax.transAxes, ha='right', va='bottom',
                fontsize=9, bbox=dict(fc='lightyellow', alpha=0.85))
        ax.set_title(title, fontsize=9, fontweight='bold')
        ax.set_xlabel(col, fontsize=8); ax.set_ylabel('面板温度 °C', fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.suptitle('图3: 新候选特征信息量对比\n'
                 '散点越聚拢/|r|越大=预测力越强；分温度段的r反映在不同工况下是否稳定有效',
                 fontsize=11, fontweight='bold')
    fig.tight_layout()
    path = os.path.join(OUTPUT_DIR, 'fig3_new_feature_candidates.png')
    fig.savefig(path, dpi=130, bbox_inches='tight')
    plt.close(fig)
    print(f'fig3 saved: {path}')


# ══════════════════════════════════════════════════════════════════════════════
# main
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    df   = load_all_csvs()
    feat = compute_features(df)

    fig1_dt_noise_compare(feat)
    fig2_local_rise_event(df, feat)
    fig3_new_feature_candidates(feat)

    print('\n全部完成，输出目录:', OUTPUT_DIR)

