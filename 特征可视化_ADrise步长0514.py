# -*- coding: utf-8 -*-
# ADrise 步长扫描 + ADrise_max/std 效果可视化
# 图A: 步长扫描 (5/10/15/30/60步) —— 不同步长的噪声(std) vs 预测力(|r|)
# 图B: ADrise_max / ADrise_std 时序段 + 与面板温度散点
# 图C: 选一个局部热点迁移样本，展示各槽位rise曲线的细节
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

T     = chr(0x6e29) + chr(0x5ea6)
PW    = chr(0x52a0) + chr(0x70ed) + chr(0x529f) + chr(0x7387)
LB    = chr(0x9762) + chr(0x677f) + T
CT    = chr(0x28) + chr(0x4e3b) + chr(0x29) + 'AD7_' + T
RINGS = ['AD' + str(i) + '_' + T for i in range(1, 7)]

INPUT_DIR  = r'F:\温度模型\面板温度实验数据汇总\五月新数据-副本'
OUTPUT_DIR = r'F:\温度模型\面板温度实验数据汇总\特征分析0514'
os.makedirs(OUTPUT_DIR, exist_ok=True)

STEPS = [5, 10, 15, 30, 60]   # 要扫描的步长
AD_COLORS = ['#e74c3c','#e67e22','#f1c40f','#27ae60','#3498db','#9b59b6']


# ── 加载 ─────────────────────────────────────────────────────────────────────
def load_all_csvs():
    files = glob.glob(os.path.join(INPUT_DIR, '**', '*.csv'), recursive=True)
    frames = []
    for fp in sorted(files):
        for enc in ['utf-8-sig', 'utf-8', 'gbk']:
            try:
                df = pd.read_csv(fp, encoding=enc)
                if all(c in df.columns for c in [LB, CT] + RINGS):
                    df['_src'] = os.path.basename(fp)
                    frames.append(df)
                    break
            except Exception:
                continue
    out = pd.concat(frames, ignore_index=True)
    print(f'加载: {len(frames)} 文件, {len(out)} 行')
    return out


# ── 按步长计算 ADrise_max / ADrise_std ────────────────────────────────────────
def compute_rise(df, step):
    """对每一步长计算各槽位差分升温速率，返回 DataFrame 含 rise_max / rise_std / 各ADi_rise"""
    ra = df[RINGS].values
    rise_mat = np.zeros_like(ra)
    for i in range(6):
        s = pd.Series(ra[:, i], index=df.index)
        rise_mat[:, i] = s.diff(step).fillna(0).values

    out = pd.DataFrame(index=df.index)
    for i in range(6):
        out[f'AD{i+1}_rise'] = rise_mat[:, i]
    out['rise_max'] = rise_mat.max(axis=1)
    out['rise_std'] = rise_mat.std(axis=1)
    out[LB]         = df[LB].values
    out['_src']     = df['_src'].values
    return out


# ══════════════════════════════════════════════════════════════════════════════
# 图A：步长扫描  —— rise_max 的 std(噪声) vs |r|(预测力)
# 原理：好的步长应在 噪声/信号 的折中处
#       画成折线图：x轴=步长，y轴左=rise_max的std，y轴右=|r|
#       同时用散点图 std vs |r| 标出各步长的位置（信噪比Pareto图）
# ══════════════════════════════════════════════════════════════════════════════
def fig_A_step_scan(df):
    print('\n── 步长扫描 ──')
    stats = []
    for step in STEPS:
        feat = compute_rise(df, step)
        y    = feat[LB].values
        for col, label in [('rise_max', 'ADrise_max'), ('rise_std', 'ADrise_std')]:
            x    = feat[col].values
            mask = np.isfinite(x) & np.isfinite(y)
            r, _ = pearsonr(x[mask], y[mask])
            std  = feat[col].std()
            snr  = abs(r) / (std + 1e-9)   # 信噪比代理
            stats.append({'step': step, 'feat': label, 'std': std, 'r': abs(r), 'snr': snr})
            print(f'  step={step:2d}  {label:14s}  std={std:.3f}°C  |r|={abs(r):.4f}  SNR={snr:.5f}')

    df_s = pd.DataFrame(stats)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # 左图：std vs 步长
    ax = axes[0]
    for feat_name, color in [('ADrise_max','#e74c3c'), ('ADrise_std','#3498db')]:
        sub = df_s[df_s['feat'] == feat_name]
        ax.plot(sub['step'], sub['std'], 'o-', color=color, lw=1.5, ms=7, label=feat_name)
        for _, row in sub.iterrows():
            ax.annotate(f"{row['std']:.2f}", (row['step'], row['std']),
                        textcoords='offset points', xytext=(0, 6), fontsize=7, ha='center')
    ax.set_xlabel('差分步长（步=秒）'); ax.set_ylabel('std（噪声大小）')
    ax.set_title('步长 vs 噪声(std)\n越小越平滑', fontsize=9, fontweight='bold')
    ax.legend(); ax.grid(True, alpha=0.3); ax.set_xticks(STEPS)

    # 中图：|r| vs 步长
    ax = axes[1]
    for feat_name, color in [('ADrise_max','#e74c3c'), ('ADrise_std','#3498db')]:
        sub = df_s[df_s['feat'] == feat_name]
        ax.plot(sub['step'], sub['r'], 'o-', color=color, lw=1.5, ms=7, label=feat_name)
        for _, row in sub.iterrows():
            ax.annotate(f"{row['r']:.4f}", (row['step'], row['r']),
                        textcoords='offset points', xytext=(0, 6), fontsize=7, ha='center')
    ax.set_xlabel('差分步长（步=秒）'); ax.set_ylabel('|Pearson r|（预测力）')
    ax.set_title('步长 vs 预测力(|r|)\n越大越好', fontsize=9, fontweight='bold')
    ax.legend(); ax.grid(True, alpha=0.3); ax.set_xticks(STEPS)

    # 右图：Pareto图 —— std vs |r|，好的步长在右下角
    ax = axes[2]
    markers = {5:'o', 10:'s', 15:'^', 30:'D', 60:'*'}
    for feat_name, color in [('ADrise_max','#e74c3c'), ('ADrise_std','#3498db')]:
        sub = df_s[df_s['feat'] == feat_name]
        for _, row in sub.iterrows():
            ax.scatter(row['std'], row['r'], marker=markers[int(row['step'])],
                       color=color, s=80, zorder=5)
            ax.annotate(f"step={int(row['step'])}",
                        (row['std'], row['r']),
                        textcoords='offset points', xytext=(4, 2), fontsize=7)
    # 画参考箭头
    ax.annotate('', xy=(df_s['std'].min()*0.85, df_s['r'].max()*1.05),
                xytext=(df_s['std'].max()*0.95, df_s['r'].min()*0.85),
                arrowprops=dict(arrowstyle='->', color='gray', lw=1))
    ax.text(df_s['std'].min()*0.88, df_s['r'].max()*1.02, '最优方向\n(低噪声+高预测力)',
            fontsize=7, color='gray')
    # 图例
    from matplotlib.lines import Line2D
    legend_els = [Line2D([0],[0],marker=m,color='gray',ms=7,ls='',label=f'step={s}')
                  for s, m in markers.items()]
    legend_els += [Line2D([0],[0],color=c,lw=2,label=n)
                   for n,c in [('ADrise_max','#e74c3c'),('ADrise_std','#3498db')]]
    ax.legend(handles=legend_els, fontsize=7, ncol=2)
    ax.set_xlabel('std（噪声，越小越好）'); ax.set_ylabel('|r|（预测力，越大越好）')
    ax.set_title('信噪比 Pareto 图\n右下角=低噪声高预测力=最优', fontsize=9, fontweight='bold')
    ax.grid(True, alpha=0.3)

    fig.suptitle('图A: ADrise 不同差分步长的噪声 vs 预测力扫描\n'
                 '步长越大噪声越大但信号越强，最优步长在折中处',
                 fontsize=11, fontweight='bold')
    fig.tight_layout()
    p = os.path.join(OUTPUT_DIR, 'figA_ADrise_step_scan.png')
    fig.savefig(p, dpi=130, bbox_inches='tight')
    plt.close(fig)
    print(f'figA saved: {p}')
    return df_s


# ══════════════════════════════════════════════════════════════════════════════
# 图B：ADrise_max / ADrise_std 时序 + 与面板温度散点
# 用步长15（先跑，之后可根据figA结果调整）
# ══════════════════════════════════════════════════════════════════════════════
def fig_B_rise_vs_panel(df, step=15):
    feat = compute_rise(df, step)
    srcs = feat['_src'].unique()[:3]

    fig, axes = plt.subplots(2, len(srcs) + 1, figsize=(5*(len(srcs)+1), 10))

    for ci, src in enumerate(srcs):
        mask_src = feat['_src'] == src
        fs = feat[mask_src].reset_index(drop=True)
        ds = df[df['_src'] == src].reset_index(drop=True)
        n  = len(fs)
        mid = n // 2
        s, e = max(0, mid - 150), min(n, mid + 150)
        t = np.arange(s, e)

        # 上行：时序
        ax = axes[0, ci]
        ax2 = ax.twinx()
        ax.plot(t, fs['rise_max'].iloc[s:e].values, color='#e74c3c', lw=1.2, label='ADrise_max')
        ax.plot(t, fs['rise_std'].iloc[s:e].values, color='#3498db', lw=1.0, ls='--', label='ADrise_std')
        ax.axhline(0, color='k', lw=0.5, ls=':')
        ax2.plot(t, ds[LB].iloc[s:e].values, color='gray', lw=1.5, alpha=0.6, label='面板温度')
        ax.set_title(f'{src[:25]}\n时序（step={step}）', fontsize=7)
        ax.set_xlabel('时间步'); ax.set_ylabel('°C/步')
        ax2.set_ylabel('面板温度°C', color='gray')
        ax.legend(fontsize=7, loc='upper left'); ax2.legend(fontsize=7, loc='upper right')
        ax.grid(True, alpha=0.3)

        # 下行：各ADi_rise时序（展示哪个槽位升温最快）
        ax = axes[1, ci]
        for i in range(6):
            ax.plot(t, fs[f'AD{i+1}_rise'].iloc[s:e].values,
                    color=AD_COLORS[i], lw=0.9, alpha=0.85, label=f'AD{i+1}')
        ax.axhline(0, color='k', lw=0.5, ls=':')
        ax.set_title(f'各槽位升温速率（step={step}）\n→ 红线突出=热点在该槽位快速形成', fontsize=7)
        ax.set_xlabel('时间步'); ax.set_ylabel('°C/步')
        ax.legend(fontsize=6, ncol=2); ax.grid(True, alpha=0.3)

    # 最右列：散点图 rise_max / rise_std vs 面板温度
    samp = feat.sample(min(8000, len(feat)), random_state=42)
    y    = samp[LB].values

    for row_i, (col, color, label) in enumerate([
            ('rise_max', '#e74c3c', 'ADrise_max'),
            ('rise_std', '#3498db', 'ADrise_std')]):
        ax = axes[row_i, len(srcs)]
        x    = samp[col].values
        valid = np.isfinite(x) & np.isfinite(y)
        p1, p99 = np.percentile(x[valid], 1), np.percentile(x[valid], 99)
        mask2 = valid & (x >= p1) & (x <= p99)
        ax.scatter(x[mask2][::4], y[mask2][::4], s=1, alpha=0.2, color=color)
        r, _ = pearsonr(x[valid], y[valid])
        # 分高低温段
        segs = [(0,150,'<150°C'),(150,300,'150~300°C'),(300,999,'>300°C')]
        info = f'全局 r={r:.4f}\n'
        for lo, hi, lbl in segs:
            seg = valid & (y >= lo) & (y < hi)
            if seg.sum() > 20:
                rs, _ = pearsonr(x[seg], y[seg])
                info += f'{lbl}: r={rs:.4f}\n'
        ax.text(0.97, 0.03, info.strip(), transform=ax.transAxes,
                ha='right', va='bottom', fontsize=8,
                bbox=dict(fc='lightyellow', alpha=0.85))
        ax.set_title(f'{label}（step={step}）\nvs 面板温度散点', fontsize=8, fontweight='bold')
        ax.set_xlabel(f'{label} (°C/步)'); ax.set_ylabel('面板温度 °C')
        ax.grid(True, alpha=0.3)

    fig.suptitle(f'图B: ADrise_max / ADrise_std 时序与预测力（差分步长={step}步）\n'
                 'ADrise_max = 6个槽位升温速率中的最大值  ADrise_std = 速率离散度',
                 fontsize=11, fontweight='bold')
    fig.tight_layout()
    p = os.path.join(OUTPUT_DIR, f'figB_ADrise_max_std_step{step}.png')
    fig.savefig(p, dpi=130, bbox_inches='tight')
    plt.close(fig)
    print(f'figB saved: {p}')


# ══════════════════════════════════════════════════════════════════════════════
# 图C：局部热点迁移细节
# 找 rise_max 最大的样本，画一段窗口：
#   各槽位原始温度 + 各槽位升温速率 + rise_max高亮
# ══════════════════════════════════════════════════════════════════════════════
def fig_C_migration_detail(df, step=15):
    feat = compute_rise(df, step)
    # 找 rise_max 绝对峰值最大的样本
    peak_by_src = feat.groupby('_src')['rise_max'].max().sort_values(ascending=False)
    top_src     = peak_by_src.index[0]
    mask_src    = feat['_src'] == top_src
    fs = feat[mask_src].reset_index(drop=True)
    ds = df[df['_src'] == top_src].reset_index(drop=True)

    # 找最大升温时刻，取前后窗口
    peak_idx = int(fs['rise_max'].idxmax())
    s = max(0, peak_idx - 80)
    e = min(len(fs), peak_idx + 120)
    t = np.arange(s, e)

    fig, axes = plt.subplots(3, 1, figsize=(14, 14), sharex=True)

    # 子图1：各槽位原始温度 + 面板温度
    ax = axes[0]
    for i in range(6):
        ax.plot(t, ds[RINGS[i]].iloc[s:e].values, color=AD_COLORS[i], lw=1.3, label=f'AD{i+1}')
    ax.plot(t, ds[CT].iloc[s:e].values, 'k--', lw=1.5, label='AD7(中心)')
    ax.plot(t, ds[LB].iloc[s:e].values, color='black', lw=2.2, label='面板温度')
    ax.axvline(peak_idx, color='red', ls=':', lw=2, label=f'rise_max峰值(t={peak_idx})')
    ax.legend(fontsize=7, ncol=4); ax.grid(True, alpha=0.3)
    ax.set_ylabel('温度 °C')
    ax.set_title(f'① 各传感器原始温度\n样本: {top_src}', fontsize=9, fontweight='bold')

    # 子图2：各槽位升温速率
    ax = axes[1]
    for i in range(6):
        vals = fs[f'AD{i+1}_rise'].iloc[s:e].values
        ax.plot(t, vals, color=AD_COLORS[i], lw=1.2, alpha=0.9, label=f'AD{i+1}_rise{step}')
    ax.axhline(0, color='k', lw=0.6, ls='--')
    ax.axvline(peak_idx, color='red', ls=':', lw=2)
    ax.legend(fontsize=7, ncol=3); ax.grid(True, alpha=0.3)
    ax.set_ylabel('升温速率 °C/步')
    ax.set_title(f'② 各槽位{step}步升温速率\n→ 某槽位突然飙升=局部热点迁移到该槽位', fontsize=9, fontweight='bold')

    # 子图3：ADrise_max + 面板温度（双轴）
    ax = axes[2]
    ax2 = ax.twinx()
    ax.fill_between(t, 0, fs['rise_max'].iloc[s:e].values,
                    alpha=0.35, color='#e74c3c', label='ADrise_max')
    ax.plot(t, fs['rise_max'].iloc[s:e].values, color='#e74c3c', lw=1.5)
    ax.plot(t, fs['rise_std'].iloc[s:e].values, color='#3498db', lw=1.2, ls='--', label='ADrise_std')
    ax.axhline(0, color='k', lw=0.6, ls='--')
    ax.axvline(peak_idx, color='red', ls=':', lw=2)
    ax2.plot(t, ds[LB].iloc[s:e].values, color='gray', lw=2, alpha=0.7, label='面板温度')
    ax.set_xlabel('时间步')
    ax.set_ylabel('速率 °C/步'); ax2.set_ylabel('面板温度 °C', color='gray')
    ax.legend(fontsize=8, loc='upper left'); ax2.legend(fontsize=8, loc='upper right')
    ax.grid(True, alpha=0.3)
    ax.set_title('③ ADrise_max / ADrise_std 聚合特征\n→ 只要任意槽位快速升温，rise_max就会响应', fontsize=9, fontweight='bold')

    # 在峰值处标注是哪个槽位升温最快
    argmax_at_peak = int(fs[[f'AD{i+1}_rise' for i in range(6)]].iloc[peak_idx].values.argmax())
    axes[1].annotate(f'AD{argmax_at_peak+1}升温最快',
                     xy=(peak_idx, fs[f'AD{argmax_at_peak+1}_rise'].iloc[peak_idx]),
                     xytext=(peak_idx+5, fs['rise_max'].iloc[peak_idx]*1.1),
                     arrowprops=dict(arrowstyle='->', color='red'),
                     fontsize=9, color='red', fontweight='bold')

    fig.suptitle(f'图C: 局部热点迁移事件细节分析\n差分步长={step}步，样本: {top_src[:40]}',
                 fontsize=11, fontweight='bold')
    fig.tight_layout()
    p = os.path.join(OUTPUT_DIR, f'figC_migration_detail_step{step}.png')
    fig.savefig(p, dpi=130, bbox_inches='tight')
    plt.close(fig)
    print(f'figC saved: {p}')


# ── main ─────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    df = load_all_csvs()

    df_stats = fig_A_step_scan(df)

    # 根据figA结果选最优步长，这里先用15步跑figB/figC
    # 用户可以看完figA后自行调整
    best_step = 15
    print(f'\n当前用步长={best_step}跑 figB/figC（可根据figA调整）')
    fig_B_rise_vs_panel(df, step=best_step)
    fig_C_migration_detail(df, step=best_step)

    print('\n全部完成，输出目录:', OUTPUT_DIR)
