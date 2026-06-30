# -*- coding: utf-8 -*-
"""
样本统计指标分析脚本 v4（对齐 features_v0525 10维特征方案）
功能：从 features_v0525.csv 直接计算每个样本的统计量，
      生成多维度统计图表（PNG）+ 统计指标表格（CSV）+ 每样本独立状态图
指标：
  基础: t_min / t_max / t_mean / t_std / span / n_rows / hi_rows / hi_ratio
  新增: rise_rate（整体升温速率 °C/行）/ plateau_ratio（稳定段占比%）
        / power_cv（功率变异系数%）+ 各特征列 per-sample mean
  分类: 摆放方式 / 高温占比等级 / 是否鼓包 / 多状态拼接
输出：
  sample_stats.csv              —— 完整统计指标表
  fig1_tmax_overview.png        —— t_max / span / hi_ratio 总览（2×3）
  fig2_placement_hightemp.png   —— 摆放方式 × 高温占比热力图 + 箱线图
  fig3_monthly.png              —— 月份 × 摆放方式 + 各月高温占比均值
  fig4_sample_table_p*.png      —— 样本详情表（按高温占比排序）
  fig5_feature_dist.png         —— 关键特征均值 vs t_max 散点图
  per_sample/fig_*.png          —— 每个样本独立 2×2 状态图
  report_interactive.html       —— Plotly 交互报告（需 plotly）
使用：python "2.样本可视化脚本.py"
"""

import os
import re
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
warnings.filterwarnings('ignore')

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

# ================================================================
# 路径配置
# ================================================================
FEATURE_CSV = r'F:\温度模型\面板温度实验数据汇总\5月数据汇总\特征0525\features_v0525.csv'
OUTPUT_DIR  = r'F:\温度模型\python上位机代码\样本统计可视化输出'

# 高温阈值（与 val_high_temp_mae 对齐）
HIGH_TEMP_THRESH = 200.0

# 特征列（10维，与 features_v0525 特征方案同步）
FEATURE_COLS = [
    'ring_mean', 'ADmax', 'ADmax_ADmin', 'Center_Ring',
    'Power', 'PW_EMA120',
    'ADrise_max_30', 'ADrise_range_30',
    'ADmin_Rise', 'Center_minus_ADmin',
]

# 稳定段判断阈值：|逐行温度变化| < PLATEAU_DELTA 视为稳定
PLATEAU_DELTA = 2.0

# 摆放方式解析规则（顺序敏感，先匹配先得）
PLACEMENT_RULES = [
    (r'切锅|中途转锅', '切锅'),
    (r'偏锅|占偏',     '偏锅'),
    (r'鼓包',          '鼓包'),
    (r'急升急降',      '急升急降'),
    (r'状态1_状态2',   '多状态'),
]

# 高温占比等级
HI_RATIO_BINS   = [0, 1, 20, 50, 80, 101]
HI_RATIO_LABELS = ['无高温(0%)', '极少(<20%)', '中等(20-50%)', '偏高(50-80%)', '高温为主(>80%)']

# t_max 分组
TMAX_BINS   = [0, 100, 150, 200, 250, 300, 400, 700]
TMAX_LABELS = ['<100', '100-150', '150-200', '200-250', '250-300', '300-400', '>400']

# 调色板
CAT_COLORS = ['#4e91d2', '#5cb85c', '#f0ad4e', '#d9534f', '#9b59b6', '#1abc9c']
MONO_BLUE  = '#3a7ebf'


# ================================================================
# 数据加载与统计量计算
# ================================================================
def parse_placement(sid):
    sid = str(sid)
    for pat, label in PLACEMENT_RULES:
        if re.search(pat, sid):
            return label
    return '正常'


def parse_extras(sid):
    sid = str(sid)
    m = re.search(r'日期(\d{1,2})-\d', sid)
    return {
        'has_bulge':   bool(re.search(r'鼓包',         sid)),
        'is_cut':      bool(re.search(r'切锅|中途转锅', sid)),
        'multi_state': bool(re.search(r'状态1_状态2',   sid)),
        'month':       int(m.group(1)) if m else None,
    }


def compute_extra_stats(grp_df, target_col='面板温度'):
    """计算每个样本的扩展统计指标（在 groupby.apply 中调用）。
    rise_rate     : 用一次多项式拟合时序，斜率即平均升温速率（°C/行）
    plateau_ratio : |逐行ΔT| < PLATEAU_DELTA 的行比例（%），反映稳定段比例
    power_cv      : 功率变异系数 std/mean×100（%），反映功率波动程度
    """
    temps = grp_df[target_col].values
    n = len(temps)

    # 整体升温速率（线性拟合斜率）
    rise_rate = float(np.polyfit(np.arange(n), temps, 1)[0]) if n >= 2 else 0.0

    # 稳定段占比
    if n >= 2:
        delta = np.abs(np.diff(temps))
        plateau_ratio = float(np.sum(delta < PLATEAU_DELTA) / (n - 1) * 100)
    else:
        plateau_ratio = 0.0

    # 功率变异系数
    if 'Power' in grp_df.columns:
        pw = grp_df['Power'].values
        pw_mean = pw.mean()
        power_cv = float(pw.std() / pw_mean * 100) if pw_mean > 1e-6 else 0.0
    else:
        power_cv = np.nan

    return pd.Series({
        'rise_rate':     round(rise_rate, 4),
        'plateau_ratio': round(plateau_ratio, 1),
        'power_cv':      round(power_cv, 1),
    })


def load_and_compute(csv_path):
    """加载特征 CSV，按 Sample_ID 聚合，输出每样本统计 DataFrame。"""
    print(f'  加载数据: {csv_path}')
    df_raw = pd.read_csv(csv_path, encoding='utf-8-sig')
    df_raw.columns = [c.replace('\ufeff', '').strip() for c in df_raw.columns]
    df_raw = df_raw.replace([np.inf, -np.inf], np.nan).dropna()

    target_col = '面板温度'
    id_col     = 'Sample_ID'

    # ---- 温度统计 ----
    gp = df_raw.groupby(id_col)[target_col]
    stats = gp.agg(['min', 'max', 'mean', 'std', 'count']).rename(columns={
        'min': 't_min', 'max': 't_max', 'mean': 't_mean',
        'std': 't_std',  'count': 'n_rows',
    })
    stats['span']  = (stats['t_max'] - stats['t_min']).round(2)
    stats['t_std'] = stats['t_std'].round(2)

    # ---- 高温序列统计 ----
    hi = df_raw[df_raw[target_col] > HIGH_TEMP_THRESH].groupby(id_col).size().rename('hi_rows')
    stats = stats.join(hi, how='left').fillna({'hi_rows': 0})
    stats['hi_rows']  = stats['hi_rows'].astype(int)
    stats['hi_ratio'] = (stats['hi_rows'] / stats['n_rows'] * 100).round(1)

    # ---- 扩展统计指标（rise_rate / plateau_ratio / power_cv）----
    print('  计算扩展统计指标（rise_rate / plateau_ratio / power_cv）...')
    extra = df_raw.groupby(id_col, group_keys=False).apply(
        lambda g: compute_extra_stats(g, target_col)
    )
    stats = stats.join(extra, how='left')

    # ---- 特征均值（per-sample mean）----
    feat_cols_present = [c for c in FEATURE_COLS if c in df_raw.columns]
    feat_mean = df_raw.groupby(id_col)[feat_cols_present].mean().round(3)
    feat_mean.columns = [f'{c}_mean' for c in feat_mean.columns]
    stats = stats.join(feat_mean, how='left')

    # ---- Power max / std ----
    if 'Power' in df_raw.columns:
        pw_extra = df_raw.groupby(id_col)['Power'].agg(['max', 'std']).rename(
            columns={'max': 'Power_max', 'std': 'Power_std'})
        stats = stats.join(pw_extra, how='left')

    # ---- 样本属性解析 ----
    stats = stats.reset_index()
    stats['placement'] = stats[id_col].apply(parse_placement)
    extras = stats[id_col].apply(parse_extras).apply(pd.Series)
    stats  = pd.concat([stats, extras], axis=1)

    # ---- 高温占比等级 ----
    stats['hi_ratio_cat'] = pd.cut(
        stats['hi_ratio'], bins=HI_RATIO_BINS, labels=HI_RATIO_LABELS, right=False
    )

    # ---- t_max 分组 ----
    stats['tmax_bin'] = pd.cut(
        stats['t_max'], bins=TMAX_BINS, labels=TMAX_LABELS, right=False
    )

    stats = stats.sort_values('t_max').reset_index(drop=True)
    print(f'  共 {len(stats)} 个样本，{len(df_raw)} 行序列数据')
    return stats, df_raw


# ================================================================
# 图表工具
# ================================================================
def set_cjk():
    import matplotlib.font_manager as fm
    cands = ['SimHei', 'Microsoft YaHei', 'WenQuanYi Micro Hei', 'Noto Sans CJK SC', 'STHeiti']
    avail = [f.name for f in fm.fontManager.ttflist]
    for f in cands:
        if f in avail:
            plt.rcParams['font.family'] = f
            break
    plt.rcParams['axes.unicode_minus'] = False


def _save(fig, out_dir, fname, dpi=150):
    p = os.path.join(out_dir, fname)
    fig.savefig(p, dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'  已保存: {p}')


# ================================================================
# fig1: t_max / span / hi_ratio 总览（2×3）
# ================================================================
def fig1_tmax_overview(df, out_dir):
    set_cjk()
    fig, axes = plt.subplots(2, 3, figsize=(21, 12))
    fig.suptitle('样本温度指标总览', fontsize=16, fontweight='bold')

    # (a) t_max 直方图
    ax = axes[0, 0]
    ax.hist(df['t_max'], bins=30, color=MONO_BLUE, edgecolor='white', alpha=0.85)
    ax.axvline(HIGH_TEMP_THRESH, color='#e74c3c', ls='--', lw=1.8,
               label=f'高温阈值 {HIGH_TEMP_THRESH}°C')
    ax.axvline(500, color='#888', ls=':', lw=1.4, label='t_max=500 (DELETE)')
    ax.set_title('(a) t_max 分布（直方图）', fontweight='bold')
    ax.set_xlabel('t_max (°C)'); ax.set_ylabel('样本数')
    ax.legend(fontsize=9); ax.grid(axis='y', alpha=0.3)

    # (b) span 直方图
    ax = axes[0, 1]
    ax.hist(df['span'], bins=30, color='#e59866', edgecolor='white', alpha=0.85)
    ax.set_title('(b) span = t_max − t_min 分布', fontweight='bold')
    ax.set_xlabel('span (°C)'); ax.set_ylabel('样本数')
    ax.grid(axis='y', alpha=0.3)

    # (c) hi_ratio 直方图
    ax = axes[0, 2]
    ax.hist(df['hi_ratio'], bins=20, color='#82e0aa', edgecolor='white', alpha=0.85)
    ax.axvline(50, color='#e74c3c', ls='--', lw=1.4, label='50%')
    ax.set_title(f'(c) 高温序列占比（panel>{HIGH_TEMP_THRESH}°C）', fontweight='bold')
    ax.set_xlabel('高温占比 (%)'); ax.set_ylabel('样本数')
    ax.legend(fontsize=9); ax.grid(axis='y', alpha=0.3)

    # (d) t_max vs span 散点图（颜色=hi_ratio）
    ax = axes[1, 0]
    sc = ax.scatter(df['t_max'], df['span'], c=df['hi_ratio'], cmap='RdYlGn',
                    s=45, alpha=0.8, edgecolors='white', linewidths=0.4, vmin=0, vmax=100)
    plt.colorbar(sc, ax=ax, label='高温占比 (%)')
    ax.axvline(HIGH_TEMP_THRESH, color='#e74c3c', ls='--', lw=1.4,
               label=f't_max={HIGH_TEMP_THRESH}')
    ax.set_title('(d) t_max vs span（颜色=高温占比）', fontweight='bold')
    ax.set_xlabel('t_max (°C)'); ax.set_ylabel('span (°C)')
    ax.legend(fontsize=9); ax.grid(alpha=0.2)

    # (e) 高温占比等级柱状图
    ax = axes[1, 1]
    cat_counts = df['hi_ratio_cat'].value_counts().reindex(HI_RATIO_LABELS, fill_value=0)
    bars = ax.bar(range(len(HI_RATIO_LABELS)), cat_counts.values,
                  color=CAT_COLORS[:len(HI_RATIO_LABELS)], edgecolor='white', alpha=0.85)
    for b, v in zip(bars, cat_counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.3, str(v),
                ha='center', va='bottom', fontsize=11, fontweight='bold')
    ax.set_xticks(range(len(HI_RATIO_LABELS)))
    ax.set_xticklabels(HI_RATIO_LABELS, fontsize=8, rotation=12)
    ax.set_title('(e) 高温占比等级分布', fontweight='bold')
    ax.set_ylabel('样本数'); ax.grid(axis='y', alpha=0.3)

    # (f) t_max 分组 × 摆放方式叠加柱状图
    ax = axes[1, 2]
    piv = pd.crosstab(df['tmax_bin'], df['placement']).reindex(TMAX_LABELS, fill_value=0)
    pal = ['#5dade2', '#e59866', '#82e0aa', '#f1948a', '#a9cce3', '#d7bde2']
    bot = np.zeros(len(piv))
    for i, col in enumerate(piv.columns):
        ax.bar(range(len(TMAX_LABELS)), piv[col].values, bottom=bot,
               label=col, color=pal[i % len(pal)], edgecolor='white', linewidth=0.5)
        bot += piv[col].values
    ax.set_xticks(range(len(TMAX_LABELS)))
    ax.set_xticklabels(TMAX_LABELS, fontsize=9)
    ax.set_title('(f) t_max 分组 × 摆放方式', fontweight='bold')
    ax.set_xlabel('t_max 区间 (°C)'); ax.set_ylabel('样本数')
    ax.legend(title='摆放方式', fontsize=8, loc='upper right')
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    _save(fig, out_dir, 'fig1_tmax_overview.png')


# ================================================================
# fig2: 摆放方式 × 高温占比 热力图 + 箱线图
# ================================================================
def fig2_placement_hightemp(df, out_dir):
    set_cjk()
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    fig.suptitle('摆放方式与高温占比关系分析', fontsize=15, fontweight='bold')

    # (a) 热力图
    ax = axes[0]
    piv = pd.crosstab(df['placement'], df['hi_ratio_cat']).reindex(
        columns=HI_RATIO_LABELS, fill_value=0)
    piv_pct = piv.div(piv.sum(axis=1), axis=0) * 100
    im = ax.imshow(piv_pct.values, cmap='YlOrRd', aspect='auto', vmin=0, vmax=100)
    ax.set_xticks(range(len(HI_RATIO_LABELS)))
    ax.set_xticklabels(HI_RATIO_LABELS, fontsize=8, rotation=18)
    ax.set_yticks(range(len(piv.index)))
    ax.set_yticklabels(piv.index, fontsize=10)
    for i in range(piv_pct.shape[0]):
        for j in range(piv_pct.shape[1]):
            v = piv_pct.values[i, j]
            ax.text(j, i, f'{v:.0f}%', ha='center', va='center', fontsize=10,
                    fontweight='bold', color='white' if v > 55 else 'black')
    plt.colorbar(im, ax=ax, label='行内占比 (%)', shrink=0.85)
    ax.set_title('(a) 摆放方式 × 高温占比等级（行内百分比）', fontweight='bold')

    # (b) 箱线图 + jitter
    ax = axes[1]
    order = sorted(df['placement'].unique())
    data  = [df[df['placement'] == p]['hi_ratio'].values for p in order]
    bp = ax.boxplot(data, patch_artist=True, notch=False,
                    medianprops=dict(color='black', linewidth=2),
                    whiskerprops=dict(linewidth=1.3), capprops=dict(linewidth=1.3))
    for patch, c in zip(bp['boxes'], CAT_COLORS):
        patch.set_facecolor(c); patch.set_alpha(0.75)
    for i, (p, d) in enumerate(zip(order, data)):
        jit = np.random.uniform(-0.18, 0.18, len(d))
        ax.scatter([i + 1 + j for j in jit], d,
                   color=CAT_COLORS[i % len(CAT_COLORS)], alpha=0.6, s=22, zorder=3)
    ax.set_xticks(range(1, len(order) + 1))
    ax.set_xticklabels(order, fontsize=10)
    ax.set_title('(b) 各摆放方式高温占比分布', fontweight='bold')
    ax.set_ylabel('高温占比 (%)'); ax.set_ylim(-5, 105)
    ax.axhline(50, color='#e74c3c', ls='--', lw=1.2, label='50%')
    ax.legend(fontsize=9); ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    _save(fig, out_dir, 'fig2_placement_hightemp.png')


# ================================================================
# fig3: 月份分布 + 高温占比按月变化
# ================================================================
def fig3_monthly(df, out_dir):
    set_cjk()
    df_m = df[df['month'].notna()].copy()
    df_m['month'] = df_m['month'].astype(int)
    if df_m.empty:
        print('  [跳过] 无月份数据')
        return
    fig, axes = plt.subplots(1, 2, figsize=(18, 6))
    fig.suptitle('按月份分布统计', fontsize=15, fontweight='bold')

    # (a) 月份 × 摆放方式
    ax = axes[0]
    piv = pd.crosstab(df_m['month'], df_m['placement'])
    pal = ['#5dade2', '#e59866', '#82e0aa', '#f1948a', '#a9cce3', '#d7bde2']
    bot = np.zeros(len(piv))
    for i, col in enumerate(piv.columns):
        ax.bar([str(m) + '月' for m in piv.index], piv[col].values, bottom=bot,
               label=col, color=pal[i % len(pal)], edgecolor='white', linewidth=0.5)
        bot += piv[col].values
    ax.set_title('(a) 月份 × 摆放方式（样本数量）', fontweight='bold')
    ax.set_xlabel('月份'); ax.set_ylabel('样本数')
    ax.legend(title='摆放方式', fontsize=9); ax.grid(axis='y', alpha=0.25)

    # (b) 各月高温占比均值 ± std
    ax = axes[1]
    monthly_hi = df_m.groupby('month')['hi_ratio'].agg(['mean', 'std', 'count'])
    ax.bar([str(m) + '月' for m in monthly_hi.index], monthly_hi['mean'],
           color=MONO_BLUE, edgecolor='white', alpha=0.8, label='均值')
    ax.errorbar(range(len(monthly_hi)), monthly_hi['mean'],
                yerr=monthly_hi['std'], fmt='none', color='#333', capsize=4, lw=1.5)
    ax.axhline(50, color='#e74c3c', ls='--', lw=1.2, label='50%')
    ax.set_title('(b) 各月高温占比均值（±std）', fontweight='bold')
    ax.set_xlabel('月份'); ax.set_ylabel('高温占比均值 (%)')
    ax.legend(fontsize=9); ax.grid(axis='y', alpha=0.25)

    plt.tight_layout()
    _save(fig, out_dir, 'fig3_monthly.png')


# ================================================================
# fig4: 样本详情表（按高温占比排序，每页 40 行，最多 2 页）
# ================================================================
def fig4_sample_table(df, out_dir):
    set_cjk()
    tbl_df = df[['Sample_ID', 't_min', 't_max', 't_mean', 't_std', 'span',
                 'n_rows', 'hi_rows', 'hi_ratio', 'placement', 'month']].copy()
    tbl_df = tbl_df.sort_values('hi_ratio', ascending=False).reset_index(drop=True)
    tbl_df['Sample_ID'] = (tbl_df['Sample_ID']
                           .str.replace('_周期1_TEMP', '', regex=False)
                           .str.replace('_周期1_AD',   '', regex=False)
                           .apply(lambda x: x[:30] + '…' if len(x) > 30 else x))
    tbl_df['month'] = tbl_df['month'].apply(
        lambda x: f'{int(x)}月' if pd.notna(x) else '-')

    page_size = 40
    pages = [tbl_df.iloc[i:i + page_size]
             for i in range(0, min(len(tbl_df), page_size * 2), page_size)]
    col_labels = ['样本名', 't_min', 't_max', 't_mean', 't_std', 'span',
                  '序列数', '高温行', '高温%', '摆放', '月']
    col_w = [0.38, 0.06, 0.06, 0.06, 0.06, 0.06, 0.06, 0.06, 0.06, 0.06, 0.04]

    for p_idx, page in enumerate(pages):
        fig, ax = plt.subplots(figsize=(24, 0.28 * len(page) + 2.0))
        ax.axis('off')
        rows = []
        for _, r in page.iterrows():
            rows.append([
                r['Sample_ID'],
                f'{r.t_min:.0f}', f'{r.t_max:.0f}',
                f'{r.t_mean:.0f}', f'{r.t_std:.1f}',
                f'{r.span:.0f}',  str(r.n_rows), str(r.hi_rows),
                f'{r.hi_ratio:.1f}%', r.placement, r.month,
            ])
        tbl = ax.table(cellText=rows, colLabels=col_labels,
                       cellLoc='center', loc='center', colWidths=col_w)
        tbl.auto_set_font_size(False); tbl.set_fontsize(7.8)
        for (row_i, col_i), cell in tbl.get_celld().items():
            if row_i == 0:
                cell.set_facecolor('#2c3e50')
                cell.set_text_props(color='white', fontweight='bold')
            else:
                hi_val = float(page.iloc[row_i - 1]['hi_ratio'])
                if hi_val >= 80:
                    cell.set_facecolor('#fdecea')   # 红底：高温为主
                elif hi_val >= 50:
                    cell.set_facecolor('#fef9e7')   # 黄底：偏高
                elif row_i % 2 == 0:
                    cell.set_facecolor('#f5f5f5')   # 隔行灰底
            cell.set_edgecolor('#dddddd')
        title_range = f'第{p_idx * page_size + 1}~{p_idx * page_size + len(page)}名'
        ax.set_title(f'样本统计指标详情表（按高温占比排序，{title_range}）',
                     fontsize=13, fontweight='bold', pad=12)
        plt.tight_layout()
        _save(fig, out_dir, f'fig4_sample_table_p{p_idx + 1}.png', dpi=130)


# ================================================================
# fig5: 关键特征 per-sample 均值 vs t_max 散点图
# ================================================================
def fig5_feature_dist(df, out_dir):
    set_cjk()
    feat_pairs = [
        ('ring_mean_mean',          'ring_mean 均值'),
        ('ADmax_mean',              'ADmax 均值'),
        ('ADmax_ADmin_mean',        'ADmax_ADmin 均值（偏锅程度）'),
        ('Center_Ring_mean',        'Center_Ring 均值'),
        ('Power_mean',              'Power 均值 (W)'),
        ('PW_EMA120_mean',          'PW_EMA120 均值'),
        ('ADrise_max_30_mean',      'ADrise_max_30 均值'),
        ('ADrise_range_30_mean',    'ADrise_range_30 均值'),
        ('ADmin_Rise_mean',         'ADmin_Rise 均值'),
        ('Center_minus_ADmin_mean', 'Center_minus_ADmin 均值'),
    ]
    feat_pairs = [(c, l) for c, l in feat_pairs if c in df.columns]
    if not feat_pairs:
        print('  [跳过] 无特征均值列')
        return

    n = len(feat_pairs)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 6))
    if n == 1:
        axes = [axes]
    fig.suptitle('关键特征 per-sample 均值分布（颜色=高温占比）',
                 fontsize=14, fontweight='bold')

    for ax, (col, label) in zip(axes, feat_pairs):
        sc = ax.scatter(df['t_max'], df[col], c=df['hi_ratio'],
                        cmap='RdYlGn', s=40, alpha=0.8,
                        edgecolors='white', linewidths=0.4, vmin=0, vmax=100)
        ax.set_xlabel('t_max (°C)'); ax.set_ylabel(label)
        ax.set_title(f't_max vs {label}', fontweight='bold')
        ax.axvline(HIGH_TEMP_THRESH, color='#e74c3c', ls='--', lw=1.2)
        ax.grid(alpha=0.2)
        plt.colorbar(sc, ax=ax, label='高温占比 (%)', shrink=0.85)

    plt.tight_layout()
    _save(fig, out_dir, 'fig5_feature_dist.png')


# ================================================================
# fig_per_sample：每个样本独立 2×2 状态图（新增）
# ================================================================
def fig_per_sample(sample_id, grp_df, stats_row, out_dir):
    """
    为单个样本绘制 2×2 综合状态图：
      左上（ax1）: 面板温度时序（含高温阈值线、t_min/t_max/span/hi_ratio 注记）
      右上（ax2）: ring_mean + ADmax 曲线（左Y轴）+ Power 曲线（右Y轴，橙色）
      左下（ax3）: ADmax_ADmin 偏锅程度时序 + 均值基线
      右下（ax4）: 面板温度分布直方图（含 span/plateau_ratio 标注）
    """
    set_cjk()
    sid_short  = (sample_id
                  .replace('_周期1_TEMP', '')
                  .replace('_周期1_AD', ''))
    title_name = sid_short if len(sid_short) <= 50 else sid_short[:49] + '…'

    temps = grp_df['面板温度'].values
    n     = len(temps)
    x     = np.arange(n)

    t_min      = float(stats_row.get('t_min', np.nan))
    t_max_val  = float(stats_row.get('t_max', np.nan))
    span       = float(stats_row.get('span', np.nan))
    hi_ratio   = float(stats_row.get('hi_ratio', np.nan))
    rise_rate  = float(stats_row.get('rise_rate', np.nan))
    plat_ratio = float(stats_row.get('plateau_ratio', np.nan))
    power_cv   = float(stats_row.get('power_cv', np.nan))
    placement  = str(stats_row.get('placement', ''))

    fig = plt.figure(figsize=(18, 11))
    gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.30)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, 0])
    ax4 = fig.add_subplot(gs[1, 1])

    # ── 左上：面板温度时序 ──────────────────────────────────────────
    ax1.plot(x, temps, color='#2e86c1', lw=1.2, alpha=0.9, label='面板温度')
    ax1.axhline(HIGH_TEMP_THRESH, color='#e74c3c', ls='--', lw=1.4,
                label=f'高温阈值 {HIGH_TEMP_THRESH}°C')
    ax1.axhline(t_min,     color='#7fb3d3', ls=':', lw=1.0, alpha=0.7)
    ax1.axhline(t_max_val, color='#e59866', ls=':', lw=1.0, alpha=0.7)
    ax1.fill_between(x, HIGH_TEMP_THRESH, temps,
                     where=(temps > HIGH_TEMP_THRESH),
                     alpha=0.15, color='#e74c3c', label='高温段')
    ax1.set_title('面板温度时序', fontweight='bold')
    ax1.set_xlabel('行序号')
    ax1.set_ylabel('温度 (°C)')
    ax1.legend(fontsize=8, loc='upper left')
    ax1.grid(alpha=0.25)
    info1 = (f't_min={t_min:.1f}°C\nt_max={t_max_val:.1f}°C\n'
             f'span={span:.1f}°C\nhi_ratio={hi_ratio:.1f}%\n'
             f'rise_rate={rise_rate:.3f}°C/行\n摆放={placement}')
    ax1.text(0.99, 0.98, info1, transform=ax1.transAxes,
             fontsize=8, va='top', ha='right',
             bbox=dict(boxstyle='round,pad=0.4', facecolor='#eaf4fb',
                       edgecolor='#aed6f1', alpha=0.9))

    # ── 右上：ring_mean + ADmax（左Y轴）& Power（右Y轴）───────────────
    has_ring  = 'ring_mean'  in grp_df.columns
    has_admax = 'ADmax'      in grp_df.columns
    has_power = 'Power'      in grp_df.columns

    if has_ring:
        ax2.plot(x, grp_df['ring_mean'].values,
                 color='#1a5276', lw=1.1, alpha=0.85, label='ring_mean')
    if has_admax:
        ax2.plot(x, grp_df['ADmax'].values,
                 color='#117a65', lw=1.1, alpha=0.85, label='ADmax', ls='--')
    ax2.set_ylabel('ring_mean / ADmax', fontsize=9)
    ax2.set_xlabel('行序号')
    ax2.set_title('ring_mean / ADmax / Power 时序', fontweight='bold')
    ax2.grid(alpha=0.2)

    if has_power:
        ax2r = ax2.twinx()
        ax2r.plot(x, grp_df['Power'].values,
                  color='#e67e22', lw=1.0, alpha=0.75, label='Power')
        ax2r.set_ylabel('Power (W)', fontsize=9, color='#e67e22')
        ax2r.tick_params(axis='y', labelcolor='#e67e22')
        h1, l1 = ax2.get_legend_handles_labels()
        h2, l2 = ax2r.get_legend_handles_labels()
        ax2.legend(h1 + h2, l1 + l2, fontsize=8, loc='upper left')
        ax2r.text(0.99, 0.02, f'power_cv={power_cv:.1f}%',
                  transform=ax2.transAxes, fontsize=8, va='bottom', ha='right',
                  bbox=dict(boxstyle='round,pad=0.3', facecolor='#fef9e7',
                            edgecolor='#f0e68c', alpha=0.85))
    else:
        ax2.legend(fontsize=8, loc='upper left')

    # ── 左下：ADmax_ADmin 偏锅程度 ────────────────────────────────────
    has_adad = 'ADmax_ADmin' in grp_df.columns
    if has_adad:
        adad      = grp_df['ADmax_ADmin'].values
        adad_mean = adad.mean()
        ax3.plot(x, adad, color='#8e44ad', lw=1.1, alpha=0.85, label='ADmax_ADmin')
        ax3.axhline(adad_mean, color='#8e44ad', ls='--', lw=1.2, alpha=0.6,
                    label=f'均值={adad_mean:.1f}')
        ax3.fill_between(x, 0, adad, alpha=0.12, color='#8e44ad')
    else:
        ax3.text(0.5, 0.5, '无 ADmax_ADmin 列', transform=ax3.transAxes,
                 ha='center', va='center', fontsize=11, color='gray')
    ax3.set_title('ADmax_ADmin（偏锅程度）时序', fontweight='bold')
    ax3.set_xlabel('行序号')
    ax3.set_ylabel('ADmax_ADmin')
    ax3.grid(alpha=0.2)
    if has_adad:
        ax3.legend(fontsize=8)

    if 'Center_minus_ADmin' in grp_df.columns:
        ax3r = ax3.twinx()
        ax3r.plot(x, grp_df['Center_minus_ADmin'].values,
                  color='#c0392b', lw=0.9, alpha=0.65, ls='-.', label='Center_minus_ADmin')
        ax3r.set_ylabel('Center_minus_ADmin', fontsize=8, color='#c0392b')
        ax3r.tick_params(axis='y', labelcolor='#c0392b')
        h1, l1 = ax3.get_legend_handles_labels()
        h2, l2 = ax3r.get_legend_handles_labels()
        ax3.legend(h1 + h2, l1 + l2, fontsize=8)

    # ── 右下：面板温度分布直方图 ───────────────────────────────────────
    bins = max(20, min(60, n // 100 + 10))
    n_hist, bin_edges, patches = ax4.hist(
        temps, bins=bins, color='#2e86c1', edgecolor='white', alpha=0.8
    )
    ax4.axvline(HIGH_TEMP_THRESH, color='#e74c3c', ls='--', lw=1.5,
                label=f'高温阈值 {HIGH_TEMP_THRESH}°C')
    ax4.axvline(t_min,     color='#7fb3d3', ls=':', lw=1.2, label=f't_min={t_min:.0f}°C')
    ax4.axvline(t_max_val, color='#e59866', ls=':', lw=1.2, label=f't_max={t_max_val:.0f}°C')
    for patch, left in zip(patches, bin_edges[:-1]):
        if left >= HIGH_TEMP_THRESH:
            patch.set_facecolor('#e74c3c')
            patch.set_alpha(0.6)
    ax4.set_title('面板温度分布直方图', fontweight='bold')
    ax4.set_xlabel('面板温度 (°C)')
    ax4.set_ylabel('频数')
    ax4.legend(fontsize=8)
    ax4.grid(axis='y', alpha=0.25)
    dist_info = (f'span={span:.1f}°C\n'
                 f'plateau_ratio={plat_ratio:.1f}%\n'
                 f'n_rows={n}')
    ax4.text(0.99, 0.98, dist_info, transform=ax4.transAxes,
             fontsize=8, va='top', ha='right',
             bbox=dict(boxstyle='round,pad=0.4', facecolor='#eafaf1',
                       edgecolor='#a9dfbf', alpha=0.9))

    fig.suptitle(f'样本状态图  |  {title_name}', fontsize=12, fontweight='bold', y=1.01)

    safe_name = re.sub(r'[\\/:*?"<>|]', '_', sid_short)
    _save(fig, out_dir, f'fig_{safe_name}.png', dpi=130)


def fig_all_per_sample(df_stats, df_raw, base_out_dir):
    """批量生成全部样本的状态图，输出到 per_sample/ 子目录。"""
    per_sample_dir = os.path.join(base_out_dir, 'per_sample')
    os.makedirs(per_sample_dir, exist_ok=True)
    total = len(df_stats)
    print(f'  正在生成 {total} 个样本的状态图 → {per_sample_dir}')
    for idx, (_, row) in enumerate(df_stats.iterrows()):
        sid = row['Sample_ID']
        grp = df_raw[df_raw['Sample_ID'] == sid]
        if grp.empty:
            continue
        fig_per_sample(sid, grp, row, per_sample_dir)
        done = idx + 1
        if done % 20 == 0 or done == total:
            print(f'    进度: {done}/{total}')
    print(f'  全部样本状态图已保存到: {per_sample_dir}')


# ================================================================
# 交互 HTML 报告（Plotly）
# ================================================================
def build_html(df, out_dir):
    if not HAS_PLOTLY:
        print('  [跳过] 未安装 plotly')
        return

    sid_short = (df['Sample_ID']
                 .str.replace('_周期1_TEMP', '', regex=False)
                 .str.replace('_周期1_AD',   '', regex=False))

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=[
            't_max vs span（颜色=高温占比）',
            '高温占比 hi_ratio 分布',
            '摆放方式 × hi_ratio 箱线图',
            't_max 分组 × 摆放方式',
        ],
        specs=[[{'type': 'scatter'},   {'type': 'histogram'}],
               [{'type': 'box'},       {'type': 'bar'}]],
        vertical_spacing=0.14, horizontal_spacing=0.1,
    )


    # 散点：t_max vs span，颜色=hi_ratio
    fig.add_trace(go.Scatter(
        x=df['t_max'], y=df['span'], mode='markers',
        text=sid_short,
        hovertemplate='%{text}<br>t_max=%{x:.1f}°C<br>span=%{y:.1f}°C<extra></extra>',
        marker=dict(color=df['hi_ratio'], colorscale='RdYlGn', size=8,
                    colorbar=dict(title='高温%', x=0.46), cmin=0, cmax=100,
                    line=dict(color='white', width=0.5)),
        showlegend=False,
    ), row=1, col=1)

    # hi_ratio 直方图
    fig.add_trace(go.Histogram(
        x=df['hi_ratio'], nbinsx=20, name='hi_ratio',
        marker_color=MONO_BLUE, opacity=0.8,
    ), row=1, col=2)

    # 箱线图：各摆放方式 hi_ratio
    for p in sorted(df['placement'].unique()):
        sub = df[df['placement'] == p]
        fig.add_trace(go.Box(
            y=sub['hi_ratio'], name=p, boxpoints='all', jitter=0.4,
            pointpos=-1.6, marker_size=4,
        ), row=2, col=1)

    # 分组柱状图：t_max 分组 × 摆放方式
    piv = pd.crosstab(df['tmax_bin'], df['placement']).reindex(TMAX_LABELS, fill_value=0)
    pal = ['#5dade2', '#e59866', '#82e0aa', '#f1948a', '#a9cce3']
    for i, col in enumerate(piv.columns):
        fig.add_trace(go.Bar(
            name=col, x=TMAX_LABELS, y=piv[col].values,
            marker_color=pal[i % len(pal)],
        ), row=2, col=2)

    fig.update_layout(
        title_text='样本统计交互报告', title_x=0.5,
        height=900, width=1400, template='plotly_white',
        barmode='stack', legend=dict(font=dict(size=11)),
    )
    fig.update_xaxes(title_text='t_max (°C)',    row=1, col=1)
    fig.update_yaxes(title_text='span (°C)',     row=1, col=1)
    fig.update_xaxes(title_text='高温占比 (%)', row=1, col=2)
    fig.update_yaxes(title_text='高温占比 (%)', row=2, col=1)

    out_path = os.path.join(out_dir, 'report_interactive.html')
    fig.write_html(out_path, include_plotlyjs='cdn')
    print(f'  已保存: {out_path}')



# ================================================================
# 打印控制台统计摘要
# ================================================================
def print_summary(df):
    print('\n' + '=' * 65)
    print('  样本统计摘要')
    print('=' * 65)
    print(f'总样本数: {len(df)}')
    print(f'  t_max : [{df.t_max.min():.1f}, {df.t_max.max():.1f}]°C  '
            f'均值={df.t_max.mean():.1f}°C  中位={df.t_max.median():.1f}°C')
    print(f'  span  : [{df.span.min():.1f}, {df.span.max():.1f}]°C  '
            f'均值={df.span.mean():.1f}°C')
    print(f'  高温占比(>{HIGH_TEMP_THRESH}°C): '
            f'均值={df.hi_ratio.mean():.1f}%  中位={df.hi_ratio.median():.1f}%')
    print()

    print('[1] 高温占比等级分布:')
    for cat in HI_RATIO_LABELS:
        n = (df['hi_ratio_cat'] == cat).sum()
        print(f'  {cat:20s}: {n:3d} 个')
    print()

    print('[2] 摆放方式分布（含高温占比中位）:')
    for p, n in df['placement'].value_counts().items():
        hi_med = df[df['placement'] == p]['hi_ratio'].median()
        hi_max = df[df['placement'] == p]['hi_ratio'].max()
        print(f'  {p:10s}: {n:3d} 个  '
                f'高温占比中位={hi_med:.1f}%  最大={hi_max:.1f}%')
    print()

    print('[3] t_max 区间分布:')
    for cat in TMAX_LABELS:
        n = (df['tmax_bin'] == cat).sum()
        print(f'  {cat:12s}: {n:3d} 个')
    print()

    print('[4] 特殊样本统计:')
    print(f'  鼓包样本    : {df["has_bulge"].sum():3d} 个')
    print(f'  切锅/中途转锅: {df["is_cut"].sum():3d} 个')
    print(f'  多状态拼接  : {df["multi_state"].sum():3d} 个')
    print('=' * 65 + '\n')


# ================================================================
# 保存统计指标表格 CSV
# ================================================================
def save_stats_csv(df, out_dir):
    out_path = os.path.join(out_dir, 'sample_stats.csv')
    base_cols = [
        'Sample_ID', 't_min', 't_max', 't_mean', 't_std', 'span',
        'n_rows', 'hi_rows', 'hi_ratio',
        'rise_rate', 'plateau_ratio', 'power_cv',   # 新增扩展指标
        'hi_ratio_cat', 'tmax_bin',
        'placement', 'has_bulge', 'is_cut', 'multi_state', 'month',
    ]
    feat_extra = [c for c in df.columns
                    if c.endswith('_mean') or c in ('Power_max', 'Power_std')]
    save_cols = base_cols + [c for c in feat_extra if c not in base_cols]
    out_df = df[[c for c in save_cols if c in df.columns]].copy()
    out_df.to_csv(out_path, index=False, encoding='utf-8-sig')
    print(f'  已保存: {out_path}')
    return out_df


# ================================================================
# 划分建议（v0519新增）
# ================================================================
def save_split_proposal(df, out_dir):
    """生成划分建议 CSV，按原则分配 TRAIN/VAL/TEST/DELETE"""
    out_path = os.path.join(out_dir, 'split_proposal.csv')

    # 复制一份分配表
    assign = df[['Sample_ID', 't_max', 'hi_ratio', 'placement', 'month', 'has_bulge', 'n_rows', 'span']].copy()
    assign['split'] = 'TRAIN'
    assign['reason'] = ''

    # ── 批次标记 ──
    assign['batch'] = assign['Sample_ID'].apply(
        lambda s: '旧批次(12-1月)' if re.search(r'日期(12|1)-\d', str(s)) else '新批次(4-5月)'
    )

    # ── DELETE ──
    # 1. t_max < 50°C
    dm = assign['t_max'] < 50
    assign.loc[dm, 'split'] = 'DELETE'
    assign.loc[dm, 'reason'] = 't_max<50°C:全程无加热'

    # 2. 重复采样去重
    def extract_key(sid):
        s = str(sid)
        m = re.search(r'日期(\d{1,2}-\d{1,2})', s)
        date_part = m.group(1) if m else ''
        m2 = re.match(r'^(\S+?)_日期', s)
        pot_part = m2.group(1) if m2 else s[:15]
        prefix = s.split('_日期')[0] if '_日期' in s else s[:30]
        state_part = prefix[len(pot_part):].strip('_') if prefix.startswith(pot_part) else ''
        return f'{pot_part}/{state_part}/{date_part}'

    dup_key = assign['Sample_ID'].apply(extract_key)
    dup_groups = dup_key[dup_key.duplicated(keep=False)]
    if len(dup_groups):
        for kv in dup_groups.unique():
            idxs = list(assign.index[dup_key == kv])
            for j, idx in enumerate(idxs):
                if j > 0 and assign.at[idx, 'split'] != 'DELETE':
                    assign.at[idx, 'split'] = 'DELETE'
                    assign.at[idx, 'reason'] = f'重复(保留{assign.at[idxs[0],"Sample_ID"][:35]}…)'

    # 3. t_max<100 且 span<60
    wm = (assign['t_max'] < 100) & (assign['span'] < 60) & (assign['split'] != 'DELETE')
    assign.loc[wm, 'split'] = 'DELETE'
    assign.loc[wm, 'reason'] = '温度变化极小'

    # ── VAL（边界困难场景）──
    vc = assign[assign['split'] == 'TRAIN'].copy()

    def val_score(r):
        s = str(r['Sample_ID']); sc = 0
        if '急升急降' in s: sc += 100
        if '恒功' in s: sc += 50
        if '大鼓包' in s: sc += 40
        if '偏锅' in s and '急升' in s: sc += 30
        if '鼓包偏锅' in s: sc += 25
        if r['month'] is not None and pd.notna(r['month']) and r['month'] >= 4: sc += 10
        if r['span'] < 100: sc -= 50
        return sc

    vc = vc.copy(); vc['_s'] = vc.apply(val_score, axis=1)
    vc = vc.sort_values('_s', ascending=False)
    nv = min(20, len(vc[vc['_s'] > 0]))
    for idx in vc.head(nv).index:
        assign.at[idx, 'split'] = 'VAL'
        assign.at[idx, 'reason'] = f'边界困难(score={vc.at[idx,"_s"]})'

    # ── TEST（典型场景）──
    tc = assign[assign['split'] == 'TRAIN'].copy()

    def test_score(r):
        s = str(r['Sample_ID']); sc = 0
        if '恒功' in s: sc += 30
        if '缓升缓降' in s: sc += 30
        if '小鼓包' in s: sc += 25
        if '偏锅' in s and '急升' not in s: sc += 20
        if '多鼓包' in s: sc += 20
        if '鼓包' in s and '偏锅' not in s: sc += 15
        if '二阶段' in s: sc += 15
        if r['span'] < 100: sc -= 30
        if r['hi_ratio'] < 10 or r['hi_ratio'] > 90: sc -= 20
        return sc

    tc = tc.copy(); tc['_s'] = tc.apply(test_score, axis=1)
    tc = tc.sort_values('_s', ascending=False)
    nt = 10
    for idx in tc.head(nt).index:
        assign.at[idx, 'split'] = 'TEST'
        assign.at[idx, 'reason'] = f'典型场景(score={tc.at[idx,"_s"]})'

    # ── 输出 ──
    out_cols = ['Sample_ID', 'split', 't_max', 'hi_ratio', 'placement', 'batch', 'month', 'span', 'reason']
    assign[out_cols].to_csv(out_path, index=False, encoding='utf-8-sig')
    print(f'  已保存划分建议: {out_path}')
    return assign


def print_split_summary(assign):
    """控制台打印划分摘要"""
    print('\n' + '=' * 65)
    print('  数据集划分建议摘要（v0519特征）')
    print('=' * 65)
    for s in ['DELETE', 'VAL', 'TEST', 'TRAIN']:
        subset = assign[assign['split'] == s]
        print(f'\n[{s}] 共 {len(subset)} 个样本:')
        for _, r in subset.iterrows():
            print(f'  {r["Sample_ID"]:<65s}  t_max={r["t_max"]:6.1f}°C  hi={r["hi_ratio"]:5.1f}%  '
                  f'{r["placement"]:8s}  {r["batch"]}')
    print('=' * 65 + '\n')


# ================================================================
# main
# ================================================================
def main():
    print('\n正在加载特征数据...')
    if not os.path.exists(FEATURE_CSV):
        print(f'[错误] 找不到特征 CSV:\n  {FEATURE_CSV}')
        return
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df, df_raw = load_and_compute(FEATURE_CSV)
    print_summary(df)

    print('正在保存统计指标表格 CSV...')
    save_stats_csv(df, OUTPUT_DIR)

    print('正在生成汇总图表...')
    fig1_tmax_overview(df, OUTPUT_DIR)
    fig2_placement_hightemp(df, OUTPUT_DIR)
    fig3_monthly(df, OUTPUT_DIR)
    fig4_sample_table(df, OUTPUT_DIR)
    fig5_feature_dist(df, OUTPUT_DIR)
    build_html(df, OUTPUT_DIR)

    print('正在生成每个样本的独立状态图（per_sample/）...')
    fig_all_per_sample(df, df_raw, OUTPUT_DIR)

    print(f'\n全部完成！')
    print(f'  汇总图表 → {OUTPUT_DIR}')
    print(f'  单样本图 → {os.path.join(OUTPUT_DIR, "per_sample")}')


if __name__ == '__main__':
    main()
