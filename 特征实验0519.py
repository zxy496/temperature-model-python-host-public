# -*- coding: utf-8 -*-
"""
精简特征方案 v0519-E2（8维）纯CSV输出，无绘图
──────────────────────────────────────────────────────────────
基于 v0518（19维）的特征重要性实验结论 + 特征验证脚本（partial R²/VIF/Cohen's d）：
  - Top4 均为 A组原始统计（ring_mean/median、ADmax、ADmax_ADmin），
    B组6个 AD_res 与 A组高度线性相关（ADi_res = ADi - ring_mean），
    对模型无独立信息增量，全部去除。
  - ring_median、Ring_Std 与 ring_mean + ADmax_ADmin 线性相关性强，去除。
  - ADmax_excess = ADmax - ring_median，去除后 ADmax 本身保留。
  - PW_EMA120 保留（功率惯性，与瞬时 Power 有独立时序信息）。
  - ADrise_max_30 保留；新增 ADrise_range_30（6环升温速率极差），
    捕获瞬时加热不均匀度，Cohen's d=0.164（最高），partial R²=0.0028。
    ADrise_min_30 偏锅方向矛盾，不加；三者有代数恒等 range=max-min，
    同时保留三者会使 VIF=inf，故只取 max+range 两个独立自由度。
  - F组（ip_ratio 及多尺度差分 delta_10/delta_30）经验证：
    partial R² 全部 ≈ 0（≤1e-6），corr_with_target < 0.004，
    信号被锅具个体耦合系数差异（样本级常数）完全淹没，全部删除。

保留的8维：
  A组精简(4): ring_mean, ADmax, ADmax_ADmin, Center_Ring
  D组(2):     Power, PW_EMA120
  E组新版(2): ADrise_max_30, ADrise_range_30

输出：OUTPUT_DIR/features_v0519.csv
列顺序：Sample_ID, A×4, D×2, E×2, 面板温度  共10列
──────────────────────────────────────────────────────────────
"""

import os
import glob
import logging
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
except ImportError:
    print('正在安装 plotly ...')
    os.system('pip install plotly')
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ======================================================================
#  ★★★  可自由修改的目录配置区  ★★★
# ======================================================================
INPUT_DIR  = r'F:\温度模型\面板温度实验数据汇总\五月新数据-副本'
OUTPUT_DIR = r'F:\温度模型\面板温度实验数据汇总\五月新数据-副本\特征0519-2'
# ======================================================================

ADRISE_STEP = 30   # E组差分步长（秒），与0518保持一致

# ── 列名常量（如原始CSV列名不同，在此修改）──────────────────────────────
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
    """
    构建8维精简特征，返回含 Sample_ID 和目标列的 DataFrame。

    列顺序（10列）：
      Sample_ID | A×4 | D×2 | E×2 | 面板温度
    """
    feat = pd.DataFrame(index=df.index)
    ra   = df[RING_COLS].values    # shape (N, 6)

    # ── A组精简：背景温度基准（4维）────────────────────────────────────
    ring_mean = ra.mean(axis=1)
    feat['ring_mean']   = ring_mean
    feat['ADmax']       = ra.max(axis=1)
    feat['ADmax_ADmin'] = ra.max(axis=1) - ra.min(axis=1)
    feat['Center_Ring'] = df[CENTER_COL].values - ring_mean

    # ── D组：功率特征（2维）────────────────────────────────────────────
    feat['Power']     = df[POWER_COL].values
    feat['PW_EMA120'] = df[POWER_COL].ewm(span=120, adjust=False).mean().values

    # ── E组新版：局部升温速率（2维）─────────────────────────────────────
    # ADrise_max_30  ：最热环30秒升温速率，捕获最强加热方向
    # ADrise_range_30：6环升温速率极差（max-min），捕获瞬时加热不均匀度
    # 验证结论：range的Cohen's d=0.164（三者最高），partial R²=0.0028；
    #           min偏锅方向矛盾（+0.15°C，与预期相反），不加；
    #           三者代数恒等range=max-min，只取max+range保持2个独立自由度
    # ── E组新版：局部升温速率（2维），先平滑再差分 ───────────────────────
    # ▸ 旧方案：diff(30) → EMA(15)   → 先差分放大噪声再压制，效果差
    # ▸ 新方案：EMA(10)  → diff(30)  → 先在原始温度上降噪，再计算速率
    #   EMA span=10：轻度平滑，保留升温趋势，抑制传感器随机跳变
    #   diff(30) 后在低噪基础上取 max/range，信噪比显著改善
    # ─────────────────────────────────────────────────────────────────────
    EMA_PRE = 10   # 差分前的预平滑窗口（可调，10~20 均合理）

    rise_mat = np.zeros((len(df), 6))
    for i in range(6):
        smoothed = pd.Series(ra[:, i], index=df.index).ewm(
            span=EMA_PRE, adjust=False).mean()
        rise_mat[:, i] = smoothed.diff(ADRISE_STEP).fillna(0).values

    feat['ADrise_max_{}'.format(ADRISE_STEP)] = rise_mat.max(axis=1)
    feat['ADrise_range_{}'.format(ADRISE_STEP)] = (
        rise_mat.max(axis=1) - rise_mat.min(axis=1)
    )

    # ── F组：已删除 ──────────────────────────────────────────────────────
    # ip_ratio 及多尺度差分（delta_10/delta_30）经 partial R² 验证：
    # 全部 ≤ 1e-6，corr_with_target < 0.004，Cohen's d < 0.01。
    # 信号被锅具个体耦合系数差异（样本级常数）完全淹没，无信息增量。

    # ── 目标列 + 来源标记────────────────────────────────────────────────
    feat[TARGET_COL] = df[TARGET_COL].values
    feat.insert(0, 'Sample_ID', sample_id)

    return feat


# ── 8维特征名列表（与 build_features 保持完全一致）──────────────────────
FEATURE_COLS = [
    'ring_mean', 'ADmax', 'ADmax_ADmin', 'Center_Ring',
    'Power', 'PW_EMA120',
    'ADrise_max_{}'.format(ADRISE_STEP),
    'ADrise_range_{}'.format(ADRISE_STEP),
]

# ── 各组高亮颜色配置 ─────────────────────────────────────────────────────
_FEAT_COLOR = {
    'ring_mean':   '#1f77b4',   # A组 蓝系
    'ADmax':       '#4499cc',
    'ADmax_ADmin': '#66bbee',
    'Center_Ring': '#88ddff',
    'Power':       '#2ca02c',   # D组 绿系
    'PW_EMA120':   '#98df8a',
    'ADrise_max_{}'.format(ADRISE_STEP):   '#d62728',  # E组 红系
    'ADrise_range_{}'.format(ADRISE_STEP): '#ff9896',
}
_FEAT_GROUP = {
    'ring_mean':   'A组', 'ADmax': 'A组', 'ADmax_ADmin': 'A组', 'Center_Ring': 'A组',
    'Power':       'D组', 'PW_EMA120': 'D组',
    'ADrise_max_{}'.format(ADRISE_STEP):   'E组',
    'ADrise_range_{}'.format(ADRISE_STEP): 'E组',
}


def visualize_verification(path, out_dir):
    """
    生成交互式 HTML 特征区分度验证报告（仿 特征实验0423.py 风格）。

    子图1：8维特征 + 面板温度 标准化趋势对比
    子图2：原始面板温度 + ring_mean + Power + ADrise 时序

    参数
    ----
    path    : str  原始 CSV 路径
    out_dir : str  HTML 输出目录
    """
    df = load_csv(path)
    if df is None:
        logger.warning('visualize_verification: 跳过（加载失败）: ' + path)
        return

    basename = os.path.splitext(os.path.basename(path))[0]
    feat = build_features(df, basename)
    if feat is None or feat.empty:
        return

    plot_cols = FEATURE_COLS + [TARGET_COL]

    # ── 标准化 ──────────────────────────────────────────────────────────
    scaler = StandardScaler()
    scaled_vals = scaler.fit_transform(feat[plot_cols])
    df_scaled = pd.DataFrame(scaled_vals, columns=plot_cols, index=feat.index)

    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=[
            '特征与面板温度趋势对比（标准化）  ——  v0519-E2 (8维)',
            '原始物理量：面板温度 / ring_mean / Power / ADrise',
        ],
        vertical_spacing=0.12,
        row_heights=[0.55, 0.45],
    )

    # ── 子图1：标准化曲线 ─────────────────────────────────────────────
    for col in FEATURE_COLS:
        color = _FEAT_COLOR.get(col, '#888888')
        group = _FEAT_GROUP.get(col, '')
        fig.add_trace(
            go.Scatter(
                x=feat.index,
                y=df_scaled[col],
                name='{} (Std) [{}]'.format(col, group),
                line=dict(color=color, width=1.2),
                opacity=0.82,
            ),
            row=1, col=1,
        )
    # 面板温度加粗突出
    fig.add_trace(
        go.Scatter(
            x=feat.index,
            y=df_scaled[TARGET_COL],
            name='面板温度 (Std) ★',
            line=dict(color='black', width=2.5),
            opacity=1.0,
        ),
        row=1, col=1,
    )

    # ── 子图2：原始物理量 ─────────────────────────────────────────────
    # 面板温度
    fig.add_trace(
        go.Scatter(
            x=feat.index, y=feat[TARGET_COL],
            name='面板温度 (°C)',
            line=dict(color='red', width=2),
        ),
        row=2, col=1,
    )
    # ring_mean
    fig.add_trace(
        go.Scatter(
            x=feat.index, y=feat['ring_mean'],
            name='ring_mean (°C)',
            line=dict(color='#1f77b4', width=1.5),
        ),
        row=2, col=1,
    )
    # Power 原始值
    fig.add_trace(
        go.Scatter(
            x=feat.index, y=feat['Power'],
            name='Power (W)',
            line=dict(color='#2ca02c', width=1.5, dash='dash'),
        ),
        row=2, col=1,
    )
    # PW_EMA120
    fig.add_trace(
        go.Scatter(
            x=feat.index, y=feat['PW_EMA120'],
            name='PW_EMA120 (W)',
            line=dict(color='#98df8a', width=1.2, dash='dot'),
        ),
        row=2, col=1,
    )
    # ADrise_max_30
    key_rise = 'ADrise_max_{}'.format(ADRISE_STEP)
    fig.add_trace(
        go.Scatter(
            x=feat.index, y=feat[key_rise],
            name='{} (°C/{}s)'.format(key_rise, ADRISE_STEP),
            line=dict(color='#d62728', width=1.2, dash='dash'),
        ),
        row=2, col=1,
    )
    # ADrise_range_30
    key_range = 'ADrise_range_{}'.format(ADRISE_STEP)
    fig.add_trace(
        go.Scatter(
            x=feat.index, y=feat[key_range],
            name='{} (°C/{}s)'.format(key_range, ADRISE_STEP),
            line=dict(color='#ff9896', width=1.2, dash='dot'),
        ),
        row=2, col=1,
    )

    fig.update_layout(
        height=920,
        title_text='特征验证报告 (v0519-E2 8维精简): {}'.format(basename),
        title_font_size=14,
        legend=dict(x=1.01, y=1, bgcolor='rgba(255,255,255,0.8)', borderwidth=1),
        paper_bgcolor='#f0f4f8',
        plot_bgcolor='#eaf1fb',
    )
    fig.update_xaxes(showgrid=True, gridcolor='#c0cfe0')
    fig.update_yaxes(showgrid=True, gridcolor='#c0cfe0')

    os.makedirs(out_dir, exist_ok=True)
    out_html = os.path.join(out_dir, 'Viz_{}.html'.format(basename))
    fig.write_html(out_html)
    logger.info('可视化报告已保存: ' + out_html)


if __name__ == '__main__':
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print('=' * 60)
    print('精简特征方案 v0519-E2（8维，删F组+E组扩展range）')
    print('  A(4): ring_mean, ADmax, ADmax_ADmin, Center_Ring')
    print('  D(2): Power, PW_EMA120')
    print('  E(2): ADrise_max_{0}, ADrise_range_{0}'.format(ADRISE_STEP))
    print('  F组: 已删除（ip_ratio系列 partial R²≈0）')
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
    csv_path = os.path.join(OUTPUT_DIR, 'features_v0519.csv')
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

    # ── 可视化：对前 3 个成功处理的 CSV 生成 HTML 报告 ──────────────────
    VIZ_DIR = os.path.join(OUTPUT_DIR, 'viz_reports')
    viz_targets = [p for p in csvs if load_csv(p) is not None][:3]
    if viz_targets:
        print('\n>>> 生成特征区分度可视化报告（前{}个样本）...'.format(len(viz_targets)))
        for p in viz_targets:
            visualize_verification(p, VIZ_DIR)
        print('>>> 可视化 HTML 已保存至: ' + VIZ_DIR)
    else:
        print('>>> 无可用样本用于可视化，跳过。')
