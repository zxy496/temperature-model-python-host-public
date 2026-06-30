# -*- coding: utf-8 -*-
"""
特征方案 v0528（11维）纯CSV输出 + 交互式HTML可视化
──────────────────────────────────────────────────────────────
基于 v0525（10维）的改进版本（2026-05-28）：

  变更1：所有AD相关特征改用原始ADC整数值（AD1~AD6, (主)AD7）
    原因：原始ADC值保留更多线性分辨率，避免NTC非线性压缩高温段差异

  变更2：D组 Power/PW_EMA120 → Power_x_Current/PxI_EMA120
    偏锅时电流偏低（0~15A）× 功率 = 动态刻画偏锅程度
    避免了 I/P 比值在样本内为常值（模型无法学习）的问题

  变更3：新增 G组 ADmax_AD2nd（热场集中度，第11维）
    正压传感器：ADmax >> AD2nd（差值大）
    盲区摆放：  ADmax ≈ AD2nd 且两者都高（差值小，识别盲区）
    正常锅：    各AD均低且接近（差值小且绝对值低）

v0525历史记录（不再修改）：
  A组精简(4): ring_mean, ADmax, ADmax_ADmin, Center_Ring  使用温度值
  D组(2):     Power, PW_EMA120
  E组(2):     ADrise_max_30, ADrise_range_30  (EMA预平滑)
  F组新增(2): ADmin_Rise, Center_minus_ADmin  (来自0426验证)

最终11维特征（v0528）：
  A组(4): ring_mean, ADmax, ADmax_ADmin, Center_Ring   <- 原始ADC值
  D组(2): Power_x_Current, PxI_EMA120                  <- 替代原Power/PW_EMA120
  E组(2): ADrise_max_30, ADrise_range_30               <- 原始ADC差分
  F组(2): ADmin_Rise, Center_minus_ADmin               <- 原始ADC计算
  G组(1): ADmax_AD2nd                                  <- 0528新增

输出：OUTPUT_DIR/features_v0528.csv
列顺序：Sample_ID, A*4, D*2, E*2, F*2, G*1, 面板温度  共13列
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
INPUT_DIR  = r'F:\温度模型\0601验证-副本'
OUTPUT_DIR = r'F:\温度模型\0601验证-副本\特征0528'
# ======================================================================

ADRISE_STEP = 30    # E组差分步长（秒），与0519保持一致
EMA_PRE     = 20    # E组差分前的预平滑窗口（span）；从10→20，有效压制ADrise高频抖动
EMA_ADMIN   = 5     # F组 Center_minus_ADmin 的 ADmin 预平滑窗口（span=5，约5秒）
BASELINE_N  = 10    # F组 ADmin_Rise 基准行数（取前N行均值作为升温零点）

# ── 列名常量（如原始CSV列名不同，在此修改）──────────────────────────────
TARGET_COL    = '面板温度'
CENTER_AD_COL = '(主)AD7'           # 原始ADC值（中心传感器）
POWER_COL     = '加热功率'
CURRENT_COL   = '电流'              # 电流列（用于P×I特征）
RING_AD_COLS  = ['AD{}'.format(i) for i in range(1, 7)]  # 原始AD1~AD6

def load_csv(path):
    """尝试多种编码读取，校验必要列后返回 DataFrame。"""
    required = [TARGET_COL, CENTER_AD_COL, POWER_COL, CURRENT_COL] + RING_AD_COLS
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
    构建11维特征，返回含 Sample_ID 和目标列的 DataFrame。

    列顺序（13列）：
      Sample_ID | A*4 | D*2 | E*2 | F*2 | G*1 | 面板温度

    参数
    ----
    df        : pd.DataFrame  原始CSV的DataFrame（已通过load_csv校验）
    sample_id : str           样本标识（CSV文件名，不含扩展名）

    返回
    ----
    pd.DataFrame  shape=(len(df), 13)
    """
    feat = pd.DataFrame(index=df.index)
    ra   = df[RING_AD_COLS].values    # shape (N, 6)，6个环形传感器原始ADC值矩阵

    # ── A组精简：热场基准（4维，基于原始ADC值）──────────────────────────────
    # ring_mean   : 6环均值（ADC），绝对热量基准
    # ADmax       : 6环最大值（ADC），最热点绝对热量
    # ADmax_ADmin : 6环极差（ADC），整体热场不均匀度
    # Center_Ring : 中心相对环均值偏差（ADC差值），鼓包核心特征
    ring_mean = ra.mean(axis=1)
    feat['ring_mean']   = ring_mean
    feat['ADmax']       = ra.max(axis=1)
    feat['ADmax_ADmin'] = ra.max(axis=1) - ra.min(axis=1)
    feat['Center_Ring'] = df[CENTER_AD_COL].values - ring_mean

    # ── D组：功率×电流特征（2维）────────────────────────────────────────
    # Power_x_Current : 瞬时功率×电流乘积（W·A），动态刻画偏锅程度
    #   偏锅时电流偏低（0~15A），正常摆放电流正常（0~155A）
    #   乘积随功率调档动态变化，避免了I/P比值为样本内常值的问题
    # PxI_EMA120 : Power_x_Current的120点EMA，捕获低频惯性趋势
    #   加热中途偏锅时EMA从高值缓慢衰减，携带"何时开始偏锅"信息
    pxi = df[POWER_COL].values * df[CURRENT_COL].values
    feat['Power_x_Current'] = pxi
    feat['PxI_EMA120'] = (
        pd.Series(pxi, index=df.index)
        .ewm(span=120, adjust=False).mean().values
    )

    # ── E组：局部升温速率（2维，继承0519设计）──────────────────────────────
    # 方案：先 EMA(span=10) 预平滑 -> 再 diff(30) 计算速率
    # 原因：先平滑再差分，避免在高噪声信号上放大噪声
    # ADrise_max_30  : 30秒内最强方向升温速率，Partial_R2=0.032（全集第3）
    # ADrise_range_30: 30秒内6环升温速率极差，反映瞬时加热不均匀度
    rise_mat = np.zeros((len(df), 6))
    for i in range(6):
        smoothed = pd.Series(ra[:, i], index=df.index).ewm(
            span=EMA_PRE, adjust=False).mean()
        rise_mat[:, i] = smoothed.diff(ADRISE_STEP).fillna(0).values

    feat['ADrise_max_{}'.format(ADRISE_STEP)]   = rise_mat.max(axis=1)
    feat['ADrise_range_{}'.format(ADRISE_STEP)] = (
        rise_mat.max(axis=1) - rise_mat.min(axis=1)
    )

    # ── F组新增：冷端蓄热与热场梯度（2维，来自0426验证）────────────────────
    #
    # ADmin_Rise：冷端从加热起点的累积升温量
    #   定义：min(AD1~AD6) - baseline（baseline = 前BASELINE_N行的ADmin均值）
    #   物理：量化"冷端蓄热历史总量"，与E组完全正交（Pearson<=0.055）
    #         在二阶段尾期（功率已降但底部已蓄热）时独立于瞬时速率特征
    #   注意：baseline按每个样本独立计算（不同周期初始温度不同）
    #   平滑：不加平滑（累积量本身已单调，无高频竞争问题）
    admin_series = pd.Series(ra.min(axis=1), index=df.index)
    n_base       = min(BASELINE_N, len(admin_series))
    baseline_adm = admin_series.iloc[:n_base].mean()
    feat['ADmin_Rise'] = (admin_series - baseline_adm).values

    # Center_minus_ADmin：中心传感器与最冷环形点的瞬时温度梯度
    #   定义：AD7 - smooth_min(AD1~AD6)（无需baseline）
    #   物理：反映"中心到最冷边缘"的极端热场梯度
    #         与Center_Ring互补（Pearson=0.759），但更敏感于偏锅冷侧极端值
    #         与S1_minus_Center正交（Pearson=0.027）：两者分别测热侧和冷侧
    #   平滑：对每路AD先 EMA(EMA_ADMIN=5) 再取 min，消除多路"竞争最小值"抖动
    adm_s = np.column_stack([
        pd.Series(ra[:, i], index=df.index)
        .ewm(span=EMA_ADMIN, adjust=False).mean().values
        for i in range(6)
    ]).min(axis=1)
    feat['Center_minus_ADmin'] = df[CENTER_AD_COL].values - adm_s

    # ── G组新增：热场集中度（1维）────────────────────────────────────────
    # ADmax_AD2nd：ADmax（最高）与第二高AD的差值
    #   正压传感器：ADmax >> AD2nd，差值极大（热量高度集中于单点）
    #   盲区摆放：  ADmax ≈ AD2nd，差值极小（热量分散在两传感器之间）
    #   正常锅：    各AD相近，差值小且绝对值低（无局部热点）
    #   注：直接用原始ADC值排序，不需要平滑
    sorted_ra       = np.sort(ra, axis=1)          # 按行升序排列
    feat['ADmax_AD2nd'] = sorted_ra[:, -1] - sorted_ra[:, -2]

    # ── 目标列 + 来源标记──────────────────────────────────────────────────
    feat[TARGET_COL] = df[TARGET_COL].values
    feat.insert(0, 'Sample_ID', sample_id)

    return feat


# ── 11维特征名列表（与 build_features 保持完全一致）────────────────────────
FEATURE_COLS = [
    'ring_mean', 'ADmax', 'ADmax_ADmin', 'Center_Ring',    # A组(4) 原始ADC
    'Power_x_Current', 'PxI_EMA120',                        # D组(2) P×I
    'ADrise_max_{}'.format(ADRISE_STEP),                    # E组(2) 原始ADC差分
    'ADrise_range_{}'.format(ADRISE_STEP),
    'ADmin_Rise', 'Center_minus_ADmin',                     # F组(2) 原始ADC
    'ADmax_AD2nd',                                          # G组(1) 热场集中度
]

# ── 各特征分组与颜色（用于可视化）──────────────────────────────────────────
_FEAT_COLOR = {
    'ring_mean':                              '#1f77b4',   # A组 蓝系
    'ADmax':                                  '#4499cc',
    'ADmax_ADmin':                            '#66bbee',
    'Center_Ring':                            '#88ddff',
    'Power_x_Current':                        '#2ca02c',   # D组 绿系
    'PxI_EMA120':                             '#98df8a',
    'ADrise_max_{}'.format(ADRISE_STEP):      '#d62728',   # E组 红系
    'ADrise_range_{}'.format(ADRISE_STEP):    '#ff9896',
    'ADmin_Rise':                             '#ff7f0e',   # F组 橙系
    'Center_minus_ADmin':                     '#ffbb78',
    'ADmax_AD2nd':                            '#9467bd',   # G组 紫色
}
_FEAT_GROUP = {
    'ring_mean': 'A组', 'ADmax': 'A组', 'ADmax_ADmin': 'A组', 'Center_Ring': 'A组',
    'Power_x_Current': 'D组', 'PxI_EMA120': 'D组',
    'ADrise_max_{}'.format(ADRISE_STEP):   'E组',
    'ADrise_range_{}'.format(ADRISE_STEP): 'E组',
    'ADmin_Rise': 'F组', 'Center_minus_ADmin': 'F组',
    'ADmax_AD2nd': 'G组(新)',
}


def visualize_verification(path, out_dir):
    """
    生成交互式 HTML 特征区分度验证报告。

    子图1：11维特征 + 面板温度 标准化趋势对比
    子图2：原始物理量（面板温度 / ring_mean / P×I / 新增特征）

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
            '特征与面板温度趋势对比（标准化）  ——  v0528 (11维)',
            '原始物理量：面板温度 / ring_mean(ADC) / P×I / G组新增特征',
        ],
        vertical_spacing=0.12,
        row_heights=[0.55, 0.45],
    )

    # ── 子图1：标准化曲线 ─────────────────────────────────────────────────
    for col in FEATURE_COLS:
        color  = _FEAT_COLOR.get(col, '#888888')
        group  = _FEAT_GROUP.get(col, '')
        is_new = (group == 'G组(新)')
        fig.add_trace(
            go.Scatter(
                x=feat.index,
                y=df_scaled[col],
                name='{} [{}]'.format(col, group),
                line=dict(
                    color=color,
                    width=2.0 if is_new else 1.2,
                    dash='dash' if is_new else 'solid',
                ),
                opacity=1.0 if is_new else 0.75,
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

    # ── 子图2：原始物理量 ─────────────────────────────────────────────────
    sub2_traces = [
        (TARGET_COL,                             '面板温度 (°C)',                   'black',   'solid', 2.5),
        ('ring_mean',                            'ring_mean (ADC)',                 '#1f77b4', 'solid', 1.5),
        ('ADmax',                                'ADmax (ADC)',                     '#4499cc', 'dot',   1.2),
        ('Center_Ring',                          'Center_Ring (ADC差值)',           '#88ddff', 'dash',  1.2),
        ('Power_x_Current',                      'Power_x_Current (W·A)',           '#2ca02c', 'dash',  1.5),
        ('PxI_EMA120',                           'PxI_EMA120 (W·A)',                '#98df8a', 'dot',   1.2),
        ('ADmin_Rise',                           'ADmin_Rise (ADC累积)',            '#ff7f0e', 'solid', 2.0),
        ('Center_minus_ADmin',                   'Center_minus_ADmin (ADC差值)',    '#ffbb78', 'dash',  2.0),
        ('ADmax_AD2nd',                          'ADmax_AD2nd (ADC差值) ★新',      '#9467bd', 'solid', 2.0),
        ('ADrise_max_{}'.format(ADRISE_STEP),    'ADrise_max_30 (ADC/30s)',         '#d62728', 'dot',   1.2),
    ]
    for col, name, color, dash, width in sub2_traces:
        if col in feat.columns:
            fig.add_trace(
                go.Scatter(
                    x=feat.index,
                    y=feat[col],
                    name=name,
                    line=dict(color=color, dash=dash, width=width),
                ),
                row=2, col=1,
            )

    fig.update_layout(
        height=960,
        title_text='特征验证报告 (v0528 11维): {}'.format(basename),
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


# ======================================================================
if __name__ == '__main__':
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print('=' * 65)
    print('特征方案 v0528（11维）')
    print('  A(4): ring_mean, ADmax, ADmax_ADmin, Center_Ring  <- 原始ADC值')
    print('  D(2): Power_x_Current, PxI_EMA120                 <- P×I替代纯Power')
    print('  E(2): ADrise_max_{0}, ADrise_range_{0}  (EMA{1}预平滑,原始ADC差分)'.format(
        ADRISE_STEP, EMA_PRE))
    print('  F(2): ADmin_Rise, Center_minus_ADmin              <- 原始ADC计算')
    print('  G(1): ADmax_AD2nd                                 <- 0528新增：热场集中度')
    print('  输入目录 : ' + INPUT_DIR)
    print('  输出目录 : ' + OUTPUT_DIR)
    print('=' * 65)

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
        if (i + 1) % 20 == 0 or (i + 1) == len(csvs):
            print('[{}/{}] 已处理...'.format(i + 1, len(csvs)))

    if not all_feat_df:
        print('>>> 错误：未能生成任何特征数据，请检查输入文件列名')
        raise SystemExit(1)

    full_df  = pd.concat(all_feat_df, ignore_index=True)
    csv_path = os.path.join(OUTPUT_DIR, 'features_v0528.csv')
    full_df.to_csv(csv_path, index=False, encoding='utf-8-sig')

    print()
    print('-' * 65)
    print('>>> 输出文件 : ' + csv_path)
    print('>>> 数据形状 : {}'.format(full_df.shape))
    print('>>> 列名列表 :')
    NEW_COLS = ('ADmax_AD2nd', 'Power_x_Current', 'PxI_EMA120')
    for j, col in enumerate(full_df.columns):
        tag = '  <- 0528新增/修改' if col in NEW_COLS else ''
        print('      {:02d}. {}{}'.format(j + 1, col, tag))
    if skipped:
        print('\n>>> 跳过文件 ({} 个):'.format(len(skipped)))
        for p in skipped:
            print('      ' + p)
    print('-' * 65)
    print('Done.')

    # ── 可视化：对前3个成功处理的样本生成 HTML 报告 ────────────────────────
    VIZ_DIR     = os.path.join(OUTPUT_DIR, 'viz_reports')
    viz_targets = [p for p in csvs if load_csv(p) is not None][:3]
    if viz_targets:
        print('\n>>> 生成特征可视化报告（前{}个样本）...'.format(len(viz_targets)))
        for p in viz_targets:
            visualize_verification(p, VIZ_DIR)
        print('>>> 可视化 HTML 已保存至: ' + VIZ_DIR)
    else:
        print('>>> 无可用样本用于可视化，跳过。')
