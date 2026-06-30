# -*- coding: utf-8 -*-
"""
精简特征方案 v0525（10维）纯CSV输出 + 交互式HTML可视化
──────────────────────────────────────────────────────────────
基于 v0519-E2（8维）+ 特征候选综合分析套件 v0525 全量实验结论：
  新增2维，来自 0426 实验体系的数据驱动验证：

  新增 #9  ADmin_Rise（0426 S7_Rise）
    - LGBM_Imp=0.613，Partial_R2=0.014，VIF=21.9
    - 与E组（ADrise_max_30/range_30）Pearson<=0.055，完全正交
    - 物理含义：冷端（最低环形传感器）从加热起点的累积升温量，
      捕获"锅底蓄热总量"信息，在二阶段尾期低功率高蓄热场景有独立贡献

  新增 #10 Center_minus_ADmin（0426 Center_minus_S7）
    - LGBM_Imp=0.710，Partial_R2=0.000（纯非线性贡献）
    - Pearson(Center_Ring)=0.759（互补而不冗余）
    - Pearson(S1_minus_Center)=0.027（与偏锅热端测量正交）
    - 物理含义：中心传感器与最冷环形点的温度梯度，
      在偏锅+鼓包复合场景下比Center_Ring更能感知极端不均匀热场

不加入的候选及原因（详见特征分析报告03/04）：
  ring_median          : Pearson(ring_mean)=0.940，二选一留ring_mean
  ADmax_excess         : 精确等于ADmax-ring_median（mean_err=0），与ADmax_ADmin Pearson=0.989
  S1_minus_Center      : Pearson(ADmax_ADmin)=0.953，VIF=118
  Ring_Std             : Pearson(ADmax_ADmin)=0.997，VIF=321
  S1_Rise/Center_Rise  : 与ADmin_Rise Pearson=0.661/0.836，VIF更高（35/38 vs 22）
  Power_RollingSum_60s : Pearson(PW_EMA120)=0.955，LGBM更低（0.368 vs 0.443）
  ip_ratio系列         : 样本级常数，within-sample partial R2<=1e-6

最终10维特征：
  A组精简(4): ring_mean, ADmax, ADmax_ADmin, Center_Ring
  D组(2):     Power, PW_EMA120
  E组(2):     ADrise_max_30, ADrise_range_30      <- 继承0519（EMA预平滑）
  F组新增(2): ADmin_Rise, Center_minus_ADmin      <- 来自0426验证

输出：OUTPUT_DIR/features_v0525.csv
列顺序：Sample_ID, A*4, D*2, E*2, F*2, 面板温度  共12列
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
INPUT_DIR  = r'F:\温度模型\面板温度实验数据汇总\5月数据汇总'
OUTPUT_DIR = r'F:\温度模型\面板温度实验数据汇总\5月数据汇总\特征0525'
# ======================================================================

ADRISE_STEP = 30    # E组差分步长（秒），与0519保持一致
EMA_PRE     = 20    # E组差分前的预平滑窗口（span）；从10→20，有效压制ADrise高频抖动
EMA_ADMIN   = 5     # F组 Center_minus_ADmin 的 ADmin 预平滑窗口（span=5，约5秒）
BASELINE_N  = 10    # F组 ADmin_Rise 基准行数（取前N行均值作为升温零点）

# ── 列名常量（如原始CSV列名不同，在此修改）──────────────────────────────
TARGET_COL = '面板温度'
CENTER_COL = '(主)AD7_温度'
POWER_COL  = '加热功率'
RING_COLS  = ['AD{}_温度'.format(i) for i in range(1, 7)]


def load_csv(path):
    """尝试多种编码读取，校验必要列后返回 DataFrame。"""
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
    构建10维特征，返回含 Sample_ID 和目标列的 DataFrame。

    列顺序（12列）：
      Sample_ID | A*4 | D*2 | E*2 | F*2 | 面板温度

    参数
    ----
    df        : pd.DataFrame  原始CSV的DataFrame（已通过load_csv校验）
    sample_id : str           样本标识（CSV文件名，不含扩展名）

    返回
    ----
    pd.DataFrame  shape=(len(df), 12)
    """
    feat = pd.DataFrame(index=df.index)
    ra   = df[RING_COLS].values    # shape (N, 6)，6个环形传感器温度矩阵

    # ── A组精简：背景温度基准（4维）────────────────────────────────────────
    # ring_mean   : 6环均值，绝对温度基准，Cohen_d=1.357（全集第2高）
    # ADmax       : 6环最大值，最热点绝对温度，Cohen_d=1.372（全集第1高）
    # ADmax_ADmin : 6环极差，偏锅程度直接量化，Cohen_d=1.240
    # Center_Ring : 中心相对环均值偏差，LGBM_Imp=0.657，鼓包核心特征
    ring_mean = ra.mean(axis=1)
    feat['ring_mean']   = ring_mean
    feat['ADmax']       = ra.max(axis=1)
    feat['ADmax_ADmin'] = ra.max(axis=1) - ra.min(axis=1)
    feat['Center_Ring'] = df[CENTER_COL].values - ring_mean

    # ── D组：功率特征（2维）──────────────────────────────────────────────
    # Power     : 瞬时功率，VIF=3.0（独立性最好），反映当前加热强度
    # PW_EMA120 : 功率120点EMA，LGBM_Imp=0.443，反映功率惯性/低频趋势
    feat['Power']     = df[POWER_COL].values
    feat['PW_EMA120'] = (
        pd.Series(df[POWER_COL].values, index=df.index)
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
    feat['Center_minus_ADmin'] = df[CENTER_COL].values - adm_s

    # ── 目标列 + 来源标记──────────────────────────────────────────────────
    feat[TARGET_COL] = df[TARGET_COL].values
    feat.insert(0, 'Sample_ID', sample_id)

    return feat


# ── 10维特征名列表（与 build_features 保持完全一致）────────────────────────
FEATURE_COLS = [
    'ring_mean', 'ADmax', 'ADmax_ADmin', 'Center_Ring',    # A组(4)
    'Power', 'PW_EMA120',                                   # D组(2)
    'ADrise_max_{}'.format(ADRISE_STEP),                    # E组(2)
    'ADrise_range_{}'.format(ADRISE_STEP),
    'ADmin_Rise', 'Center_minus_ADmin',                     # F组新增(2)
]

# ── 各特征分组与颜色（用于可视化）──────────────────────────────────────────
_FEAT_COLOR = {
    'ring_mean':                              '#1f77b4',   # A组 蓝系
    'ADmax':                                  '#4499cc',
    'ADmax_ADmin':                            '#66bbee',
    'Center_Ring':                            '#88ddff',
    'Power':                                  '#2ca02c',   # D组 绿系
    'PW_EMA120':                              '#98df8a',
    'ADrise_max_{}'.format(ADRISE_STEP):      '#d62728',   # E组 红系
    'ADrise_range_{}'.format(ADRISE_STEP):    '#ff9896',
    'ADmin_Rise':                             '#ff7f0e',   # F组 橙系
    'Center_minus_ADmin':                     '#ffbb78',
}
_FEAT_GROUP = {
    'ring_mean': 'A组', 'ADmax': 'A组', 'ADmax_ADmin': 'A组', 'Center_Ring': 'A组',
    'Power':     'D组', 'PW_EMA120': 'D组',
    'ADrise_max_{}'.format(ADRISE_STEP):   'E组',
    'ADrise_range_{}'.format(ADRISE_STEP): 'E组',
    'ADmin_Rise': 'F组(新)', 'Center_minus_ADmin': 'F组(新)',
}


def visualize_verification(path, out_dir):
    """
    生成交互式 HTML 特征区分度验证报告。

    子图1：10维特征 + 面板温度 标准化趋势对比
    子图2：原始物理量（面板温度 / ring_mean / Power / 新增F组特征）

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
            '特征与面板温度趋势对比（标准化）  ——  v0525 (10维)',
            '原始物理量：面板温度 / ring_mean / Power / F组新增特征',
        ],
        vertical_spacing=0.12,
        row_heights=[0.55, 0.45],
    )

    # ── 子图1：标准化曲线 ─────────────────────────────────────────────────
    for col in FEATURE_COLS:
        color  = _FEAT_COLOR.get(col, '#888888')
        group  = _FEAT_GROUP.get(col, '')
        is_new = (group == 'F组(新)')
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
        (TARGET_COL,                             '面板温度 (°C)',                'black',   'solid', 2.5),
        ('ring_mean',                            'ring_mean (°C)',               '#1f77b4', 'solid', 1.5),
        ('ADmax',                                'ADmax (°C)',                   '#4499cc', 'dot',   1.2),
        ('Center_Ring',                          'Center_Ring (°C)',             '#88ddff', 'dash',  1.2),
        ('Power',                                'Power (W)',                    '#2ca02c', 'dash',  1.5),
        ('PW_EMA120',                            'PW_EMA120 (W)',                '#98df8a', 'dot',   1.2),
        ('ADmin_Rise',                           'ADmin_Rise (°C) ★新',         '#ff7f0e', 'solid', 2.0),
        ('Center_minus_ADmin',                   'Center_minus_ADmin (°C) ★新', '#ffbb78', 'dash',  2.0),
        ('ADrise_max_{}'.format(ADRISE_STEP),    'ADrise_max_30 (°C/30s)',       '#d62728', 'dot',   1.2),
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
        title_text='特征验证报告 (v0525 10维): {}'.format(basename),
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
    print('精简特征方案 v0525（10维 = 0519 8维 + F组新增2维）')
    print('  A(4): ring_mean, ADmax, ADmax_ADmin, Center_Ring')
    print('  D(2): Power, PW_EMA120')
    print('  E(2): ADrise_max_{0}, ADrise_range_{0}  (EMA{1}预平滑)'.format(
        ADRISE_STEP, EMA_PRE))
    print('  F(2): ADmin_Rise, Center_minus_ADmin     <- 0525新增')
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
    csv_path = os.path.join(OUTPUT_DIR, 'features_v0525.csv')
    full_df.to_csv(csv_path, index=False, encoding='utf-8-sig')

    print()
    print('-' * 65)
    print('>>> 输出文件 : ' + csv_path)
    print('>>> 数据形状 : {}'.format(full_df.shape))
    print('>>> 列名列表 :')
    for j, col in enumerate(full_df.columns):
        tag = '  <- 0525新增' if col in ('ADmin_Rise', 'Center_minus_ADmin') else ''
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
