# -*- coding: utf-8 -*-
"""
特征重要性分析脚本 v0528（11维）
══════════════════════════════════════════════════════════════════
输入：
  F:\温度模型\面板温度实验数据汇总\5月数据汇总\特征0528\features_v0528.csv
  （13列：Sample_ID + 11维特征 + 面板温度，共 536076 行）

输出目录：
  F:\温度模型\面板温度实验数据汇总\5月数据汇总\特征0528\feature_analysis_v0528\

产出文件：
  01_pearson_heatmap.html     Pearson相关系数热图（特征×特征 + 与目标）
  02_mi_bar.html              互信息条形图（各特征与目标的非线性相关度）
  03_vif_report.csv           VIF多重共线性报告
  04_contribution_report.csv  综合贡献度：Partial R² + LGBM importance + Cohen's d
  05_contribution_bar.html    综合贡献度可视化（横向对比条形图）
  06_noise_*.html             3个典型样本时序检查（正常/偏锅/盲区各1）

分析维度说明：
  Pearson          : 线性相关，快速识别冗余对（R²>0.90 → 高度冗余）
  互信息(MI)       : 非线性相关，补充Pearson看不到的非线性依赖
  VIF              : 多重共线性，VIF>10严重，5~10中等
  Partial R²       : 控制其他10维后，该特征对目标的独立线性增量
  LGBM Importance  : 基于树的特征重要性，捕获非线性+交叉效应
  Cohen's d        : 偏锅 vs 正常锅的区分能力
══════════════════════════════════════════════════════════════════
"""

import os
import sys
import logging
import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_regression

warnings.filterwarnings('ignore')

# ── LightGBM 自动安装兜底 ─────────────────────────────────────────
try:
    import lightgbm as lgb
    _HAS_LGB = True
except ImportError:
    print('正在安装 lightgbm ...')
    os.system('pip install lightgbm')
    try:
        import lightgbm as lgb
        _HAS_LGB = True
    except ImportError:
        _HAS_LGB = False
        print('WARNING: lightgbm 安装失败，将跳过 LGBM Importance')

# ── Plotly 自动安装兜底 ───────────────────────────────────────────
try:
    import plotly.graph_objects as go
    import plotly.express as px
    from plotly.subplots import make_subplots
except ImportError:
    print('正在安装 plotly ...')
    os.system('pip install plotly')
    import plotly.graph_objects as go
    import plotly.express as px
    from plotly.subplots import make_subplots

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ======================================================================
#  ★★★  配置区  ★★★
# ======================================================================
FEAT_CSV   = r'F:\温度模型\面板温度实验数据汇总\5月数据汇总\特征0528\features_v0528.csv'
OUTPUT_DIR = r'F:\温度模型\面板温度实验数据汇总\5月数据汇总\特征0528\feature_analysis_v0528'
# ======================================================================

TARGET_COL = '面板温度'

FEATURE_COLS = [
    'ring_mean', 'ADmax', 'ADmax_ADmin', 'Center_Ring',    # A组(4)
    'Power_x_Current', 'PxI_EMA120',                        # D组(2)
    'ADrise_max_30', 'ADrise_range_30',                     # E组(2)
    'ADmin_Rise', 'Center_minus_ADmin',                     # F组(2)
    'ADmax_AD2nd',                                          # G组(1)
]

# 偏锅标签关键词（文件名匹配）
PIAN_KEYWORDS = ['偏锅', '大偏锅', '中心偏锅']

# 抽样比例（数据量大，全量VIF/partialR²很慢，按比例抽样）
SAMPLE_FRAC = 0.3   # 30%抽样用于计算密集分析（约16万行，足够统计可靠）
LGBM_FRAC   = 0.2   # LGBM单独用20%（约10万行，训练快且稳定）

# 噪声检查：选取的典型样本关键词（优先匹配）
NOISE_SAMPLE_KEYWORDS = ['偏锅', '正常锅', '盲区']


# ======================================================================
#  工具函数
# ======================================================================

def partial_r2(df, candidate_col, base_cols, target_col):
    """
    计算 candidate_col 对 target_col 的 partial R²：
    在 base_cols 已解释的残差上，candidate_col 能再解释多少。
    """
    sub = df[base_cols + [candidate_col, target_col]].dropna()
    if len(sub) < 200:
        return np.nan
    X_base = sub[base_cols].values
    X_cand = sub[[candidate_col]].values
    y      = sub[target_col].values
    sc = StandardScaler()
    reg_base = LinearRegression().fit(sc.fit_transform(X_base), y)
    resid    = y - reg_base.predict(sc.transform(X_base))
    sc2 = StandardScaler()
    reg_cand = LinearRegression().fit(sc2.fit_transform(X_cand), resid)
    resid2   = resid - reg_cand.predict(sc2.transform(X_cand))
    ss0 = np.sum(resid ** 2)
    if ss0 < 1e-12:
        return 0.0
    return float((ss0 - np.sum(resid2 ** 2)) / ss0)


def cohen_d(g1, g2):
    """Cohen's d 效应量"""
    n1, n2 = len(g1), len(g2)
    if n1 < 2 or n2 < 2:
        return np.nan
    sp = np.sqrt(((n1 - 1) * np.var(g1, ddof=1) +
                  (n2 - 1) * np.var(g2, ddof=1)) / (n1 + n2 - 2))
    return 0.0 if sp < 1e-12 else float(abs(np.mean(g1) - np.mean(g2)) / sp)


def vif_simple(df, cols):
    """简化VIF：对每个特征用其余特征做线性回归，返回 VIF = 1/(1-R²)"""
    result = {}
    sub = df[cols].dropna()
    sc  = StandardScaler()
    X   = sc.fit_transform(sub.values)
    for i, col in enumerate(cols):
        X_others = np.delete(X, i, axis=1)
        r2 = LinearRegression().fit(X_others, X[:, i]).score(X_others, X[:, i])
        result[col] = round(1.0 / (1.0 - r2) if r2 < 1.0 else np.inf, 2)
    return result


def lgbm_importance(df, feature_cols, target_col, sample_frac=1.0, seed=42):
    """
    用 LightGBM 回归训练，返回特征重要性字典（gain归一化）。
    sample_frac: 抽样比例（大数据集加速用）
    """
    if not _HAS_LGB:
        return {c: np.nan for c in feature_cols}
    sub = df[feature_cols + [target_col]].dropna()
    if sample_frac < 1.0:
        sub = sub.sample(frac=sample_frac, random_state=seed)
    X = sub[feature_cols].values
    y = sub[target_col].values
    model = lgb.LGBMRegressor(
        n_estimators=300, learning_rate=0.05,
        num_leaves=63, min_child_samples=50,
        subsample=0.8, colsample_bytree=0.8,
        random_state=seed, n_jobs=-1, verbose=-1,
    )
    model.fit(X, y)
    imp = model.booster_.feature_importance(importance_type='gain')
    total = imp.sum()
    return {c: float(imp[i] / total) if total > 0 else 0.0
            for i, c in enumerate(feature_cols)}


def pearson_and_mi(df, feature_cols, target_col, sample_frac=1.0, seed=42):
    """
    计算每个特征与目标的 Pearson 相关系数 及 互信息（归一化）。
    返回两个字典: (pearson_dict, mi_dict)
    """
    sub = df[feature_cols + [target_col]].dropna()
    if sample_frac < 1.0:
        sub = sub.sample(frac=sample_frac, random_state=seed)
    pearson = {c: float(sub[c].corr(sub[target_col])) for c in feature_cols}
    mi_raw = mutual_info_regression(sub[feature_cols].values, sub[target_col].values,
                                    random_state=seed)
    mi_total = mi_raw.sum()
    mi = {c: float(mi_raw[i] / mi_total) if mi_total > 0 else 0.0
          for i, c in enumerate(feature_cols)}
    return pearson, mi


def pairwise_pearson_matrix(df, cols):
    """返回 Pearson 相关系数矩阵（DataFrame）"""
    return df[cols].corr()


# ======================================================================
#  报告函数
# ======================================================================

def report_01_pearson(df, feature_cols, target_col, out_dir):
    """01: 特征×特征 Pearson 热图（含与目标列的相关）"""
    all_cols = feature_cols + [target_col]
    corr = df[all_cols].corr().round(3)

    # 颜色刻度：-1(蓝) ~ 0(白) ~ 1(红)
    fig = go.Figure(go.Heatmap(
        z=corr.values,
        x=corr.columns.tolist(),
        y=corr.index.tolist(),
        colorscale='RdBu_r',
        zmin=-1, zmax=1,
        text=corr.values.round(2),
        texttemplate='%{text}',
        textfont=dict(size=10),
        colorbar=dict(title='Pearson r'),
    ))
    fig.update_layout(
        title='01 Pearson 相关系数热图（v0528 11维 + 目标）',
        width=900, height=820,
        xaxis=dict(tickangle=-40),
    )
    path = os.path.join(out_dir, '01_pearson_heatmap.html')
    fig.write_html(path)
    logger.info('01 Pearson 热图已保存: ' + path)

    # 同时打印高共线对（|r| > 0.85）
    print('\n[01] 高共线特征对（|Pearson r| > 0.85，仅特征×特征）:')
    found = False
    for i in range(len(feature_cols)):
        for j in range(i + 1, len(feature_cols)):
            r = corr.loc[feature_cols[i], feature_cols[j]]
            if abs(r) > 0.85:
                print(f'  {feature_cols[i]:25s} <-> {feature_cols[j]:25s}  r = {r:+.3f}')
                found = True
    if not found:
        print('  无高共线对（所有特征对 |r| <= 0.85）✓')


def report_02_mi(pearson_dict, mi_dict, out_dir):
    """02: 互信息 vs Pearson 双条形图（各特征与目标）"""
    cols   = list(pearson_dict.keys())
    p_vals = [abs(pearson_dict[c]) for c in cols]
    m_vals = [mi_dict[c] for c in cols]

    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=['|Pearson r| 与目标', '互信息(MI)归一化 与目标'])
    fig.add_trace(go.Bar(x=cols, y=p_vals, name='|Pearson r|',
                         marker_color='#1f77b4'), row=1, col=1)
    fig.add_trace(go.Bar(x=cols, y=m_vals, name='MI(归一化)',
                         marker_color='#ff7f0e'), row=1, col=2)
    fig.update_layout(
        title='02 特征与目标相关性（线性 vs 非线性）v0528',
        height=480, showlegend=False,
    )
    fig.update_xaxes(tickangle=-40)
    path = os.path.join(out_dir, '02_mi_bar.html')
    fig.write_html(path)
    logger.info('02 互信息条形图已保存: ' + path)

    print('\n[02] 特征与目标相关性（|Pearson r| / MI归一化）:')
    print(f'  {"特征":30s}  |r|      MI(norm)')
    for c in cols:
        print(f'  {c:30s}  {abs(pearson_dict[c]):.4f}   {mi_dict[c]:.4f}')


def report_03_vif(vif_dict, out_dir):
    """03: VIF 报告（CSV + 控制台）"""
    rows = [{'特征': k, 'VIF': v,
             '判断': '严重共线' if v > 10 else ('中等共线' if v > 5 else '正常')}
            for k, v in vif_dict.items()]
    df_vif = pd.DataFrame(rows).sort_values('VIF', ascending=False)
    path = os.path.join(out_dir, '03_vif_report.csv')
    df_vif.to_csv(path, index=False, encoding='utf-8-sig')
    logger.info('03 VIF 报告已保存: ' + path)

    print('\n[03] VIF 多重共线性报告:')
    print(f'  {"特征":30s}  VIF       判断')
    for _, row in df_vif.iterrows():
        flag = '  ⚠️' if row['VIF'] > 10 else ('  ⚡' if row['VIF'] > 5 else '  ✓')
        print(f'  {row["特征"]:30s}  {row["VIF"]:8.2f}  {row["判断"]}{flag}')


def report_04_contribution(df, feature_cols, target_col, vif_dict,
                            pearson_dict, mi_dict, lgbm_dict,
                            sample_frac, out_dir):
    """04: 综合贡献度 CSV（Partial R² + LGBM + Cohen's d + Pearson + MI + VIF）"""
    df_s = df.sample(frac=sample_frac, random_state=42) if sample_frac < 1.0 else df

    # 偏锅标签
    df_s = df_s.copy()
    df_s['_is_pian'] = df_s['Sample_ID'].str.contains(
        '|'.join(PIAN_KEYWORDS), na=False).astype(int)
    g_pian   = df_s[df_s['_is_pian'] == 1]
    g_normal = df_s[df_s['_is_pian'] == 0]
    n_pian, n_norm = len(g_pian), len(g_normal)
    print(f'\n[04] 偏锅行: {n_pian}, 正常行: {n_norm}')

    rows = []
    base_all = feature_cols  # partial R² base = 其余10个特征
    for col in feature_cols:
        base = [c for c in feature_cols if c != col]
        pr2  = partial_r2(df_s, col, base, target_col)
        cd   = cohen_d(g_pian[col].dropna().values,
                       g_normal[col].dropna().values)
        rows.append({
            '特征':         col,
            'Partial_R2':   round(pr2, 6)   if not np.isnan(pr2) else np.nan,
            'LGBM_Imp':     round(lgbm_dict.get(col, np.nan), 6),
            'Pearson_r':    round(pearson_dict.get(col, np.nan), 4),
            'MI_norm':      round(mi_dict.get(col, np.nan), 4),
            "Cohen's_d":    round(cd, 4)    if not np.isnan(cd) else np.nan,
            'VIF':          vif_dict.get(col, np.nan),
        })

    df_rep = pd.DataFrame(rows).sort_values('LGBM_Imp', ascending=False)
    path = os.path.join(out_dir, '04_contribution_report.csv')
    df_rep.to_csv(path, index=False, encoding='utf-8-sig')
    logger.info('04 综合贡献度报告已保存: ' + path)

    print('\n[04] 综合贡献度报告（按LGBM重要性排序）:')
    hdr = f'  {"特征":30s}  PartialR2   LGBM_Imp  Pearson_r  MI_norm  CohenD    VIF'
    print(hdr)
    print('  ' + '-' * (len(hdr) - 2))
    for _, r in df_rep.iterrows():
        cd_key = "Cohen's_d"
        print(f'  {r["特征"]:30s}  {r["Partial_R2"]:9.6f}  '
              f'{r["LGBM_Imp"]:9.6f}  {r["Pearson_r"]:+.4f}  '
              f'{r["MI_norm"]:.4f}   {r[cd_key]:.4f}   {r["VIF"]}')

    return df_rep


def report_05_bar(df_rep, out_dir):
    """05: 综合贡献度可视化横向对比条形图"""
    cols  = df_rep['特征'].tolist()
    metrics = ['Partial_R2', 'LGBM_Imp', 'MI_norm']
    colors  = ['#1f77b4', '#ff7f0e', '#2ca02c']
    labels  = ['Partial R²', 'LGBM Importance', 'MI(归一化)']

    fig = make_subplots(rows=1, cols=3, subplot_titles=labels,
                        shared_yaxes=True)
    for i, (metric, color, label) in enumerate(zip(metrics, colors, labels)):
        vals = df_rep.set_index('特征').reindex(cols)[metric].fillna(0).tolist()
        fig.add_trace(
            go.Bar(y=cols, x=vals, orientation='h',
                   name=label, marker_color=color, showlegend=False),
            row=1, col=i + 1,
        )
    # Cohen's d 单独第四子图
    fig2 = go.Figure()
    cd_vals = df_rep.set_index('特征').reindex(cols)["Cohen's_d"].fillna(0).tolist()
    fig2.add_trace(go.Bar(y=cols, x=cd_vals, orientation='h',
                          marker_color='#d62728', name="Cohen's d"))
    fig2.update_layout(title="Cohen's d 偏锅区分度", height=420,
                       xaxis_title="Cohen's d")

    fig.update_layout(
        title="05 综合贡献度对比（v0528 11维特征）",
        height=450, width=1100,
    )
    path1 = os.path.join(out_dir, '05_contribution_bar.html')
    path2 = os.path.join(out_dir, '05b_cohens_d_bar.html')
    fig.write_html(path1)
    fig2.write_html(path2)
    logger.info('05 贡献度条形图已保存: ' + path1)
    logger.info('05b Cohen\'s d 条形图已保存: ' + path2)


def report_06_noise(df, feature_cols, target_col, out_dir):
    """06: 典型样本时序检查（选3个：正常/偏锅/其他）"""
    sample_ids = df['Sample_ID'].unique().tolist()

    # 按关键词优先顺序选3个不重复样本
    chosen = []
    for kw in NOISE_SAMPLE_KEYWORDS:
        for sid in sample_ids:
            if kw in sid and sid not in chosen:
                chosen.append(sid)
                break
    # 补足到3个
    for sid in sample_ids:
        if len(chosen) >= 3:
            break
        if sid not in chosen:
            chosen.append(sid)

    from sklearn.preprocessing import StandardScaler as _SS
    _GROUP_COLOR = {
        'ring_mean': '#1f77b4', 'ADmax': '#4499cc',
        'ADmax_ADmin': '#66bbee', 'Center_Ring': '#88ddff',
        'Power_x_Current': '#2ca02c', 'PxI_EMA120': '#98df8a',
        'ADrise_max_30': '#d62728', 'ADrise_range_30': '#ff9896',
        'ADmin_Rise': '#ff7f0e', 'Center_minus_ADmin': '#ffbb78',
        'ADmax_AD2nd': '#9467bd',
    }
    for sid in chosen:
        sub = df[df['Sample_ID'] == sid].reset_index(drop=True)
        if sub.empty:
            continue
        sc = _SS()
        scaled = sc.fit_transform(sub[feature_cols + [target_col]])
        df_sc = pd.DataFrame(scaled, columns=feature_cols + [target_col])

        fig = go.Figure()
        for col in feature_cols:
            fig.add_trace(go.Scatter(
                x=sub.index, y=df_sc[col], name=col,
                line=dict(color=_GROUP_COLOR.get(col, '#888'), width=1.2),
                opacity=0.75,
            ))
        fig.add_trace(go.Scatter(
            x=sub.index, y=df_sc[target_col], name='面板温度 ★',
            line=dict(color='black', width=2.5),
        ))
        fig.update_layout(
            title=f'06 时序检查（标准化）: {sid}',
            height=460,
            legend=dict(x=1.01, y=1),
        )
        safe_name = sid[:60].replace('\\', '_').replace('/', '_')
        path = os.path.join(out_dir, f'06_noise_{safe_name}.html')
        fig.write_html(path)
        logger.info('06 时序报告已保存: ' + path)


# ======================================================================
#  主流程
# ======================================================================

def sep(title):
    print('\n' + '═' * 70)
    print(f'  {title}')
    print('═' * 70)


def main():
    sep('特征重要性综合分析 v0528（11维）')

    # ── 1. 加载数据 ────────────────────────────────────────────────
    logger.info('加载特征文件: ' + FEAT_CSV)
    df = pd.read_csv(FEAT_CSV)
    logger.info(f'原始 shape: {df.shape}')

    # 校验列完整性
    missing = [c for c in FEATURE_COLS + [TARGET_COL, 'Sample_ID']
               if c not in df.columns]
    if missing:
        print(f'>>> 错误: 缺少列 {missing}，请检查 FEAT_CSV 路径或重新生成特征文件')
        raise SystemExit(1)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ── 2. 抽样子集（用于耗时计算）────────────────────────────────
    df_s30 = df.sample(frac=SAMPLE_FRAC, random_state=42)
    df_s20 = df.sample(frac=LGBM_FRAC,   random_state=42)
    logger.info(f'30%抽样: {len(df_s30)} 行，20%抽样: {len(df_s20)} 行')

    # ── 3. Pearson & MI（用30%抽样）───────────────────────────────
    sep('计算 Pearson + 互信息')
    pearson_dict, mi_dict = pearson_and_mi(df_s30, FEATURE_COLS, TARGET_COL)

    # ── 4. VIF（用30%抽样）────────────────────────────────────────
    sep('计算 VIF')
    vif_dict = vif_simple(df_s30, FEATURE_COLS)

    # ── 5. LGBM Importance（用20%抽样）────────────────────────────
    sep('计算 LGBM Importance')
    lgbm_dict = lgbm_importance(df_s20, FEATURE_COLS, TARGET_COL)
    if _HAS_LGB:
        print('  LGBM 重要性（gain归一化）:')
        for c, v in sorted(lgbm_dict.items(), key=lambda x: -x[1]):
            print(f'    {c:30s}: {v:.6f}')

    # ── 6. 生成各报告 ──────────────────────────────────────────────
    sep('01 Pearson 热图')
    report_01_pearson(df_s30, FEATURE_COLS, TARGET_COL, OUTPUT_DIR)

    sep('02 互信息条形图')
    report_02_mi(pearson_dict, mi_dict, OUTPUT_DIR)

    sep('03 VIF 报告')
    report_03_vif(vif_dict, OUTPUT_DIR)

    sep('04 综合贡献度报告')
    df_rep = report_04_contribution(
        df_s30, FEATURE_COLS, TARGET_COL,
        vif_dict, pearson_dict, mi_dict, lgbm_dict,
        sample_frac=1.0,   # df_s30 已经是抽样结果，不再二次抽样
        out_dir=OUTPUT_DIR,
    )

    sep('05 贡献度可视化')
    report_05_bar(df_rep, OUTPUT_DIR)

    sep('06 时序噪声检查')
    report_06_noise(df, FEATURE_COLS, TARGET_COL, OUTPUT_DIR)

    # ── 7. 判断参考 ────────────────────────────────────────────────
    sep('综合判断参考阈值')
    print("""
  [共线性]   Pearson |r| > 0.90  → 高度冗余对，考虑去掉一个
             VIF > 10             → 严重共线性
             VIF 5~10             → 中等共线性，酌情保留
             VIF < 5              → 无明显共线性 ✓

  [独立贡献] Partial R² > 0.010   → 有独立线性增量，建议保留
             Partial R² < 0.003   → 增量可忽略，可去除

  [重要性]   LGBM_Imp > 0.10      → 强特征
             LGBM_Imp 0.05~0.10   → 中等特征
             LGBM_Imp < 0.03      → 弱特征，考虑去除

  [区分能力] Cohen's d > 0.8      → 强偏锅区分力
             Cohen's d 0.5~0.8    → 中等
             Cohen's d < 0.2      → 弱，作为偏锅检测特征意义有限
  """)

    sep('完成')
    print(f'  输出目录: {OUTPUT_DIR}')
    print('  产出文件:')
    for f in sorted(os.listdir(OUTPUT_DIR)):
        print(f'    {f}')
    print('\nDone.')


if __name__ == '__main__':
    main()
