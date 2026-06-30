# -*- coding: utf-8 -*-
# Option D: ??????????? ???? ???????????? max_gap / ADmax_excess
# ?????: F:/??????/????????????????/??????????-????
# ??????: D:/MyData/prdk/Downloads/???????0508-????/
import os, glob
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib import rcParams
from scipy.stats import kurtosis as sp_kurtosis

rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
rcParams['axes.unicode_minus'] = False

# ???? ???? ????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????
T    = chr(0x6e29)+chr(0x5ea6)
PW   = chr(0x52a0)+chr(0x70ed)+chr(0x529f)+chr(0x7387)
LB   = chr(0x9762)+chr(0x677f)+T          # ??????
CT   = chr(0x28)+chr(0x4e3b)+chr(0x29)+'AD7_'+T   # (??)AD7_???
RINGS = ['AD'+str(i)+'_'+T for i in range(1,7)]   # AD1_??? ~ AD6_???
ROOT = ('F:/'+chr(0x6e29)+chr(0x5ea6)+chr(0x6a21)+chr(0x578b)+'/'
       +chr(0x9762)+chr(0x677f)+chr(0x6e29)+chr(0x5ea6)+chr(0x5b9e)+chr(0x9a8c)
       +chr(0x6570)+chr(0x636e)+chr(0x6c47)+chr(0x603b)+'/'
       +chr(0x4e94)+chr(0x6708)+chr(0x65b0)+chr(0x6570)+chr(0x636e)+'-'+chr(0x526f)+chr(0x672c))
DD   = ('D:/MyData/prdk/Downloads/'
       +chr(0x8f6f)+chr(0x4ef6)+chr(0x9a8c)+chr(0x8bc1)+'0508-'+chr(0x526f)+chr(0x672c))
os.makedirs(DD, exist_ok=True)

# ???? ??????? ????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????
def load_csv(path):
    for enc in ['utf-8', 'utf-8-sig', 'gbk', 'gb18030']:
        try:
            df = pd.read_csv(path, encoding=enc)
            if LB in df.columns and all(c in df.columns for c in RINGS) and CT in df.columns:
                return df
        except Exception:
            continue
    return None

# ???? Option D ????????? ??????????????????????????????????????????????????????????????????????????????????????????????????????
def build_features_D(df):
    feat = pd.DataFrame(index=df.index)
    ra   = df[RINGS].values          # shape (N, 6)

    # A??: ??????????
    ring_mean   = ra.mean(axis=1)
    ring_median = np.median(ra, axis=1)
    feat['ring_mean']    = ring_mean
    feat['ring_median']  = ring_median
    feat['ADmax']        = ra.max(axis=1)
    feat['ADmin']        = ra.min(axis=1)
    feat['ADmax_ADmin']  = ra.max(axis=1) - ra.min(axis=1)
    feat['Ring_Std']     = ra.std(axis=1)
    feat[CT]             = df[CT]
    feat['Center_Ring']  = df[CT].values - ring_mean

    # B??: ???? (???mean)
    for i in range(6):
        feat['AD'+str(i+1)+'_res'] = ra[:, i] - ring_mean

    # E??: ?????????? (NEW)
    # E1: ADmax?????????????????
    feat['ADmax_excess']     = ra.max(axis=1) - ring_median
    # E2: ???????????? ???? ?????????
    sorted_ra = np.sort(ra, axis=1)[:, ::-1]
    feat['max_gap']          = sorted_ra[:, 0] - sorted_ra[:, 1]
    # E3: ????????? = max??????? / ?????????????
    res_from_median = ra - ring_median[:, None]
    sq_sum = (res_from_median**2).sum(axis=1).clip(1e-6)
    feat['hotspot_dominance'] = (res_from_median.max(axis=1)**2) / sq_sum
    # E4: ??????
    feat['res_kurtosis'] = [float(sp_kurtosis(row)) for row in res_from_median]
    # E5: mean - median (mean??????????gap???)
    feat['mean_median_gap']  = ring_mean - ring_median

    # C??: ????????
    feat[PW]          = df[PW]
    feat['PW_EMA120'] = df[PW].ewm(span=120, adjust=False).mean()

    # D??: dT5 ?????
    rm_s = pd.Series(ring_mean, index=df.index)
    feat['ring_mean_dT5']     = rm_s.diff(5).fillna(0)
    feat['AD7_dT5']           = df[CT].diff(5).fillna(0)
    feat['Center_Ring_dT5']   = feat['Center_Ring'].diff(5).fillna(0)
    feat['Ring_Std_dT5']      = feat['Ring_Std'].diff(5).fillna(0)
    feat['PW_dT5']            = df[PW].diff(5).fillna(0)
    feat['ADmax_excess_dT5']  = feat['ADmax_excess'].diff(5).fillna(0)
    feat['max_gap_dT5']       = feat['max_gap'].diff(5).fillna(0)
    feat['hotspot_dom_dT5']   = feat['hotspot_dominance'].diff(5).fillna(0)

    return feat

# plot_corr_bar: single file correlation bar chart
def plot_corr_bar(corr_s, title, save_path):
    corr_abs = corr_s.abs().sort_values(ascending=True)
    colors = ['#e74c3c' if corr_s[f] < 0 else '#2980b9' for f in corr_abs.index]
    fig, ax = plt.subplots(figsize=(10, max(6, len(corr_abs)*0.32)))
    bars = ax.barh(corr_abs.index, corr_abs.values, color=colors)
    for bar, feat_name in zip(bars, corr_abs.index):
        v = corr_s[feat_name]
        ax.text(bar.get_width()+0.005, bar.get_y()+bar.get_height()/2,
                f'{v:+.3f}', va='center', fontsize=8)
    ax.set_xlim(0, 1.15)
    ax.set_xlabel('|Pearson r|')
    ax.set_title(title, fontsize=11)
    ax.axvline(0.7, color='orange', lw=1, ls='--', label='r=0.7')
    ax.axvline(0.9, color='red',    lw=1, ls='--', label='r=0.9')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)
    print('Saved:', save_path)

# plot_heatmap: all files x all features heatmap
def plot_heatmap(all_corr, save_path):
    feat_names = list(list(all_corr.values())[0].index)
    files      = list(all_corr.keys())
    mat = np.array([[all_corr[f][feat] for feat in feat_names] for f in files])
    order = np.argsort(np.abs(mat).mean(axis=0))[::-1]
    mat   = mat[:, order]
    feat_names_sorted = [feat_names[i] for i in order]
    short_files = [os.path.basename(f)[:35] for f in files]
    fig, ax = plt.subplots(figsize=(max(16, len(feat_names_sorted)*0.46),
                                    max(4, len(files)*0.55+2)))
    im = ax.imshow(mat, aspect='auto', cmap='RdBu_r', vmin=-1, vmax=1)
    ax.set_xticks(range(len(feat_names_sorted)))
    ax.set_xticklabels(feat_names_sorted, rotation=55, ha='right', fontsize=7.5)
    ax.set_yticks(range(len(files)))
    ax.set_yticklabels(short_files, fontsize=8)
    for i in range(len(files)):
        for j in range(len(feat_names_sorted)):
            ax.text(j, i, f'{mat[i,j]:.2f}', ha='center', va='center',
                    fontsize=6, color='white' if abs(mat[i,j])>0.6 else 'black')
    plt.colorbar(im, ax=ax, fraction=0.015, pad=0.02, label='Pearson r')
    ax.set_title('Option D ' + chr(0x5168) + chr(0x7279) + chr(0x5f81) + chr(0x76f8) + chr(0x5173) + chr(0x6027) + chr(0x70ed) + chr(0x529b) + chr(0x56fe), fontsize=12)
    fig.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)
    print('Saved:', save_path)

# ── 主流程 ────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    csvs = sorted(glob.glob(ROOT + '/*.csv'))
    print('Found CSVs:', len(csvs))

    all_corr   = {}   # {filepath: corr_series}
    all_shapes = {}

    for path in csvs:
        df = load_csv(path)
        if df is None:
            print('SKIP (no target col):', os.path.basename(path))
            continue
        target = df[LB]
        feat   = build_features_D(df)
        # 过滤常数列
        feat = feat.loc[:, feat.std() > 1e-6]
        corr_s = feat.corrwith(target)
        corr_s = corr_s.dropna().sort_values(key=lambda x: x.abs(), ascending=False)
        all_corr[path]   = corr_s
        all_shapes[path] = feat.shape
        fname = os.path.splitext(os.path.basename(path))[0]

        # 单文件条形图
        bar_path = DD + '/' + fname + '_D_corr.png'
        plot_corr_bar(corr_s, fname + ' [OptionD]', bar_path)

        # 打印结果
        print('\n--- ' + fname + ' ---  shape=' + str(feat.shape))
        print(corr_s.to_string())

    # 全文件热力图 (合并相关性)
    if len(all_corr) >= 2:
        # 对齐所有特征
        all_feats = sorted(set(f for s in all_corr.values() for f in s.index))
        aligned = {}
        for path, s in all_corr.items():
            aligned[path] = s.reindex(all_feats).fillna(0)
        hm_path = DD + '/D_all_heatmap.png'
        plot_heatmap(aligned, hm_path)

    print('\n====== Option D done, results in', DD, '======')

