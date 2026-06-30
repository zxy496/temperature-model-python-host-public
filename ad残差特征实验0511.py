# -*- coding: utf-8 -*-
# AD??????????? 0511 - Option B: ADi_res = ADi - ring_mean
import os
import glob
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib import rcParams

rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
rcParams['axes.unicode_minus'] = False

# ---------- ???????????? chr ??????????? ----------
T   = chr(0x6e29) + chr(0x5ea6)          # ???
PW  = chr(0x52a0) + chr(0x70ed) + chr(0x529f) + chr(0x7387)  # ???????
LB  = chr(0x9762) + chr(0x677f) + T      # ??????
CT  = chr(0x28) + chr(0x4e3b) + chr(0x29) + 'AD7_' + T       # (??)AD7_???
RINGS = ['AD' + str(i) + '_' + T for i in range(1, 7)]        # AD1~AD6_???
DD  = ('D:/MyData/prdk/Downloads/'
       + chr(0x8f6f) + chr(0x4ef6) + chr(0x9a8c) + chr(0x8bc1)
       + '0508-' + chr(0x526f) + chr(0x672c))                 # ?????

RES_COLS = ['AD' + str(i) + '_res' for i in range(1, 7)]   # ????????


# ============================================================
# ???????? - Option B??ADi_res = ADi - ring_mean
# ============================================================
def build_features(df):
    feat = pd.DataFrame(index=df.index)
    ra = df[RINGS].values                          # shape (N, 6)
    ring_mean = ra.mean(axis=1)                    # ?????

    # Group A: 6????????
    for idx, c in enumerate(RINGS):
        rname = 'AD' + str(idx + 1) + '_res'
        feat[rname] = ra[:, idx] - ring_mean

    # Group B: AD7????? + ?????
    feat[CT]            = df[CT]
    feat['ADmax']       = ra.max(axis=1)
    feat['ADmin']       = ra.min(axis=1)
    feat['ADmax_ADmin'] = ra.max(axis=1) - ra.min(axis=1)
    feat['Ring_Std']    = ra.std(axis=1)
    feat['Center_Ring'] = df[CT] - ring_mean       # AD7 - ring_mean

    # Group C: ????????
    feat[PW]            = df[PW]
    feat['PW_EMA120']   = df[PW].ewm(span=120, adjust=False).mean()

    # Group D: ????dT5 = 5??????
    feat['AD7_dT5']           = df[CT].diff(5).fillna(0)
    feat['ADmax_dT5']         = feat['ADmax'].diff(5).fillna(0)
    feat['Center_Ring_dT5']   = feat['Center_Ring'].diff(5).fillna(0)
    feat['PW_dT5']            = df[PW].diff(5).fillna(0)

    return feat


# ============================================================
# ?1: ???????????4??2????
# ============================================================
def plot_feature_overview(df, feat, stem, out_path):
    fig = plt.figure(figsize=(18, 14))
    gs  = gridspec.GridSpec(4, 2, figure=fig, hspace=0.45, wspace=0.3)

    # ??????????6???????? + ???
    ax0 = fig.add_subplot(gs[0, :])
    for c in RES_COLS:
        ax0.plot(feat[c], alpha=0.6, lw=0.8, label=c)
    ax0.axhline(0, color='k', lw=0.6, ls=':')
    ax0.plot(df[LB], color='r', lw=1.5, ls='--', label=LB)
    ax0.set_title(stem + ' - AD residuals (ADi - ring_mean)')
    ax0.legend(fontsize=7, ncol=4)

    # ???????ADmax/ADmin | Center_Ring/Ring_Std
    ax1 = fig.add_subplot(gs[1, 0])
    ax1.plot(feat['ADmax'], label='ADmax')
    ax1.plot(feat['ADmin'], label='ADmin')
    ax1.plot(df[LB], color='r', lw=1.5, ls='--', label=LB)
    ax1.set_title('ADmax / ADmin'); ax1.legend(fontsize=7)

    ax2 = fig.add_subplot(gs[1, 1])
    ax2.plot(feat['Center_Ring'], label='Center_Ring')
    ax2.plot(feat['Ring_Std'],    label='Ring_Std')
    ax2.plot(df[LB], color='r', lw=1.5, ls='--', label=LB)
    ax2.set_title('Center_Ring / Ring_Std'); ax2.legend(fontsize=7)

    # ??????????????? + EMA
    ax3 = fig.add_subplot(gs[2, :])
    ax3.plot(df[PW],           alpha=0.5, label=PW)
    ax3.plot(feat['PW_EMA120'],           label='PW_EMA120')
    ax3.plot(df[LB], color='r', lw=1.5, ls='--', label=LB)
    ax3.set_title('PW / PW_EMA120'); ax3.legend(fontsize=7)

    # ???????????? | ??????
    ax4 = fig.add_subplot(gs[3, 0])
    for c in ['AD7_dT5', 'ADmax_dT5', 'Center_Ring_dT5']:
        ax4.plot(feat[c], alpha=0.7, label=c)
    ax4.set_title('Thermal dT5'); ax4.legend(fontsize=7)

    ax5 = fig.add_subplot(gs[3, 1])
    ax5.plot(feat['PW_dT5'], label='PW_dT5')
    ax5.set_title('PW_dT5'); ax5.legend(fontsize=7)

    fig.savefig(out_path, dpi=110, bbox_inches='tight')
    plt.close(fig)
    print('Overview saved:', out_path)


# ============================================================
# ?2: ??????????Pearson??????
# ============================================================
def plot_feature_correlation(df, feat, stem, out_path):
    target = df[LB]
    feat2  = feat.copy()
    feat2['TARGET'] = target
    corr = (feat2.corr()['TARGET']
                  .drop('TARGET')
                  .sort_values(key=abs, ascending=True))

    fig, ax = plt.subplots(figsize=(10, max(8, len(corr) * 0.38)))
    colors = ['steelblue' if v >= 0 else 'tomato' for v in corr.values]
    ax.barh(corr.index, corr.values, color=colors, alpha=0.8)
    ax.axvline(0, color='k', lw=0.8)
    ax.set_title(stem + ' ?? Pearson corr with ' + LB)
    ax.set_xlabel('Pearson r')
    fig.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches='tight')
    plt.close(fig)
    print('Corr saved:', out_path)


# ============================================================
# ?3: dT5????з??????
# ============================================================
def plot_diff_distribution(df, feat, stem, out_path):
    diff_cols = [c for c in feat.columns if c.endswith('dT5')]
    n  = len(diff_cols); nc = 2; nr = (n + 1) // 2
    fig, axes = plt.subplots(nr, nc, figsize=(12, 3 * nr))
    axes = axes.flatten()
    for i, c in enumerate(diff_cols):
        axes[i].hist(feat[c].dropna(), bins=40, alpha=0.7, color='steelblue')
        axes[i].set_title(c, fontsize=9)
    for j in range(len(diff_cols), len(axes)):
        axes[j].set_visible(False)
    fig.suptitle(stem + ' dT5 distribution')
    fig.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches='tight')
    plt.close(fig)
    print('Diff dist saved:', out_path)


# ============================================================
# 处理单个 CSV
# ============================================================
def process_csv(csv_path):
    df   = pd.read_csv(csv_path, encoding='utf-8')
    stem = os.path.splitext(os.path.basename(csv_path))[0]
    feat = build_features(df)
    print('Feat shape:', feat.shape, ' file:', stem)
    print('Feat columns:', list(feat.columns))

    os.makedirs(DD, exist_ok=True)

    p1 = os.path.join(DD, stem + '_overview.png')
    plot_feature_overview(df, feat, stem, p1)

    p2 = os.path.join(DD, stem + '_correlation.png')
    plot_feature_correlation(df, feat, stem, p2)

    p3 = os.path.join(DD, stem + '_diffdist.png')
    plot_diff_distribution(df, feat, stem, p3)

    return feat, df


# ============================================================
# 主函数：处理 DD 目录下所有 CSV，最后生成多文件对比图
# ============================================================
def main():
    csvs = sorted(glob.glob(os.path.join(DD, '*.csv')))
    print('Found CSVs:', len(csvs))
    if not csvs:
        print('No CSV found in', DD)
        return

    all_feats = []
    for csv in csvs:
        feat, df = process_csv(csv)
        all_feats.append((os.path.basename(csv), feat, df))

    # 多文件对比：各文件环残差叠加图
    if len(all_feats) > 1:
        fig, axes = plt.subplots(len(all_feats), 1,
                                 figsize=(18, 5 * len(all_feats)),
                                 sharex=False)
        if len(all_feats) == 1:
            axes = [axes]
        for idx, (nm, ft, df) in enumerate(all_feats):
            ax = axes[idx]
            for c in RES_COLS:
                ax.plot(ft[c], alpha=0.5, lw=0.8, label=c)
            ax.axhline(0, color='k', lw=0.6, ls=':')
            ax.plot(df[LB], color='r', lw=1.5, ls='--', label=LB)
            ax.set_title(nm); ax.legend(fontsize=7, ncol=4)
        fig.tight_layout()
        cmp_p = os.path.join(DD, 'compare_overview.png')
        fig.savefig(cmp_p, dpi=110, bbox_inches='tight')
        plt.close(fig)
        print('Compare saved:', cmp_p)


if __name__ == '__main__':
    main()