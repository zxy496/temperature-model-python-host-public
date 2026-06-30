# -*- coding: utf-8 -*-
# AD?????????? 0511 - Option A: ?????????????????????????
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

# ---------- ???????? ----------
T   = chr(0x6e29) + chr(0x5ea6)                                # ???
PW  = chr(0x52a0) + chr(0x70ed) + chr(0x529f) + chr(0x7387)   # ???????
LB  = chr(0x9762) + chr(0x677f) + T                            # ??????
CT  = chr(0x28) + chr(0x4e3b) + chr(0x29) + 'AD7_' + T        # (??)AD7_???
RINGS = ['AD' + str(i) + '_' + T for i in range(1, 7)]         # AD1~AD6_???
DD  = ('D:/MyData/prdk/Downloads/'
       + chr(0x8f6f) + chr(0x4ef6) + chr(0x9a8c) + chr(0x8bc1)
       + '0508-' + chr(0x526f) + chr(0x672c))                  # ?????


# ============================================================
# ???????? - Option A??????????????????????
# ============================================================
def build_features_A(df):
    feat = pd.DataFrame(index=df.index)
    ra = df[RINGS].values
    ring_mean = ra.mean(axis=1)

    # Group A: ???????
    feat['ring_mean']    = ring_mean
    feat['ADmax']        = ra.max(axis=1)
    feat['ADmin']        = ra.min(axis=1)
    feat['ADmax_ADmin']  = ra.max(axis=1) - ra.min(axis=1)
    feat['Ring_Std']     = ra.std(axis=1)

    # Group B: ?????????
    feat[CT]             = df[CT]
    feat['Center_Ring']  = df[CT] - ring_mean

    # Group C: ????????
    feat[PW]             = df[PW]
    feat['PW_EMA120']    = df[PW].ewm(span=120, adjust=False).mean()

    # Group D: dT5 ???
    feat['AD7_dT5']         = df[CT].diff(5).fillna(0)
    feat['ring_mean_dT5']   = pd.Series(ring_mean, index=df.index).diff(5).fillna(0)
    feat['Ring_Std_dT5']    = feat['Ring_Std'].diff(5).fillna(0)
    feat['Center_Ring_dT5'] = feat['Center_Ring'].diff(5).fillna(0)
    feat['PW_dT5']          = df[PW].diff(5).fillna(0)

    return feat


# ============================================================
# ?1: ??????????4??2????
# ============================================================
def plot_overview(df, feat, stem, out_path):
    fig = plt.figure(figsize=(18, 14))
    gs  = gridspec.GridSpec(4, 2, figure=fig, hspace=0.45, wspace=0.3)

    # ??1???????ring_mean / ADmax / ADmin + ???
    ax0 = fig.add_subplot(gs[0, :])
    ax0.plot(feat['ring_mean'], lw=1.2, label='ring_mean')
    ax0.plot(feat['ADmax'],     lw=0.8, alpha=0.7, label='ADmax')
    ax0.plot(feat['ADmin'],     lw=0.8, alpha=0.7, label='ADmin')
    ax0.plot(df[CT],            lw=1.0, color='k', label='AD7')
    ax0.plot(df[LB],            lw=1.8, color='r', ls='--', label=LB)
    ax0.set_title(stem + ' - Aggregated Temps'); ax0.legend(fontsize=7, ncol=5)

    # ??2????Ring_Std / ADmax_ADmin | Center_Ring
    ax1 = fig.add_subplot(gs[1, 0])
    ax1.plot(feat['Ring_Std'],    label='Ring_Std')
    ax1.plot(feat['ADmax_ADmin'], label='ADmax_ADmin', ls='--')
    ax1.plot(df[LB], color='r', lw=1.5, ls='--', label=LB)
    ax1.set_title('Ring_Std vs ADmax_ADmin'); ax1.legend(fontsize=7)

    ax2 = fig.add_subplot(gs[1, 1])
    ax2.plot(feat['Center_Ring'], label='Center_Ring', color='steelblue')
    ax2.axhline(0, color='k', lw=0.6, ls=':')
    ax2.plot(df[LB], color='r', lw=1.5, ls='--', label=LB)
    ax2.set_title('Center_Ring (AD7 - ring_mean)'); ax2.legend(fontsize=7)

    # ??3???????PW / PW_EMA120
    ax3 = fig.add_subplot(gs[2, :])
    ax3.plot(df[PW],           alpha=0.4, label=PW)
    ax3.plot(feat['PW_EMA120'],            label='PW_EMA120')
    ax3.plot(df[LB], color='r', lw=1.5, ls='--', label=LB)
    ax3.set_title('PW / PW_EMA120'); ax3.legend(fontsize=7)

    # ??4???????? | ??????
    ax4 = fig.add_subplot(gs[3, 0])
    for c in ['AD7_dT5', 'ring_mean_dT5', 'Center_Ring_dT5', 'Ring_Std_dT5']:
        ax4.plot(feat[c], alpha=0.7, lw=0.8, label=c)
    ax4.set_title('Thermal dT5'); ax4.legend(fontsize=7)

    ax5 = fig.add_subplot(gs[3, 1])
    ax5.plot(feat['PW_dT5'], label='PW_dT5')
    ax5.set_title('PW_dT5'); ax5.legend(fontsize=7)

    fig.savefig(out_path, dpi=110, bbox_inches='tight')
    plt.close(fig)
    print('Overview saved:', out_path)


# ============================================================
# ?2: ?????????? Pearson ????????????
# ============================================================
def plot_correlation(df, feat, stem, out_path):
    feat2 = feat.copy()
    feat2['TARGET'] = df[LB]
    corr = (feat2.corr()['TARGET']
                  .drop('TARGET')
                  .sort_values(key=abs, ascending=True))

    fig, ax = plt.subplots(figsize=(10, max(6, len(corr) * 0.42)))
    colors = ['steelblue' if v >= 0 else 'tomato' for v in corr.values]
    ax.barh(corr.index, corr.values, color=colors, alpha=0.8)
    ax.axvline(0, color='k', lw=0.8)
    ax.set_title(stem + ' ?? Pearson corr with ' + LB + ' [Option A]')
    ax.set_xlabel('Pearson r')
    fig.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches='tight')
    plt.close(fig)
    print('Corr saved:', out_path)


# ============================================================
# ?3: A vs B ?????????ж????? B ????????????
# ============================================================
def plot_ab_compare(df, feat_a, stem, out_path):
    """?? Option A ???????? Option B ?????????????????"""
    ra = df[RINGS].values
    ring_mean = ra.mean(axis=1)

    target = df[LB]
    rows = {}

    # Option A ????
    for c in feat_a.columns:
        rows['A:' + c] = feat_a[c].corr(target)

    # Option B ????6?????в???????
    for idx, col in enumerate(RINGS):
        res = ra[:, idx] - ring_mean
        rows['B:AD' + str(idx+1) + '_res'] = pd.Series(res, index=df.index).corr(target)

    s = pd.Series(rows).sort_values(key=abs, ascending=True)
    colors = ['#2196F3' if v.startswith('A:') else '#FF5722'
              for v in s.index]

    fig, ax = plt.subplots(figsize=(11, max(8, len(s) * 0.38)))
    ax.barh(s.index, s.values,
            color=['steelblue' if 'A:' in k else 'tomato' for k in s.index],
            alpha=0.75)
    ax.axvline(0, color='k', lw=0.8)
    ax.set_title(stem + ' ?? A(blue) vs B-residuals(red) Pearson r')
    ax.set_xlabel('Pearson r')
    fig.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches='tight')
    plt.close(fig)
    print('AB compare saved:', out_path)


# ============================================================
# 处理单个 CSV
# ============================================================
def process_csv(csv_path):
    df   = pd.read_csv(csv_path, encoding='utf-8')
    stem = os.path.splitext(os.path.basename(csv_path))[0]
    feat = build_features_A(df)
    print('OptionA Feat shape:', feat.shape, ' file:', stem)
    print('Columns:', list(feat.columns))

    os.makedirs(DD, exist_ok=True)

    p1 = os.path.join(DD, stem + '_A_overview.png')
    plot_overview(df, feat, stem, p1)

    p2 = os.path.join(DD, stem + '_A_correlation.png')
    plot_correlation(df, feat, stem, p2)

    p3 = os.path.join(DD, stem + '_AB_compare.png')
    plot_ab_compare(df, feat, stem, p3)

    return feat, df


# ============================================================
# 主函数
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

    # 多文件对比：ring_mean + Ring_Std + Center_Ring 叠放
    if len(all_feats) > 1:
        fig, axes = plt.subplots(len(all_feats), 1,
                                 figsize=(18, 5 * len(all_feats)))
        if len(all_feats) == 1:
            axes = [axes]
        for idx, (nm, ft, df) in enumerate(all_feats):
            ax = axes[idx]
            ax.plot(ft['ring_mean'],   lw=1.2, label='ring_mean')
            ax.plot(ft['Ring_Std'],    lw=1.0, label='Ring_Std')
            ax.plot(ft['Center_Ring'], lw=1.0, label='Center_Ring')
            ax.plot(df[LB], color='r', lw=1.8, ls='--', label=LB)
            ax.set_title(nm); ax.legend(fontsize=7, ncol=4)
        fig.tight_layout()
        cmp_p = os.path.join(DD, 'A_compare_overview.png')
        fig.savefig(cmp_p, dpi=110, bbox_inches='tight')
        plt.close(fig)
        print('A Compare saved:', cmp_p)

    # 数值输出：各特征与目标的相关性汇总
    print('\n========== Option A Pearson corr summary ==========')
    for nm, ft, df in all_feats:
        ft2 = ft.copy(); ft2['TARGET'] = df[LB]
        corr = ft2.corr()['TARGET'].drop('TARGET').sort_values(key=abs, ascending=False)
        print(f'\n--- {nm} ---')
        print(corr.to_string())


if __name__ == '__main__':
    main()