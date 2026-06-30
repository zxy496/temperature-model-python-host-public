# -*- coding: utf-8 -*-
# AD?????????? 0511 - Option C: A???????? + B?????????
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
T    = chr(0x6e29) + chr(0x5ea6)                                # ???
PW   = chr(0x52a0) + chr(0x70ed) + chr(0x529f) + chr(0x7387)   # ???????
LB   = chr(0x9762) + chr(0x677f) + T                            # ??????
CT   = chr(0x28) + chr(0x4e3b) + chr(0x29) + 'AD7_' + T        # (??)AD7_???
RINGS = ['AD' + str(i) + '_' + T for i in range(1, 7)]          # AD1~AD6_???
DD   = ('D:/MyData/prdk/Downloads/'
        + chr(0x8f6f) + chr(0x4ef6) + chr(0x9a8c) + chr(0x8bc1)
        + '0508-' + chr(0x526f) + chr(0x672c))                  # ?????
RES_COLS = ['AD' + str(i) + '_res' for i in range(1, 7)]        # ????????


# ============================================================
# build_features_C - Option C 19-dim
# ============================================================
def build_features_C(df):
    feat = pd.DataFrame(index=df.index)
    ra   = df[RINGS].values
    ring_mean = ra.mean(axis=1)

    # A: aggregated strong features
    feat['ring_mean']   = ring_mean
    feat['ADmax']       = ra.max(axis=1)
    feat['ADmin']       = ra.min(axis=1)
    feat['Ring_Std']    = ra.std(axis=1)
    feat[CT]            = df[CT]
    feat['Center_Ring'] = df[CT] - ring_mean

    # B: residuals (decentered, position info for non-linear models)
    for idx in range(6):
        feat['AD' + str(idx + 1) + '_res'] = ra[:, idx] - ring_mean

    # C: power
    feat[PW]            = df[PW]
    feat['PW_EMA120']   = df[PW].ewm(span=120, adjust=False).mean()

    # D: dT5 dynamics
    rm_s = pd.Series(ring_mean, index=df.index)
    feat['ring_mean_dT5']   = rm_s.diff(5).fillna(0)
    feat['AD7_dT5']         = df[CT].diff(5).fillna(0)
    feat['Center_Ring_dT5'] = feat['Center_Ring'].diff(5).fillna(0)
    feat['Ring_Std_dT5']    = feat['Ring_Std'].diff(5).fillna(0)
    feat['PW_dT5']          = df[PW].diff(5).fillna(0)

    return feat


# ============================================================
# ?1: ???????? (5??2??)
# ============================================================
def plot_overview(df, feat, stem, out_path):
    fig = plt.figure(figsize=(18, 18))
    gs  = gridspec.GridSpec(5, 2, figure=fig, hspace=0.45, wspace=0.3)

    # ??0???: ring_mean / ADmax / ADmin / AD7 + ???
    ax0 = fig.add_subplot(gs[0, :])
    ax0.plot(feat['ring_mean'], lw=1.2, label='ring_mean')
    ax0.plot(feat['ADmax'],     lw=0.8, alpha=0.6, label='ADmax')
    ax0.plot(feat['ADmin'],     lw=0.8, alpha=0.6, label='ADmin')
    ax0.plot(feat[CT],          lw=1.0, color='k', label='AD7')
    ax0.plot(df[LB], color='r', lw=1.8, ls='--', label=LB)
    ax0.set_title(stem + ' - A: Aggregated Temps'); ax0.legend(fontsize=7, ncol=5)

    # ??1: Ring_Std + Center_Ring
    ax1 = fig.add_subplot(gs[1, 0])
    ax1.plot(feat['Ring_Std'],    label='Ring_Std')
    ax1.plot(df[LB], color='r', lw=1.2, ls='--', label=LB)
    ax1.set_title('Ring_Std'); ax1.legend(fontsize=7)

    ax2 = fig.add_subplot(gs[1, 1])
    ax2.plot(feat['Center_Ring'], color='steelblue', label='Center_Ring')
    ax2.axhline(0, color='k', lw=0.5, ls=':')
    ax2.plot(df[LB], color='r', lw=1.2, ls='--', label=LB)
    ax2.set_title('Center_Ring'); ax2.legend(fontsize=7)

    # ??2???: 6????????
    ax3 = fig.add_subplot(gs[2, :])
    for c in RES_COLS:
        ax3.plot(feat[c], alpha=0.6, lw=0.8, label=c)
    ax3.axhline(0, color='k', lw=0.5, ls=':')
    ax3.set_title('B: Ring Residuals (ADi - ring_mean)'); ax3.legend(fontsize=7, ncol=6)

    # ??3???: PW + PW_EMA120
    ax4 = fig.add_subplot(gs[3, :])
    ax4.plot(df[PW],            alpha=0.4, label=PW)
    ax4.plot(feat['PW_EMA120'],             label='PW_EMA120')
    ax4.plot(df[LB], color='r', lw=1.5, ls='--', label=LB)
    ax4.set_title('C: PW / PW_EMA120'); ax4.legend(fontsize=7)

    # ??4: ???? | ??????
    ax5 = fig.add_subplot(gs[4, 0])
    for c in ['ring_mean_dT5', 'AD7_dT5', 'Center_Ring_dT5', 'Ring_Std_dT5']:
        ax5.plot(feat[c], alpha=0.7, lw=0.8, label=c)
    ax5.set_title('D: Thermal dT5'); ax5.legend(fontsize=7)

    ax6 = fig.add_subplot(gs[4, 1])
    ax6.plot(feat['PW_dT5'], label='PW_dT5')
    ax6.set_title('D: PW_dT5'); ax6.legend(fontsize=7)

    fig.savefig(out_path, dpi=110, bbox_inches='tight')
    plt.close(fig)
    print('Overview saved:', out_path)


# ============================================================
# ?2: ???????????????????????A/B/C/D??
# ============================================================
def plot_correlation_grouped(df, feat, stem, out_path):
    feat2 = feat.copy()
    feat2['TARGET'] = df[LB]
    corr = feat2.corr()['TARGET'].drop('TARGET').sort_values(key=abs, ascending=True)

    # ???????
    group_color = {}
    for c in corr.index:
        if c in ['ring_mean', 'ADmax', 'ADmin', 'Ring_Std', CT, 'Center_Ring']:
            group_color[c] = '#1976D2'   # A?飺????
        elif '_res' in c:
            group_color[c] = '#FF7043'   # B?飺???
        elif c in [PW, 'PW_EMA120']:
            group_color[c] = '#388E3C'   # C?飺??
        else:
            group_color[c] = '#7B1FA2'   # D?飺??

    colors = [group_color.get(c, 'grey') for c in corr.index]
    fig, ax = plt.subplots(figsize=(11, max(8, len(corr) * 0.4)))
    ax.barh(corr.index, corr.values, color=colors, alpha=0.82)
    ax.axvline(0, color='k', lw=0.8)
    ax.set_title(stem + ' ?? Pearson r [C: blue=A, orange=B-res, green=PW, purple=dT5]')
    ax.set_xlabel('Pearson r')

    from matplotlib.patches import Patch
    legend_els = [Patch(color='#1976D2', label='A: Aggregated'),
                  Patch(color='#FF7043', label='B: Residuals'),
                  Patch(color='#388E3C', label='C: Power'),
                  Patch(color='#7B1FA2', label='D: dT5')]
    ax.legend(handles=legend_els, fontsize=8, loc='lower right')
    fig.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches='tight')
    plt.close(fig)
    print('Corr saved:', out_path)


# ============================================================
# ?3: A/B/C ?????????????????????
# ============================================================
def plot_abc_compare(df, feat_c, stem, out_path):
    ra = df[RINGS].values
    ring_mean = ra.mean(axis=1)
    target = df[LB]

    rows = {}
    # Option A ????
    for c in ['ring_mean', 'ADmax', 'ADmin', 'Ring_Std', CT,
              'Center_Ring', PW, 'PW_EMA120']:
        if c in feat_c.columns:
            rows['A:' + c] = feat_c[c].corr(target)
    # Option B ?в?
    for i in range(6):
        c = 'AD' + str(i+1) + '_res'
        rows['B:' + c] = feat_c[c].corr(target)
    # dT5 ???
    for c in ['ring_mean_dT5', 'AD7_dT5', 'Center_Ring_dT5',
              'Ring_Std_dT5', 'PW_dT5']:
        rows['D:' + c] = feat_c[c].corr(target)

    s = pd.Series(rows).sort_values(key=abs, ascending=True)
    clr_map = {'A:': '#1976D2', 'B:': '#FF7043', 'D:': '#7B1FA2'}
    colors = [clr_map.get(k[:2], 'grey') for k in s.index]

    fig, ax = plt.subplots(figsize=(12, max(10, len(s) * 0.38)))
    ax.barh(s.index, s.values, color=colors, alpha=0.8)
    ax.axvline(0, color='k', lw=0.8)
    ax.set_title(stem + ' ?? ABC???????? Pearson r')
    ax.set_xlabel('Pearson r')
    from matplotlib.patches import Patch
    legend_els = [Patch(color='#1976D2', label='A-Aggregated'),
                  Patch(color='#FF7043', label='B-Residuals'),
                  Patch(color='#7B1FA2', label='D-dT5')]
    ax.legend(handles=legend_els, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches='tight')
    plt.close(fig)
    print('ABC compare saved:', out_path)


# ============================================================
# 处理单个 CSV
# ============================================================
def process_csv(csv_path):
    df   = pd.read_csv(csv_path, encoding='utf-8')
    stem = os.path.splitext(os.path.basename(csv_path))[0]
    feat = build_features_C(df)
    print('OptionC Feat shape:', feat.shape, ' file:', stem)
    print('Columns:', list(feat.columns))

    os.makedirs(DD, exist_ok=True)

    p1 = os.path.join(DD, stem + '_C_overview.png')
    plot_overview(df, feat, stem, p1)

    p2 = os.path.join(DD, stem + '_C_correlation.png')
    plot_correlation_grouped(df, feat, stem, p2)

    p3 = os.path.join(DD, stem + '_C_ABCcompare.png')
    plot_abc_compare(df, feat, stem, p3)

    return feat, df


# ============================================================
# 主函数：三方案相关性汇总数值输出
# ============================================================
def main():
    csvs = sorted(glob.glob(os.path.join(DD, '*.csv')))
    print('Found CSVs:', len(csvs))
    if not csvs:
        print('No CSV found in', DD); return

    all_feats = []
    for csv in csvs:
        feat, df = process_csv(csv)
        all_feats.append((os.path.basename(csv), feat, df))

    # 多文件对比图
    if len(all_feats) > 1:
        fig, axes = plt.subplots(len(all_feats), 1,
                                 figsize=(18, 5 * len(all_feats)))
        if len(all_feats) == 1:
            axes = [axes]
        for idx, (nm, ft, df) in enumerate(all_feats):
            ax = axes[idx]
            ax.plot(ft['ring_mean'],   label='ring_mean', lw=1.2)
            ax.plot(ft['Ring_Std'],    label='Ring_Std',  lw=1.0)
            ax.plot(ft['Center_Ring'], label='Center_Ring', lw=1.0)
            for c in RES_COLS:
                ax.plot(ft[c], alpha=0.3, lw=0.6)
            ax.plot(df[LB], color='r', lw=1.8, ls='--', label=LB)
            ax.set_title(nm); ax.legend(fontsize=7, ncol=5)
        fig.tight_layout()
        cmp_p = os.path.join(DD, 'C_compare_overview.png')
        fig.savefig(cmp_p, dpi=110, bbox_inches='tight')
        plt.close(fig)
        print('C Compare saved:', cmp_p)

    # 数值汇总
    print('\n========== Option C Pearson corr (sorted by |r|) ==========')
    for nm, ft, df in all_feats:
        ft2 = ft.copy(); ft2['TARGET'] = df[LB]
        corr = ft2.corr()['TARGET'].drop('TARGET').sort_values(key=abs, ascending=False)
        print(f'\n--- {nm} ---')
        print(corr.to_string())


if __name__ == '__main__':
    main()