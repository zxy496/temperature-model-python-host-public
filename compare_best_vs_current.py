# -*- coding: utf-8 -*-
"""
compare_best_vs_current.py
════════════════════════════════════════════════════════
三线对比可视化：
  ── 黑线   : 真实温度
  ── 灰虚线 : 裸AI预测
  ── 橙线   : 当前参数后处理  (HOT_AD=1400, GAP=250, BOOST=80)
  ── 红线   : 最优参数后处理  (HOT_AD=1200, GAP=300, BOOST=120)

输出：
  图1_MAE三线柱状对比.png
  图2_时序三线对比.png
  图3_MAE改善量对比.png
  三参数对比统计.csv
════════════════════════════════════════════════════════
"""
import pandas as pd, numpy as np, joblib, json, os
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

matplotlib.rcParams['font.family'] = 'Microsoft YaHei'
matplotlib.rcParams['axes.unicode_minus'] = False

# ── 路径
FEAT_CSV  = r'F:\温度模型\之前验证数据-副本\特征0528\features_v0528.csv'
MODEL_DIR = r'F:\温度模型\面板温度实验数据汇总\5月数据汇总\特征0528\模型实验0528-3'
OUT_DIR   = r'F:\温度模型\之前验证数据-副本\特征0528\评价结果delete组\三线对比'
LOOK_BACK = 60

# ── 两套参数
PARAMS = {
    '当前(1400/250/200/80)':  dict(hot=1400, gap=250, pmin=200, boost=80,
                                   color='#ff7f0e', ls='-',  lw=1.8),
    '最优(1200/300/200/120)': dict(hot=1200, gap=300, pmin=200, boost=120,
                                   color='#d62728', ls='-',  lw=1.8),
}

# ── 样本分类
SAMPLE_CATS = {
    '大鼓包压在两个传感器中间盲区': ('#8B0000', True,  '大鼓包双传感器盲区'),
    '大鼓包压在盲区':               ('#cc5500', True,  '大鼓包单传感器盲区'),
    '大鼓包摆放盲区实验2':          ('#8B0000', False, '大鼓包双传感器盲区(排除)'),
    '大鼓包盲区实验3':              ('#ff7f0e', False, '大鼓包盲区'),
    '中心鼓包锅偏锅摆放压在盲区':   ('#ff7f0e', False, '中心鼓包偏锅盲区'),
    '多鼓包压在传感器盲区':         ('#bcbd22', False, '多鼓包盲区'),
    '多鼓包盲区摆放':               ('#bcbd22', False, '多鼓包盲区'),
    '大鼓包正压传感器':             ('#1f77b4', False, '正压传感器'),
    '大鼓包模型正压传感器实验':     ('#1f77b4', False, '正压传感器'),
    '中心鼓包偏锅摆放正压传感器':   ('#1f77b4', False, '正压传感器'),
    '微小鼓包正压传感器':           ('#1f77b4', False, '正压传感器'),
    '大鼓包_':                      ('#2ca02c', False, '正常大鼓包'),
    '中型多鼓包':                   ('#2ca02c', False, '正常多鼓包'),
    '正常锅':                       ('#9467bd', False, '正常锅'),
}

def get_cat(sid):
    for kw, (col, want, lbl) in SAMPLE_CATS.items():
        if kw in sid:
            return col, want, lbl
    return '#7f7f7f', False, '其他'


def load_model_and_scalers():
    import tensorflow as tf
    model = tf.keras.models.load_model(
        os.path.join(MODEL_DIR, 'best_lstm_model_holdout.keras'))
    sx  = joblib.load(os.path.join(MODEL_DIR, 'scaler_X.pkl'))
    sy  = joblib.load(os.path.join(MODEL_DIR, 'scaler_Y.pkl'))
    with open(os.path.join(MODEL_DIR, 'model_hyperparameters.json'),
              encoding='utf-8') as f:
        cfg = json.load(f)
    print(f'[OK] 模型加载完毕')
    return model, sx, sy, cfg


def predict_sample(model, sx, sy, feat_cols, sdf):
    col_set = set(sdf.columns)
    if not set(feat_cols).issubset(col_set):
        return None, None, None, None
    X_raw = sdf[feat_cols].values.astype(np.float32)
    Y_raw = sdf['面板温度'].values.astype(np.float32)
    if len(X_raw) <= LOOK_BACK:
        return None, None, None, None
    X_sc  = sx.transform(X_raw)
    seqs  = np.array([X_sc[i - LOOK_BACK:i] for i in range(LOOK_BACK, len(X_sc))],
                     dtype=np.float32)
    yp_sc = model.predict(seqs, batch_size=256, verbose=0)
    yp    = sy.inverse_transform(yp_sc).ravel().astype(np.float64)
    yt    = Y_raw[LOOK_BACK:].astype(np.float64)
    admax = sdf['ADmax'].values[LOOK_BACK:].astype(np.float64)
    ad2nd = sdf['ADmax_AD2nd'].values[LOOK_BACK:].astype(np.float64) \
            if 'ADmax_AD2nd' in col_set else np.zeros_like(admax)
    return yp, yt, ad2nd, admax


def apply_post(yp, ad2nd, admax, hot, gap, pmin, boost):
    out  = yp.copy()
    mask = (admax > hot) & (ad2nd < gap) & (yp > pmin)
    alpha = np.clip(1.0 - ad2nd[mask] / gap, 0.0, 1.0)
    out[mask] += alpha * boost
    return out, mask


def _find_segments(indices):
    if len(indices) == 0:
        return []
    segs = []; s = int(indices[0])
    for i in range(1, len(indices)):
        if indices[i] != indices[i - 1] + 1:
            segs.append((s, int(indices[i - 1]))); s = int(indices[i])
    segs.append((s, int(indices[-1])))
    return segs


# ══════════════════════════════════════════════════════════════
# main
# ══════════════════════════════════════════════════════════════
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    pnames = list(PARAMS.keys())     # ['当前…', '最优…']

    df = pd.read_csv(FEAT_CSV, encoding='utf-8-sig')
    df.columns = [c.strip() for c in df.columns]
    model, sx, sy, cfg = load_model_and_scalers()
    feat_cols = cfg['feature_cols']

    print('\n── 推理所有样本...')
    records = []
    for sid in sorted(df['Sample_ID'].unique()):
        sdf = df[df['Sample_ID'] == sid].copy().reset_index(drop=True)
        yp, yt, ad2nd, admax = predict_sample(model, sx, sy, feat_cols, sdf)
        if yp is None:
            print(f'  {sid[:48]} — 跳过'); continue
        col, want, cat = get_cat(sid)

        post_results = {}
        for pname, p in PARAMS.items():
            yp_post, mask = apply_post(yp, ad2nd, admax,
                                       p['hot'], p['gap'], p['pmin'], p['boost'])
            mae_post = float(np.mean(np.abs(yp_post - yt)))
            post_results[pname] = dict(yp_post=yp_post, mask=mask,
                                       mae=mae_post, n_trig=int(mask.sum()))

        mae_raw = float(np.mean(np.abs(yp - yt)))
        records.append(dict(
            sid=sid, cat=cat, want=want, color=col,
            yp=yp, yt=yt, ad2nd=ad2nd, admax=admax,
            mae_raw=mae_raw, post=post_results,
        ))
        print(f'  {sid[:52]:54s}  MAE裸={mae_raw:6.1f}℃  '
              + '  '.join(f'{n}: {v["mae"]:6.1f}(trig={v["n_trig"]})'
                          for n, v in post_results.items()))

    print(f'\n共 {len(records)} 个样本\n')

    # ── 统计表 ──────────────────────────────────────────────────
    rows = []
    for r in records:
        row = {'Sample_ID': r['sid'], '类别': r['cat'],
               '期望触发': '是' if r['want'] else '否',
               'MAE_裸AI': round(r['mae_raw'], 2)}
        for pname, v in r['post'].items():
            tag = '当前' if '当前' in pname else '最优'
            row[f'MAE_{tag}'] = round(v['mae'], 2)
            row[f'delta_{tag}'] = round(v['mae'] - r['mae_raw'], 2)
            row[f'触发帧_{tag}'] = v['n_trig']
        rows.append(row)
    stat_df = pd.DataFrame(rows)
    csv_out = os.path.join(OUT_DIR, '三参数对比统计.csv')
    stat_df.to_csv(csv_out, index=False, encoding='utf-8-sig')
    print(f'统计CSV: {csv_out}')

    # 全局汇总
    mae_raw_g  = np.mean([r['mae_raw'] for r in records])
    mae_cur_g  = np.mean([r['post'][pnames[0]]['mae'] for r in records])
    mae_best_g = np.mean([r['post'][pnames[1]]['mae'] for r in records])
    print(f'全局MAE:  裸AI={mae_raw_g:.2f}  当前后处理={mae_cur_g:.2f}'
          f'  最优后处理={mae_best_g:.2f}')
    print(f'改善:     当前={mae_cur_g-mae_raw_g:+.2f}℃  '
          f'最优={mae_best_g-mae_raw_g:+.2f}℃\n')

    # ════════════════════════════════════════════════
    # 图1 — MAE 三线柱状对比
    # ════════════════════════════════════════════════
    fig1, ax1 = plt.subplots(figsize=(max(18, len(records) * 1.4), 8))
    x = np.arange(len(records))
    w = 0.26
    cat_colors = {}
    for r in records: cat_colors.setdefault(r['cat'], r['color'])

    bar_raw  = ax1.bar(x - w,    [r['mae_raw'] for r in records],
                       width=w, color=[r['color'] for r in records],
                       alpha=0.30, label='裸AI')
    bar_cur  = ax1.bar(x,        [r['post'][pnames[0]]['mae'] for r in records],
                       width=w, color='#ff7f0e',
                       alpha=0.80, edgecolor='black', lw=0.5, label=f'当前参数\n(1400/250/80)')
    bar_best = ax1.bar(x + w,    [r['post'][pnames[1]]['mae'] for r in records],
                       width=w, color='#d62728',
                       alpha=0.90, edgecolor='black', lw=0.5, label=f'最优参数\n(1200/300/120)')

    # 标注 delta
    for i, r in enumerate(records):
        d_cur  = r['post'][pnames[0]]['mae'] - r['mae_raw']
        d_best = r['post'][pnames[1]]['mae'] - r['mae_raw']
        ymax = max(r['mae_raw'], r['post'][pnames[0]]['mae'], r['post'][pnames[1]]['mae'])
        if abs(d_cur) > 1:
            cc = 'green' if d_cur < 0 else 'red'
            ax1.text(x[i], r['post'][pnames[0]]['mae'] + 1.5,
                     f'{d_cur:+.0f}', ha='center', fontsize=7.5,
                     color=cc, fontweight='bold')
        if abs(d_best) > 1:
            cc = 'green' if d_best < 0 else 'red'
            ax1.text(x[i] + w, r['post'][pnames[1]]['mae'] + 1.5,
                     f'{d_best:+.0f}', ha='center', fontsize=7.5,
                     color=cc, fontweight='bold')
        # 触发率标注（最优参数）
        n_trig = r['post'][pnames[1]]['n_trig']
        if n_trig > 0:
            pct = 100 * n_trig / len(r['yp'])
            ax1.text(x[i] + w, ymax + 10, f'{pct:.0f}%',
                     ha='center', fontsize=6.5, color='#8B0000')

    ax1.set_xticks(x)
    ax1.set_xticklabels([r['sid'][:32] for r in records],
                        rotation=40, ha='right', fontsize=8)
    ax1.set_ylabel('MAE (℃)', fontsize=12)
    ymax_all = max(max(r['mae_raw'],
                       r['post'][pnames[0]]['mae'],
                       r['post'][pnames[1]]['mae']) for r in records)
    ax1.set_ylim(0, ymax_all + 55)
    ax1.axhline(30,  color='green',  ls='--', lw=1.0, alpha=0.6)
    ax1.axhline(60,  color='orange', ls='--', lw=1.0, alpha=0.6)
    ax1.axhline(100, color='red',    ls=':',  lw=0.8, alpha=0.5)
    ax1.set_title(
        f'MAE三线对比：裸AI / 当前参数(1400/250/200/80) / 最优参数(1200/300/200/120)\n'
        f'全局MAE: 裸AI={mae_raw_g:.1f}℃ → 当前={mae_cur_g:.1f}℃({mae_cur_g-mae_raw_g:+.1f}) '
        f'→ 最优={mae_best_g:.1f}℃({mae_best_g-mae_raw_g:+.1f})',
        fontsize=11, fontweight='bold')
    ax1.grid(axis='y', lw=0.4, alpha=0.5)
    leg_cats = [mpatches.Patch(color=c, label=l, alpha=0.8) for l, c in cat_colors.items()]
    leg_bars = [
        mpatches.Patch(color='gray',    alpha=0.30, label='裸AI（浅灰）'),
        mpatches.Patch(color='#ff7f0e', alpha=0.80, label='当前参数（橙）'),
        mpatches.Patch(color='#d62728', alpha=0.90, label='最优参数（红）'),
    ]
    ax1.legend(handles=leg_cats + leg_bars, fontsize=8, loc='upper right', ncol=3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, '图1_MAE三线柱状对比.png'), dpi=140, bbox_inches='tight')
    plt.close(); print('图1已保存')

    # ════════════════════════════════════════════════
    # 图2 — 时序三线对比（全部样本 2列网格）
    # ════════════════════════════════════════════════
    ncols = 2
    nrows = int(np.ceil(len(records) / ncols))
    fig2, axes2 = plt.subplots(nrows, ncols, figsize=(24, 5.5 * nrows), squeeze=False)

    for idx, r in enumerate(records):
        ax = axes2[idx // ncols][idx % ncols]
        t  = np.arange(len(r['yt']))

        # 触发区着色（最优参数）
        mask_best = r['post'][pnames[1]]['mask']
        for seg_s, seg_e in _find_segments(np.where(mask_best)[0]):
            ax.axvspan(seg_s, seg_e + 1, alpha=0.12, color='#d62728', zorder=0)
        # 触发区着色（当前参数，更浅）
        mask_cur = r['post'][pnames[0]]['mask']
        for seg_s, seg_e in _find_segments(np.where(mask_cur)[0]):
            ax.axvspan(seg_s, seg_e + 1, alpha=0.08, color='#ff7f0e', zorder=0)

        ax.plot(t, r['yt'],                            color='black',    lw=2.2,
                label='真实温度', zorder=5)
        ax.plot(t, r['yp'],                            color='#aaaaaa',  lw=1.3,
                ls='--', alpha=0.85, label='裸AI', zorder=3)
        ax.plot(t, r['post'][pnames[0]]['yp_post'],   color='#ff7f0e',  lw=1.7,
                label='当前(1400/250/80)', zorder=4)
        ax.plot(t, r['post'][pnames[1]]['yp_post'],   color='#d62728',  lw=1.7,
                label='最优(1200/300/120)', zorder=4)

        mae_r = r['mae_raw']
        mae_c = r['post'][pnames[0]]['mae']
        mae_b = r['post'][pnames[1]]['mae']
        dc = mae_c - mae_r; db = mae_b - mae_r
        title_color = '#8B0000' if r['want'] else '#1f77b4'
        ax.set_title(
            f'[{r["cat"]}]  {r["sid"][:50]}\n'
            f'裸AI={mae_r:.1f}℃  '
            f'当前={mae_c:.1f}℃({dc:+.1f})  '
            f'最优={mae_b:.1f}℃({db:+.1f})  '
            f'trig_cur={r["post"][pnames[0]]["n_trig"]}  '
            f'trig_best={r["post"][pnames[1]]["n_trig"]}',
            fontsize=7.8, fontweight='bold', color=title_color)
        ax.set_ylabel('℃', fontsize=8)
        ax.grid(lw=0.4, alpha=0.5)
        ax.legend(fontsize=7.5, loc='upper left', ncol=2)

    for idx in range(len(records), nrows * ncols):
        axes2[idx // ncols][idx % ncols].set_visible(False)

    plt.suptitle(
        '时序三线对比  黑=真实  灰虚=裸AI  橙=当前(1400/250/80)  红=最优(1200/300/120)\n'
        '橙阴影=当前触发区  红阴影=最优触发区',
        fontsize=12, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(os.path.join(OUT_DIR, '图2_时序三线对比.png'), dpi=130, bbox_inches='tight')
    plt.close(); print('图2已保存')

    # ════════════════════════════════════════════════
    # 图3 — 每个样本 MAE 改善量对比（水平 lollipop）
    # ════════════════════════════════════════════════
    fig3, ax3 = plt.subplots(figsize=(12, max(8, len(records) * 0.62)))
    y = np.arange(len(records))
    labels = [r['sid'][:36] for r in records]
    d_cur  = [r['post'][pnames[0]]['mae'] - r['mae_raw'] for r in records]
    d_best = [r['post'][pnames[1]]['mae'] - r['mae_raw'] for r in records]

    for i in range(len(records)):
        # 连接线
        ax3.plot([d_cur[i], d_best[i]], [y[i] + 0.12, y[i] - 0.12],
                 color='#cccccc', lw=1.2, zorder=1)
    ax3.scatter(d_cur,  y + 0.12, s=70, color='#ff7f0e',
                zorder=3, label='当前参数(1400/250/80)')
    ax3.scatter(d_best, y - 0.12, s=70, color='#d62728',
                zorder=3, label='最优参数(1200/300/120)')

    for i in range(len(records)):
        ax3.text(d_cur[i],  y[i] + 0.12 + 0.18, f'{d_cur[i]:+.1f}',
                 ha='center', fontsize=7, color='#ff7f0e', fontweight='bold')
        ax3.text(d_best[i], y[i] - 0.12 - 0.25, f'{d_best[i]:+.1f}',
                 ha='center', fontsize=7, color='#d62728', fontweight='bold')

    ax3.axvline(0, color='black', lw=1.2, ls='--')
    ax3.set_yticks(y); ax3.set_yticklabels(labels, fontsize=8.5)
    ax3.set_xlabel('ΔMAE (℃)，负=改善，正=变差', fontsize=12)
    ax3.set_title(
        'MAE改善量对比（每个样本）\n'
        f'平均: 当前={np.mean(d_cur):+.2f}℃  最优={np.mean(d_best):+.2f}℃',
        fontsize=12, fontweight='bold')
    ax3.legend(fontsize=9, loc='lower right')
    ax3.grid(axis='x', lw=0.4, alpha=0.5)
    # 背景色：目标样本行标红
    for i, r in enumerate(records):
        if r['want']:
            ax3.axhspan(y[i] - 0.5, y[i] + 0.5, alpha=0.08, color='red')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, '图3_MAE改善量对比.png'), dpi=140, bbox_inches='tight')
    plt.close(); print('图3已保存')

    print(f'\n===== 完成  输出: {OUT_DIR} =====')


if __name__ == '__main__':
    main()

