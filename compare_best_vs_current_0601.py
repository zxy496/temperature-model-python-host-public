# -*- coding: utf-8 -*-
"""
compare_best_vs_current_0601.py
════════════════════════════════════════════════════════
用 0601 新数据 交叉验证两套参数：
  当前参数:  HOT_AD=1400  GAP=250  PRED_MIN=200  BOOST=80
  最优参数:  HOT_AD=1200  GAP=300  PRED_MIN=200  BOOST=120

输出 → F:\温度模型\0601验证-副本\特征0528\参数对比
  图1_MAE三线柱状对比.png
  图2_时序三线对比.png
  图3_MAE改善量对比.png
  0601_三参数对比统计.csv
════════════════════════════════════════════════════════
"""
import pandas as pd, numpy as np, joblib, json, os
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

matplotlib.rcParams['font.family'] = 'Microsoft YaHei'
matplotlib.rcParams['axes.unicode_minus'] = False

# ── 路径
FEAT_CSV  = r'F:\温度模型\0601验证-副本\特征0528\features_v0528.csv'
MODEL_DIR = r'F:\温度模型\面板温度实验数据汇总\5月数据汇总\特征0528\模型实验0528-3'
OUT_DIR   = r'F:\温度模型\0601验证-副本\特征0528\参数对比'
LOOK_BACK = 60

# ── 两套参数
PARAMS = {
    '当前(1400/250/200/80)':  dict(hot=1400, gap=250, pmin=200, boost=80,
                                   color='#ff7f0e'),
    '最优(1200/300/200/120)': dict(hot=1200, gap=300, pmin=200, boost=120,
                                   color='#d62728'),
}

# ── 0601 样本分类（want=True → 期望触发并改善）
SAMPLE_CATS = {
    '1大鼓包两个传感器中间盲区': (True,  '大鼓包双传感器盲区', '#8B0000'),
    '2大鼓包多次调整':           (False, '大鼓包多次调整',     '#2ca02c'),
    '3大鼓包两传感器中间盲区':   (True,  '大鼓包双传感器盲区', '#8B0000'),
    '4大鼓包盲区摆放':           (True,  '大鼓包盲区摆放',     '#cc5500'),
    '5多鼓包过估':               (False, '多鼓包过估',         '#1f77b4'),
    '6中心鼓包偏锅盲区摆放':     (False, '中心鼓包偏锅盲区',   '#9467bd'),
}

def get_cat(sid):
    for kw, (want, lbl, col) in SAMPLE_CATS.items():
        if kw in sid:
            return want, lbl, col
    return False, '其他', '#7f7f7f'


def load_model():
    import tensorflow as tf
    model = tf.keras.models.load_model(
        os.path.join(MODEL_DIR, 'best_lstm_model_holdout.keras'))
    sx  = joblib.load(os.path.join(MODEL_DIR, 'scaler_X.pkl'))
    sy  = joblib.load(os.path.join(MODEL_DIR, 'scaler_Y.pkl'))
    with open(os.path.join(MODEL_DIR, 'model_hyperparameters.json'),
              encoding='utf-8') as f:
        cfg = json.load(f)
    print('[OK] 模型加载完毕')
    return model, sx, sy, cfg


def predict_sample(model, sx, sy, feat_cols, sdf):
    col_set = set(sdf.columns)
    X_raw = sdf[feat_cols].values.astype(np.float32)
    Y_raw = sdf['面板温度'].values.astype(np.float32)
    if len(X_raw) <= LOOK_BACK:
        return None, None, None, None
    X_sc  = sx.transform(X_raw)
    seqs  = np.array([X_sc[i - LOOK_BACK:i]
                      for i in range(LOOK_BACK, len(X_sc))], dtype=np.float32)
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


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    pnames = list(PARAMS.keys())

    df = pd.read_csv(FEAT_CSV, encoding='utf-8-sig')
    df.columns = [c.strip() for c in df.columns]
    model, sx, sy, cfg = load_model()
    feat_cols = cfg['feature_cols']

    print('\n── 推理 0601 样本...')
    records = []
    for sid in sorted(df['Sample_ID'].unique()):
        sdf = df[df['Sample_ID'] == sid].copy().reset_index(drop=True)
        yp, yt, ad2nd, admax = predict_sample(model, sx, sy, feat_cols, sdf)
        if yp is None:
            print(f'  {sid} — 跳过'); continue
        want, cat, col = get_cat(sid)

        post = {}
        for pname, p in PARAMS.items():
            yp_post, mask = apply_post(yp, ad2nd, admax,
                                       p['hot'], p['gap'], p['pmin'], p['boost'])
            n_trig = int(mask.sum())
            pct    = 100.0 * n_trig / max(len(yp), 1)
            mae_p  = float(np.mean(np.abs(yp_post - yt)))
            post[pname] = dict(yp_post=yp_post, mask=mask,
                               mae=mae_p, n_trig=n_trig, pct=pct)

        mae_raw = float(np.mean(np.abs(yp - yt)))

        # 判断各参数是否正确
        def verdict(pname):
            v = post[pname]
            triggered = v['n_trig'] > 0
            delta = v['mae'] - mae_raw
            if want:
                return ('正确触发' if triggered else '漏检!'), delta
            else:
                return ('误触发!' if triggered else 'OK未触发'), delta

        verd_cur,  dc = verdict(pnames[0])
        verd_best, db = verdict(pnames[1])

        print(f'\n  {sid}')
        print(f'    裸AI={mae_raw:.1f}℃  want={want}  cat={cat}')
        print(f'    当前: {verd_cur:8s} trig={post[pnames[0]]["n_trig"]:4d}'
              f'({post[pnames[0]]["pct"]:5.1f}%)  MAE={post[pnames[0]]["mae"]:.1f}  {dc:+.1f}')
        print(f'    最优: {verd_best:8s} trig={post[pnames[1]]["n_trig"]:4d}'
              f'({post[pnames[1]]["pct"]:5.1f}%)  MAE={post[pnames[1]]["mae"]:.1f}  {db:+.1f}')

        records.append(dict(sid=sid, cat=cat, want=want, color=col,
                            yp=yp, yt=yt, ad2nd=ad2nd, admax=admax,
                            mae_raw=mae_raw, post=post,
                            verd_cur=verd_cur, verd_best=verd_best,
                            dc=dc, db=db))

    print(f'\n共 {len(records)} 个样本')
    mae_raw_g  = np.mean([r['mae_raw']             for r in records])
    mae_cur_g  = np.mean([r['post'][pnames[0]]['mae'] for r in records])
    mae_best_g = np.mean([r['post'][pnames[1]]['mae'] for r in records])
    print(f'全局MAE:  裸AI={mae_raw_g:.2f}  当前={mae_cur_g:.2f}({mae_cur_g-mae_raw_g:+.2f})'
          f'  最优={mae_best_g:.2f}({mae_best_g-mae_raw_g:+.2f})')

    fp_cur  = sum(1 for r in records if not r['want'] and r['post'][pnames[0]]['n_trig']>0)
    fp_best = sum(1 for r in records if not r['want'] and r['post'][pnames[1]]['n_trig']>0)
    fn_cur  = sum(1 for r in records if     r['want'] and r['post'][pnames[0]]['n_trig']==0)
    fn_best = sum(1 for r in records if     r['want'] and r['post'][pnames[1]]['n_trig']==0)
    print(f'FP误触发:  当前={fp_cur}  最优={fp_best}')
    print(f'FN漏检  :  当前={fn_cur}  最优={fn_best}\n')

    # ── 统计CSV
    rows = []
    for r in records:
        row = {'Sample_ID': r['sid'], '类别': r['cat'],
               '期望触发': '是' if r['want'] else '否',
               'MAE_裸AI': round(r['mae_raw'], 2)}
        for pname, v in r['post'].items():
            tag = '当前' if '当前' in pname else '最优'
            row[f'MAE_{tag}']   = round(v['mae'], 2)
            row[f'delta_{tag}'] = round(v['mae'] - r['mae_raw'], 2)
            row[f'触发帧_{tag}'] = v['n_trig']
            row[f'触发率%_{tag}']= round(v['pct'], 1)
        row['判断_当前'] = r['verd_cur']
        row['判断_最优'] = r['verd_best']
        rows.append(row)
    stat_df = pd.DataFrame(rows)
    stat_df.to_csv(os.path.join(OUT_DIR, '0601_三参数对比统计.csv'),
                   index=False, encoding='utf-8-sig')
    print('统计CSV已保存')

    # ════════════════════════════════════════════════
    # 图1 — MAE 三柱对比
    # ════════════════════════════════════════════════
    fig1, ax1 = plt.subplots(figsize=(max(14, len(records) * 2.0), 8))
    x = np.arange(len(records)); w = 0.26
    ax1.bar(x - w, [r['mae_raw']             for r in records],
            width=w, color=[r['color'] for r in records], alpha=0.28, label='裸AI')
    ax1.bar(x,     [r['post'][pnames[0]]['mae'] for r in records],
            width=w, color='#ff7f0e', alpha=0.85,
            edgecolor='black', lw=0.5, label='当前(1400/250/80)')
    ax1.bar(x + w, [r['post'][pnames[1]]['mae'] for r in records],
            width=w, color='#d62728', alpha=0.90,
            edgecolor='black', lw=0.5, label='最优(1200/300/120)')

    for i, r in enumerate(records):
        ymax = max(r['mae_raw'],
                   r['post'][pnames[0]]['mae'],
                   r['post'][pnames[1]]['mae'])
        # 触发率标注
        for j, pname in enumerate(pnames):
            v = r['post'][pname]
            if v['n_trig'] > 0:
                xpos = x[i] + (0 if j==0 else w)
                ax1.text(xpos, v['mae'] + 1.5, f'{v["pct"]:.0f}%',
                         ha='center', fontsize=7.5, fontweight='bold',
                         color='#ff7f0e' if j==0 else '#d62728')
        # delta 标注
        for j, (pname, delta) in enumerate([(pnames[0], r['dc']), (pnames[1], r['db'])]):
            if abs(delta) > 0.5:
                cc = 'green' if delta < 0 else 'red'
                xpos = x[i] + (0 if j==0 else w)
                ax1.text(xpos, ymax + 9, f'{delta:+.0f}',
                         ha='center', fontsize=8, color=cc, fontweight='bold')
        # 判断标注
        def vcolor(v): return 'green' if ('正确' in v or 'OK' in v) else 'red'
        ax1.text(x[i],     ymax + 22, r['verd_cur'][:4],
                 ha='center', fontsize=7, color=vcolor(r['verd_cur']))
        ax1.text(x[i] + w, ymax + 22, r['verd_best'][:4],
                 ha='center', fontsize=7, color=vcolor(r['verd_best']))

    ax1.set_xticks(x)
    ax1.set_xticklabels([r['sid'][:34] for r in records],
                        rotation=38, ha='right', fontsize=9)
    ax1.set_ylabel('MAE (℃)', fontsize=12)
    ymax_all = max(max(r['mae_raw'],
                       r['post'][pnames[0]]['mae'],
                       r['post'][pnames[1]]['mae']) for r in records)
    ax1.set_ylim(0, ymax_all + 55)
    ax1.axhline(30,  color='green',  ls='--', lw=1.0, alpha=0.6, label='30℃目标')
    ax1.axhline(60,  color='orange', ls='--', lw=1.0, alpha=0.6, label='60℃警戒')
    ax1.axhline(100, color='red',    ls=':',  lw=0.8, alpha=0.5)
    ax1.set_title(
        f'0601交叉验证 — MAE三线对比\n'
        f'全局: 裸AI={mae_raw_g:.1f}℃ | 当前={mae_cur_g:.1f}℃({mae_cur_g-mae_raw_g:+.1f})'
        f' | 最优={mae_best_g:.1f}℃({mae_best_g-mae_raw_g:+.1f})\n'
        f'当前: FP={fp_cur} FN={fn_cur}   最优: FP={fp_best} FN={fn_best}',
        fontsize=11, fontweight='bold')
    ax1.grid(axis='y', lw=0.4, alpha=0.5)
    ax1.legend(fontsize=9, loc='upper right')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, '图1_MAE三线柱状对比.png'), dpi=140, bbox_inches='tight')
    plt.close(); print('图1已保存')

    # ════════════════════════════════════════════════
    # 图2 — 时序三线（每行一样本）
    # ════════════════════════════════════════════════
    fig2, axes2 = plt.subplots(len(records), 1,
                                figsize=(22, 5.5 * len(records)), squeeze=False)
    for idx, r in enumerate(records):
        ax = axes2[idx][0]
        t  = np.arange(len(r['yt']))

        # 触发阴影
        for seg_s, seg_e in _find_segments(np.where(r['post'][pnames[0]]['mask'])[0]):
            ax.axvspan(seg_s, seg_e+1, alpha=0.13, color='#ff7f0e', zorder=0,
                       label='_当前触发区')
        for seg_s, seg_e in _find_segments(np.where(r['post'][pnames[1]]['mask'])[0]):
            ax.axvspan(seg_s, seg_e+1, alpha=0.13, color='#d62728', zorder=0,
                       label='_最优触发区')

        ax.plot(t, r['yt'],                              color='black',   lw=2.3,
                label='真实温度', zorder=5)
        ax.plot(t, r['yp'],                              color='#aaaaaa', lw=1.3,
                ls='--', alpha=0.85, label='裸AI', zorder=3)
        ax.plot(t, r['post'][pnames[0]]['yp_post'],     color='#ff7f0e', lw=1.8,
                label=f'当前({r["verd_cur"]} {r["dc"]:+.1f}℃)', zorder=4)
        ax.plot(t, r['post'][pnames[1]]['yp_post'],     color='#d62728', lw=1.8,
                label=f'最优({r["verd_best"]} {r["db"]:+.1f}℃)', zorder=4)

        tc = '#8B0000' if r['want'] else '#1f77b4'
        ax.set_title(
            f'[{"目标" if r["want"] else "非目标"}·{r["cat"]}]  {r["sid"]}\n'
            f'裸AI={r["mae_raw"]:.1f}℃  '
            f'当前={r["post"][pnames[0]]["mae"]:.1f}℃({r["dc"]:+.1f}) trig={r["post"][pnames[0]]["pct"]:.1f}%  '
            f'最优={r["post"][pnames[1]]["mae"]:.1f}℃({r["db"]:+.1f}) trig={r["post"][pnames[1]]["pct"]:.1f}%',
            fontsize=9.5, fontweight='bold', color=tc)
        ax.set_ylabel('温度(℃)', fontsize=9)
        ax.grid(lw=0.4, alpha=0.5)
        ax.legend(fontsize=8.5, loc='upper left', ncol=4)

    plt.suptitle(
        '0601交叉验证 时序对比  黑=真实 | 灰虚=裸AI | 橙=当前参数 | 红=最优参数\n'
        '橙阴影=当前触发区  红阴影=最优触发区',
        fontsize=12, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    plt.savefig(os.path.join(OUT_DIR, '图2_时序三线对比.png'), dpi=130, bbox_inches='tight')
    plt.close(); print('图2已保存')

    # ════════════════════════════════════════════════
    # 图3 — ΔMAE lollipop（横向，一目了然）
    # ════════════════════════════════════════════════
    fig3, ax3 = plt.subplots(figsize=(13, max(7, len(records) * 0.9)))
    y  = np.arange(len(records))
    dc_arr = [r['dc'] for r in records]
    db_arr = [r['db'] for r in records]

    for i in range(len(records)):
        ax3.plot([dc_arr[i], db_arr[i]], [y[i]+0.1, y[i]-0.1],
                 color='#cccccc', lw=1.5, zorder=1)
    ax3.scatter(dc_arr, y+0.1, s=90, color='#ff7f0e', zorder=3,
                label='当前(1400/250/80)')
    ax3.scatter(db_arr, y-0.1, s=90, color='#d62728', zorder=3,
                label='最优(1200/300/120)')

    for i, r in enumerate(records):
        ax3.text(dc_arr[i], y[i]+0.1+0.22, f'{dc_arr[i]:+.1f}',
                 ha='center', fontsize=8.5, color='#ff7f0e', fontweight='bold')
        ax3.text(db_arr[i], y[i]-0.1-0.28, f'{db_arr[i]:+.1f}',
                 ha='center', fontsize=8.5, color='#d62728', fontweight='bold')
        # 判断标注
        def vc(v): return 'green' if ('正确' in v or 'OK' in v) else 'red'
        ax3.text(max(dc_arr+db_arr)+3, y[i]+0.12,
                 r['verd_cur'][:5], fontsize=7.5, color=vc(r['verd_cur']))
        ax3.text(max(dc_arr+db_arr)+3, y[i]-0.22,
                 r['verd_best'][:5], fontsize=7.5, color=vc(r['verd_best']))

    ax3.axvline(0, color='black', lw=1.5, ls='--')
    ax3.set_yticks(y)
    ax3.set_yticklabels([r['sid'][:42] for r in records], fontsize=9)
    ax3.set_xlabel('ΔMAE (℃)   负=改善  正=变差', fontsize=12)
    ax3.set_title(
        f'0601交叉验证 — 每个样本 MAE 改善量对比\n'
        f'平均: 当前={np.mean(dc_arr):+.2f}℃  最优={np.mean(db_arr):+.2f}℃  '
        f'(当前FP={fp_cur} FN={fn_cur}  最优FP={fp_best} FN={fn_best})',
        fontsize=11, fontweight='bold')
    ax3.legend(fontsize=9.5, loc='lower right')
    ax3.grid(axis='x', lw=0.4, alpha=0.5)
    # 目标样本行红底
    for i, r in enumerate(records):
        if r['want']:
            ax3.axhspan(y[i]-0.5, y[i]+0.5, alpha=0.07, color='red')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, '图3_MAE改善量对比.png'), dpi=140, bbox_inches='tight')
    plt.close(); print('图3已保存')

    # 最终裁判
    print('\n' + '='*60)
    print(f'  0601 交叉验证裁判')
    print(f'  全局MAE: 当前={mae_cur_g:.2f}℃  最优={mae_best_g:.2f}℃')
    print(f'  FP: 当前={fp_cur}  最优={fp_best}')
    print(f'  FN: 当前={fn_cur}  最优={fn_best}')
    if mae_cur_g <= mae_best_g and fp_cur <= fp_best:
        print('  >>> 综合来看：当前参数在0601数据上表现更稳 <<<')
    elif mae_best_g < mae_cur_g and fp_best <= fp_cur + 1:
        print('  >>> 综合来看：最优参数在0601数据上仍更好 <<<')
    else:
        print('  >>> 两套参数各有优劣，请结合图表综合判断 <<<')
    print('='*60)
    print(f'\n输出: {OUT_DIR}\n')


if __name__ == '__main__':
    main()
