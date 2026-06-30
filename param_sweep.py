# -*- coding: utf-8 -*-
"""
param_sweep.py  — 后处理四参数网格搜索
═══════════════════════════════════════════════════════
在之前验证数据上一次性推理，然后对所有参数组合做纯
numpy 评分，无需重复跑模型，速度快。

评分指标（越低越好的综合损失）：
  score = -ΔMAE_want_norm                 # 目标样本改善量（越大越好）
         + w_fp * MAE_harm_norm           # 误触发损失（越小越好）
         + w_fn * n_fn_norm               # 漏检惩罚

输出：
  OUT_DIR/sweep_top50.csv                 — Top-50 参数组合
  OUT_DIR/sweep_heatmaps.png              — 关键参数热力图
"""
import pandas as pd, numpy as np, joblib, json, os, sys
import itertools
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

matplotlib.rcParams['font.family'] = 'Microsoft YaHei'
matplotlib.rcParams['axes.unicode_minus'] = False

# ══════════════════════════════════════════════════════
# ① 路径
# ══════════════════════════════════════════════════════
FEAT_CSV  = r'F:\温度模型\之前验证数据-副本\特征0528\features_v0528.csv'
EVAL_CSV  = r'F:\温度模型\之前验证数据-副本\特征0528\评价结果delete组\每个样本统计指标.csv'
MODEL_DIR = r'F:\温度模型\面板温度实验数据汇总\5月数据汇总\特征0528\模型实验0528-3'
OUT_DIR   = r'F:\温度模型\之前验证数据-副本\特征0528\评价结果delete组\参数搜索'
LOOK_BACK = 60

# ══════════════════════════════════════════════════════
# ② 搜索空间
# ══════════════════════════════════════════════════════
HOT_AD_VALS   = [1200, 1300, 1350, 1400, 1450, 1500]
GAP_AD_VALS   = [150, 175, 200, 225, 250, 300, 350]
PRED_MIN_VALS = [150, 200, 250, 300]
BOOST_VALS    = [60, 70, 80, 90, 100, 120]

# ══════════════════════════════════════════════════════
# ③ 样本分类（关键词 → want, 是否"排除"）
#    want=True  : 盲区样本，期望触发且改善MAE
#    want=False : 正常样本，期望不触发或触发无害
#    exclude    : 大鼓包摆放盲区实验2 等不要求检测
# ══════════════════════════════════════════════════════
SAMPLE_CATS = {
    '大鼓包压在两个传感器中间盲区': (True,  False),
    '大鼓包压在盲区':               (True,  False),
    '大鼓包摆放盲区实验2':          (False, True),   # 排除，不属于目标
    '大鼓包盲区实验3':              (False, False),
    '中心鼓包锅偏锅摆放压在盲区':   (False, False),
    '多鼓包压在传感器盲区':         (False, False),
    '多鼓包盲区摆放':               (False, False),
    '大鼓包正压传感器':             (False, False),
    '大鼓包模型正压传感器实验':     (False, False),
    '中心鼓包偏锅摆放正压传感器':   (False, False),
    '微小鼓包正压传感器':           (False, False),
    '大鼓包_':                      (False, False),
    '中型多鼓包':                   (False, False),
    '正常锅':                       (False, False),
}

def classify(sid):
    for kw, (want, excl) in SAMPLE_CATS.items():
        if kw in sid:
            return want, excl
    return False, False


# ══════════════════════════════════════════════════════
# ④ 模型工具函数（与 compare_postprocess.py 一致）
# ══════════════════════════════════════════════════════
def load_model_and_scalers():
    import tensorflow as tf
    model_path = os.path.join(MODEL_DIR, 'best_lstm_model_holdout.keras')
    sx_path    = os.path.join(MODEL_DIR, 'scaler_X.pkl')
    sy_path    = os.path.join(MODEL_DIR, 'scaler_Y.pkl')
    hp_path    = os.path.join(MODEL_DIR, 'model_hyperparameters.json')
    model = tf.keras.models.load_model(model_path)
    sx = joblib.load(sx_path); sy = joblib.load(sy_path)
    with open(hp_path, encoding='utf-8') as f:
        cfg = json.load(f)
    print(f'[OK] 模型: {os.path.basename(model_path)}')
    return model, sx, sy, cfg


def predict_sample(model, sx, sy, feat_cols, sdf):
    """返回 (yp, yt, ad2nd, admax)，若帧数不足返回 (None,)*4"""
    col_set = set(sdf.columns)
    if not set(feat_cols).issubset(col_set):
        missing = set(feat_cols) - col_set
        print(f'  [WARN] 缺列: {missing}'); return None, None, None, None
    X_raw = sdf[feat_cols].values.astype(np.float32)
    Y_raw = sdf['面板温度'].values.astype(np.float32)
    if len(X_raw) <= LOOK_BACK:
        return None, None, None, None
    X_sc = sx.transform(X_raw)
    seqs, labels = [], []
    for i in range(LOOK_BACK, len(X_sc)):
        seqs.append(X_sc[i - LOOK_BACK:i])
        labels.append(Y_raw[i])
    Xb = np.array(seqs, dtype=np.float32)
    Yp_sc = model.predict(Xb, batch_size=256, verbose=0)
    yp = sy.inverse_transform(Yp_sc).ravel().astype(np.float64)
    yt = np.array(labels, dtype=np.float64)
    admax = sdf['ADmax'].values[LOOK_BACK:].astype(np.float64)
    ad2nd_col = 'ADmax_AD2nd' if 'ADmax_AD2nd' in col_set else None
    if ad2nd_col:
        ad2nd = sdf[ad2nd_col].values[LOOK_BACK:].astype(np.float64)
    else:
        ad2nd = np.zeros_like(admax)
    return yp, yt, ad2nd, admax


def apply_post(yp, ad2nd, admax, hot_ad, gap_ad, pred_min, boost):
    out = yp.copy()
    mask = (admax > hot_ad) & (ad2nd < gap_ad) & (yp > pred_min)
    alpha = np.clip(1.0 - ad2nd[mask] / gap_ad, 0.0, 1.0)
    out[mask] += alpha * boost
    return out, mask


# ══════════════════════════════════════════════════════
# ⑤ main
# ══════════════════════════════════════════════════════
def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # ── Step-1: 加载数据 & 推理（只跑一次）
    df = pd.read_csv(FEAT_CSV, encoding='utf-8-sig')
    df.columns = [c.strip() for c in df.columns]
    model, sx, sy, cfg = load_model_and_scalers()
    feat_cols = cfg['feature_cols']

    print('\n── 推理所有样本（仅一次）...')
    cache = {}
    for sid in sorted(df['Sample_ID'].unique()):
        sdf = df[df['Sample_ID'] == sid].copy().reset_index(drop=True)
        yp, yt, ad2nd, admax = predict_sample(model, sx, sy, feat_cols, sdf)
        want, excl = classify(sid)
        if yp is None:
            print(f'  {sid[:50]} — 跳过'); continue
        cache[sid] = (yp, yt, ad2nd, admax, want, excl)
        print(f'  {sid[:54]:56s} want={want}  excl={excl}  n={len(yp)}')

    want_sids = [s for s, v in cache.items() if v[4] and not v[5]]
    fp_sids   = [s for s, v in cache.items() if not v[4] and not v[5]]
    print(f'\n目标样本(want): {len(want_sids)}  非目标(no-trigger): {len(fp_sids)}\n')

    # ── Step-2: 网格搜索
    grid = list(itertools.product(HOT_AD_VALS, GAP_AD_VALS, PRED_MIN_VALS, BOOST_VALS))
    total = len(grid)
    print(f'搜索空间: {total} 组合\n')

    results = []
    for idx, (hot, gap, pmin, boost) in enumerate(grid):
        if idx % 200 == 0:
            print(f'  进度 {idx}/{total}...', end='\r')

        delta_wants = []
        fn_cnt = 0
        for sid in want_sids:
            yp, yt, ad2nd, admax, _, _ = cache[sid]
            yp_post, mask = apply_post(yp, ad2nd, admax, hot, gap, pmin, boost)
            mae_raw  = float(np.mean(np.abs(yp      - yt)))
            mae_post = float(np.mean(np.abs(yp_post - yt)))
            delta_wants.append(mae_post - mae_raw)
            if mask.sum() == 0:
                fn_cnt += 1

        harm_deltas = []
        n_fp_trig   = 0
        for sid in fp_sids:
            yp, yt, ad2nd, admax, _, _ = cache[sid]
            yp_post, mask = apply_post(yp, ad2nd, admax, hot, gap, pmin, boost)
            mae_raw  = float(np.mean(np.abs(yp      - yt)))
            mae_post = float(np.mean(np.abs(yp_post - yt)))
            harm_deltas.append(max(0.0, mae_post - mae_raw))
            if mask.sum() > 0:
                n_fp_trig += 1

        mean_delta_want = float(np.mean(delta_wants)) if delta_wants else 0.0
        mean_harm       = float(np.mean(harm_deltas)) if harm_deltas else 0.0
        max_harm        = float(np.max(harm_deltas))  if harm_deltas else 0.0
        score = mean_delta_want + 1.5 * mean_harm + 20.0 * fn_cnt

        results.append(dict(
            HOT_AD=hot, GAP_AD=gap, PRED_MIN=pmin, BOOST=boost,
            score=round(score, 3),
            mean_delta_want=round(mean_delta_want, 2),
            mean_harm=round(mean_harm, 2),
            max_harm=round(max_harm, 2),
            n_fp_trig=n_fp_trig,
            fn_cnt=fn_cnt,
            delta_wants_str='|'.join(f'{d:+.1f}' for d in delta_wants),
        ))

    print(f'\n  进度 {total}/{total} ✓\n')
    res_df = pd.DataFrame(results).sort_values('score').reset_index(drop=True)
    top50  = res_df.head(50)

    csv_out = os.path.join(OUT_DIR, 'sweep_top50.csv')
    top50.to_csv(csv_out, index=False, encoding='utf-8-sig')
    print(f'Top-50 CSV: {csv_out}')

    # ── 打印 Top-20
    print(f'\n{"排名":4s} {"HOT_AD":7s} {"GAP_AD":7s} {"PRED_MIN":9s} '
          f'{"BOOST":6s} {"score":8s} {"Δwant":8s} {"harm_avg":9s} '
          f'{"harm_max":9s} {"FP触发":7s} {"FN":4s}  各目标样本Δ')
    print('─' * 130)
    for rank in range(min(20, len(top50))):
        row = top50.iloc[rank]
        print(f'{rank+1:4d}  {row.HOT_AD:7.0f} {row.GAP_AD:7.0f} '
              f'{row.PRED_MIN:9.0f} {row.BOOST:6.0f} '
              f'{row.score:8.2f} {row.mean_delta_want:+8.2f} '
              f'{row.mean_harm:9.2f} {row.max_harm:9.2f} '
              f'{row.n_fp_trig:7d} {row.fn_cnt:4d}  {row.delta_wants_str}')

    # 当前参数排名
    cur = res_df[(res_df.HOT_AD==1400) & (res_df.GAP_AD==250) &
                 (res_df.PRED_MIN==200) & (res_df.BOOST==80)]
    if len(cur):
        cr = cur.iloc[0]; cur_rank = cur.index[0] + 1
        print(f'\n当前参数(1400/250/200/80) 排名: #{cur_rank}/{total}  '
              f'score={cr.score}  Δwant={cr.mean_delta_want:+.2f}  '
              f'harm={cr.mean_harm:.2f}  FP={cr.n_fp_trig}  FN={cr.fn_cnt}')

    # ── 热力图（HOT_AD vs GAP_AD 两个截面）
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    best = top50.iloc[0]
    for ax_idx, (pmin_f, boost_f, suffix) in enumerate([
        (200, 80, 'PRED_MIN=200 BOOST=80 (原始截面)'),
        (best.PRED_MIN, best.BOOST,
         f'PRED_MIN={best.PRED_MIN:.0f} BOOST={best.BOOST:.0f} (最优截面)'),
    ]):
        ax = axes[ax_idx]
        sub = res_df[(res_df.PRED_MIN == pmin_f) & (res_df.BOOST == boost_f)]
        pivot = sub.pivot(index='HOT_AD', columns='GAP_AD', values='score')
        im = ax.imshow(pivot.values, aspect='auto', origin='lower', cmap='RdYlGn_r',
                       extent=[pivot.columns.min()-12, pivot.columns.max()+12,
                                pivot.index.min()-25,  pivot.index.max()+25])
        ax.set_xticks(pivot.columns); ax.set_xticklabels(pivot.columns, fontsize=9)
        ax.set_yticks(pivot.index);   ax.set_yticklabels(pivot.index,   fontsize=9)
        ax.set_xlabel('GAP_AD', fontsize=11); ax.set_ylabel('HOT_AD', fontsize=11)
        ax.set_title(suffix, fontsize=10, fontweight='bold')
        for hot_v in pivot.index:
            for gap_v in pivot.columns:
                val = pivot.loc[hot_v, gap_v]
                if not np.isnan(val):
                    ax.text(gap_v, hot_v, f'{val:.1f}', ha='center', va='center',
                            fontsize=7.5, fontweight='bold', color='black')
        plt.colorbar(im, ax=ax, label='score (越低越好)', fraction=0.04)
        if pmin_f == 200 and boost_f == 80:
            ax.plot(250, 1400, 'c*', markersize=16, label='当前(1400/250)')
        br = sub.loc[sub['score'].idxmin()]
        ax.plot(br.GAP_AD, br.HOT_AD, 'r^', markersize=14,
                label=f'最优({br.HOT_AD:.0f}/{br.GAP_AD:.0f})')
        ax.legend(fontsize=8)

    plt.suptitle(f'后处理参数热力图  score越低越好  共{total}组合',
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'sweep_heatmaps.png'), dpi=140, bbox_inches='tight')
    plt.close(); print('热力图已保存')

    # ── 权衡散点图
    fig2, ax2 = plt.subplots(figsize=(12, 8))
    sc = ax2.scatter(res_df['mean_harm'], res_df['mean_delta_want'],
                     c=res_df['score'], cmap='RdYlGn_r', s=18, alpha=0.55)
    plt.colorbar(sc, ax=ax2, label='score')
    for i in range(min(6, len(top50))):
        r = top50.iloc[i]
        ax2.annotate(
            f'#{i+1} H{r.HOT_AD:.0f}/G{r.GAP_AD:.0f}/P{r.PRED_MIN:.0f}/B{r.BOOST:.0f}',
            (r.mean_harm, r.mean_delta_want), fontsize=7.5,
            xytext=(5, 3), textcoords='offset points', color='darkblue')
    if len(cur):
        cr = cur.iloc[0]
        ax2.scatter([cr.mean_harm], [cr.mean_delta_want], s=150,
                    color='cyan', marker='*', zorder=5, label='当前参数')
        ax2.annotate('当前(1400/250/200/80)', (cr.mean_harm, cr.mean_delta_want),
                     fontsize=8.5, xytext=(6, -10), textcoords='offset points', color='teal')
    ax2.axhline(0, color='gray', lw=0.8, ls='--')
    ax2.set_xlabel('非目标危害量 mean_harm (℃)', fontsize=12)
    ax2.set_ylabel('目标样本 Δwant (℃，负=改善)', fontsize=12)
    ax2.set_title('参数空间权衡图（左下=最优区域）', fontsize=12, fontweight='bold')
    ax2.legend(fontsize=9); ax2.grid(lw=0.4, alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'sweep_scatter.png'), dpi=140, bbox_inches='tight')
    plt.close(); print('散点图已保存')

    print(f'\n===== 完成  输出: {OUT_DIR} =====')


if __name__ == '__main__':
    main()

