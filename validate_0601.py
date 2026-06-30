# -*- coding: utf-8 -*-
"""
validate_0601.py
─────────────────────────────────────────────────────────────
对 0601验证-副本 的特征CSV重新跑模型推理 + 后处理，
忽略 CSV 中任何已有的 AI 预测列，完全用模型重新推断。

输出到 评价结果_0601重跑/ 目录：
  图1_MAE柱状对比.png
  图2_时序曲线.png
  图3_AD散点分布.png
  每个样本统计指标.csv
─────────────────────────────────────────────────────────────
"""
import pandas as pd, numpy as np, joblib, json, os, sys
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

matplotlib.rcParams['font.family'] = 'Microsoft YaHei'
matplotlib.rcParams['axes.unicode_minus'] = False

# ══════════════════════════════════════════════════
# ① 路径
# ══════════════════════════════════════════════════
FEAT_CSV  = r'F:\温度模型\0601验证-副本\特征0528\features_v0528.csv'
MODEL_DIR = r'F:\温度模型\面板温度实验数据汇总\5月数据汇总\特征0528\模型实验0528-3'
OUT_DIR   = r'F:\温度模型\0601验证-副本\特征0528\评价结果_0601重跑'
LOOK_BACK = 60

# ══════════════════════════════════════════════════
# ② 后处理参数（与 C 代码一致）
# ══════════════════════════════════════════════════
POST_HOT_AD   = 1400.0
POST_GAP_AD   =  250.0
POST_PRED_MIN =  200.0
POST_BOOST    =   80.0

# ══════════════════════════════════════════════════
# ③ 样本分类（关键词 → 颜色, 是否期望触发, 类别标签）
# ══════════════════════════════════════════════════
SAMPLE_CATS = {
    '大鼓包压在两个传感器中间盲区': ('#d62728', True,  '大鼓包双传感器盲区'),
    '大鼓包两个传感器中间盲区':     ('#d62728', True,  '大鼓包双传感器盲区'),
    '大鼓包两传感器中间盲区':       ('#d62728', True,  '大鼓包双传感器盲区'),
    '大鼓包压在盲区':               ('#ff7f0e', True,  '大鼓包单传感器盲区'),
    '大鼓包盲区摆放':               ('#ff7f0e', True,  '大鼓包盲区摆放'),
    '大鼓包多次调整':               ('#e377c2', False, '大鼓包多次调整'),
    '大鼓包摆放盲区实验2':          ('#d62728', True,  '大鼓包双传感器盲区'),
    '大鼓包盲区实验3':              ('#ff7f0e', False, '大鼓包盲区'),
    '中心鼓包锅偏锅摆放压在盲区':   ('#ff7f0e', False, '中心鼓包偏锅盲区'),
    '中心鼓包偏锅盲区摆放':         ('#ff7f0e', False, '中心鼓包偏锅盲区'),
    '多鼓包压在传感器盲区':         ('#ff7f0e', False, '多鼓包盲区'),
    '多鼓包盲区摆放':               ('#ff7f0e', False, '多鼓包盲区'),
    '多鼓包过估':                   ('#bcbd22', False, '多鼓包过估'),
    '大鼓包正压传感器':             ('#1f77b4', False, '正压传感器'),
    '大鼓包模型正压传感器实验':     ('#1f77b4', False, '正压传感器'),
    '中心鼓包偏锅摆放正压传感器':   ('#1f77b4', False, '正压传感器'),
    '微小鼓包正压传感器':           ('#1f77b4', False, '正压传感器'),
    '大鼓包_':                      ('#2ca02c', False, '正常大鼓包'),
    '中型多鼓包':                   ('#2ca02c', False, '正常大鼓包'),
    '正常锅':                       ('#9467bd', False, '正常锅'),
}


def get_cat(sid):
    for kw, (color, want, label) in SAMPLE_CATS.items():
        if kw in sid:
            return color, want, label
    return '#888888', False, '其他'


# ══════════════════════════════════════════════════
# ④ 核心函数
# ══════════════════════════════════════════════════
def apply_postprocess(y_pred, ad2nd_arr, admax_arr):
    out = y_pred.copy()
    mask = (admax_arr > POST_HOT_AD) & (ad2nd_arr < POST_GAP_AD) & (y_pred > POST_PRED_MIN)
    alpha = np.clip(1.0 - ad2nd_arr / POST_GAP_AD, 0.0, 1.0)
    out[mask] += alpha[mask] * POST_BOOST
    return out, mask


def load_model_and_scalers():
    try:
        from tensorflow.keras.models import load_model as keras_load
        model_files = [f for f in os.listdir(MODEL_DIR)
                       if f.endswith('.keras') or f.endswith('.h5')]
        if not model_files:
            raise FileNotFoundError('未找到模型文件')
        model = keras_load(os.path.join(MODEL_DIR, model_files[0]))
        sx = joblib.load(os.path.join(MODEL_DIR, 'scaler_X.pkl'))
        sy = joblib.load(os.path.join(MODEL_DIR, 'scaler_Y.pkl'))
        with open(os.path.join(MODEL_DIR, 'model_hyperparameters.json'), 'r', encoding='utf-8') as f:
            cfg = json.load(f)
        print(f'[OK] 模型: {model_files[0]}')
        return model, sx, sy, cfg
    except Exception as e:
        print(f'[FATAL] {e}'); sys.exit(1)


def predict_sample(model, sx, sy, feat_cols, sample_df):
    """滑窗推理，feat_cols 仅取模型需要的列，忽略 CSV 中任何 AI 列"""
    X = sample_df[feat_cols].values.astype(np.float32)
    y = sample_df['面板温度'].values.astype(np.float32)
    if len(X) <= LOOK_BACK:
        return None, None, None, None
    Xs, ys = [], []
    for i in range(len(X) - LOOK_BACK):
        Xs.append(X[i:i + LOOK_BACK])
        ys.append(y[i + LOOK_BACK])
    Xs = np.array(Xs, dtype=np.float32)
    ys = np.array(ys, dtype=np.float32)
    Xs_sc = sx.transform(Xs.reshape(-1, Xs.shape[-1])).reshape(Xs.shape)
    yp = sy.inverse_transform(model.predict(Xs_sc, verbose=0)).reshape(-1)
    ad2nd = sample_df['ADmax_AD2nd'].values[LOOK_BACK:]
    admax = sample_df['ADmax'].values[LOOK_BACK:]
    return yp, ys, ad2nd, admax


def _find_segments(indices):
    if len(indices) == 0:
        return []
    segs, s = [], int(indices[0])
    for i in range(1, len(indices)):
        if indices[i] != indices[i - 1] + 1:
            segs.append((s, int(indices[i - 1]))); s = int(indices[i])
    segs.append((s, int(indices[-1])))
    return segs


# ══════════════════════════════════════════════════
# ⑤ main
# ══════════════════════════════════════════════════
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f'\n{"="*65}')
    print(f'  0601验证 — AI重新推理 + 后处理')
    print(f'  HOT_AD>{POST_HOT_AD:.0f}  GAP<{POST_GAP_AD:.0f}  '
          f'PRED_MIN>{POST_PRED_MIN:.0f}  BOOST={POST_BOOST:.0f}')
    print(f'  输出: {OUT_DIR}')
    print(f'{"="*65}\n')

    df = pd.read_csv(FEAT_CSV, encoding='utf-8-sig')
    df.columns = [c.strip() for c in df.columns]
    model, sx, sy, cfg = load_model_and_scalers()
    feat_cols = cfg['feature_cols']
    print(f'[INFO] 特征列({len(feat_cols)}): {feat_cols}\n')

    records = []
    header = (f'{"样本名":46s} {"类别":16s} {"期望":4s} '
              f'{"触发帧":15s} {"MAE裸AI":8s} {"MAE后处理":9s} {"ΔMAE":8s}  判断')
    print(header); print('─' * 120)

    for sid in sorted(df['Sample_ID'].unique()):
        sdf = df[df['Sample_ID'] == sid].copy().reset_index(drop=True)
        yp, yt, ad2nd, admax = predict_sample(model, sx, sy, feat_cols, sdf)
        if yp is None:
            print(f'  {sid[:42]} — 帧数不足，跳过'); continue

        yp_post, trig_mask = apply_postprocess(yp, ad2nd, admax)
        n_trig  = int(trig_mask.sum())
        n_total = len(yp)
        pct     = 100.0 * n_trig / max(n_total, 1)
        mae_raw  = float(np.mean(np.abs(yp      - yt)))
        mae_post = float(np.mean(np.abs(yp_post - yt)))
        delta    = mae_post - mae_raw
        color, want, cat = get_cat(sid)

        if n_trig == 0:
            verdict = '[OK 未触发]' if not want else '[漏检!]'
        else:
            verdict = ('[正确触发]' if want else '[误触发!]') + f' {delta:+.1f}℃'

        print(f'{sid[:44]:46s} {cat:16s} {"是" if want else "否":4s} '
              f'{n_trig:5d}/{n_total:4d}({pct:5.1f}%) '
              f'{mae_raw:7.1f}℃ {mae_post:8.1f}℃ {delta:+7.1f}℃  {verdict}')

        records.append(dict(
            sid=sid, cat=cat, want=want, color=color,
            n_trig=n_trig, n_total=n_total, pct=pct,
            mae_raw=mae_raw, mae_post=mae_post, delta=delta, verdict=verdict,
            yp=yp, yp_post=yp_post, yt=yt,
            trig_mask=trig_mask, ad2nd=ad2nd, admax=admax,
        ))

    print('─' * 120)
    mb = np.mean([r['mae_raw']  for r in records])
    ma = np.mean([r['mae_post'] for r in records])
    n_fp = sum(1 for r in records if not r['want'] and r['n_trig'] > 0)
    n_fn = sum(1 for r in records if     r['want'] and r['n_trig'] == 0)
    print(f'\n全局MAE: 裸AI={mb:.2f}℃ → 后处理={ma:.2f}℃  (Δ={ma-mb:+.2f}℃)')
    print(f'误触发: {n_fp}个   漏检: {n_fn}个\n')

    # ── 保存 CSV 统计 ──────────────────────────────────────
    stat_df = pd.DataFrame([{
        'Sample_ID': r['sid'], '类别': r['cat'],
        '期望触发': '是' if r['want'] else '否',
        '触发帧数': r['n_trig'], '总帧数': r['n_total'],
        '触发率%': round(r['pct'], 1),
        'MAE_裸AI': round(r['mae_raw'], 2),
        'MAE_后处理': round(r['mae_post'], 2),
        'ΔMAE': round(r['delta'], 2),
        '判断': r['verdict'],
    } for r in records])
    csv_out = os.path.join(OUT_DIR, '每个样本统计指标.csv')
    stat_df.to_csv(csv_out, index=False, encoding='utf-8-sig')
    print(f'统计CSV: {csv_out}')

    # ── 图1: MAE 柱状对比 ──────────────────────────────────
    fig1, ax1 = plt.subplots(figsize=(max(16, len(records) * 1.4), 7))
    x = np.arange(len(records)); w = 0.38
    colors = [r['color'] for r in records]
    ax1.bar(x - w/2, [r['mae_raw']  for r in records],
            width=w, color=colors, alpha=0.35, label='裸AI')
    ax1.bar(x + w/2, [r['mae_post'] for r in records],
            width=w, color=colors, alpha=0.90,
            edgecolor='black', linewidth=0.6, label='后处理后')
    for i, r in enumerate(records):
        if r['n_trig'] > 0:
            ax1.text(x[i]+w/2, r['mae_post']+1.5, f"trig{r['pct']:.0f}%",
                     ha='center', fontsize=7, fontweight='bold')
        if abs(r['delta']) > 0.5:
            clr = 'green' if r['delta'] < 0 else 'red'
            ax1.text(x[i]+w/2, max(r['mae_raw'], r['mae_post'])+8,
                     f'{r["delta"]:+.0f}', ha='center', fontsize=8, color=clr, fontweight='bold')
        if not r['want'] and r['n_trig'] > 0:
            ax1.text(x[i], max(r['mae_raw'], r['mae_post'])+20,
                     'FP!', ha='center', fontsize=8, color='red', fontweight='bold')
        if r['want'] and r['n_trig'] == 0:
            ax1.text(x[i], r['mae_raw']+20, 'FN!',
                     ha='center', fontsize=8, color='purple', fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels([r['sid'][:30] for r in records], rotation=38, ha='right', fontsize=8.5)
    ax1.set_ylabel('MAE (℃)', fontsize=12)
    max_mae = max(max(r['mae_raw'], r['mae_post']) for r in records)
    ax1.set_ylim(0, max_mae + 50)
    ax1.axhline(30,  color='green',  ls='--', lw=1.2, alpha=0.6, label='30℃ 目标')
    ax1.axhline(60,  color='orange', ls='--', lw=1.2, alpha=0.6, label='60℃ 警戒')
    ax1.axhline(100, color='red',    ls=':',  lw=1.0, alpha=0.5, label='100℃ 上限')
    ax1.set_title(
        f'0601验证 — 裸AI vs 后处理 MAE对比\n'
        f'HOT_AD>{POST_HOT_AD:.0f}  GAP<{POST_GAP_AD:.0f}  PRED_MIN>{POST_PRED_MIN:.0f}  BOOST={POST_BOOST:.0f}\n'
        f'全局: 裸AI={mb:.1f}℃ → 后处理={ma:.1f}℃ ({ma-mb:+.1f}℃)  FP:{n_fp}  FN:{n_fn}',
        fontsize=11, fontweight='bold')
    ax1.grid(axis='y', lw=0.4, alpha=0.5)
    cat_legend = {}
    for r in records: cat_legend.setdefault(r['cat'], r['color'])
    leg = [mpatches.Patch(color=c, label=l, alpha=0.8) for l, c in cat_legend.items()]
    leg += [mpatches.Patch(color='gray', alpha=0.35, label='裸AI（浅）'),
            mpatches.Patch(color='gray', alpha=0.90, label='后处理（深+框）')]
    ax1.legend(handles=leg, fontsize=8.5, loc='upper right', ncol=2)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, '图1_MAE柱状对比.png'), dpi=140, bbox_inches='tight')
    plt.close(); print('图1已保存')

    # ── 图2: 全部样本时序（2列网格）──────────────────────────
    ncols = 2
    nrows = int(np.ceil(len(records) / ncols))
    fig2, axes2 = plt.subplots(nrows, ncols, figsize=(22, 5 * nrows), squeeze=False)
    for idx, r in enumerate(records):
        ax2 = axes2[idx // ncols][idx % ncols]
        t = np.arange(len(r['yt']))
        ax2.plot(t, r['yt'],      color='black',   lw=2.0, label='真实')
        ax2.plot(t, r['yp'],      color='#aaaaaa', lw=1.4, ls='--', label='裸AI')
        ax2.plot(t, r['yp_post'], color='#d62728', lw=1.5, label='后处理')
        for seg_s, seg_e in _find_segments(np.where(r['trig_mask'])[0]):
            ax2.axvspan(seg_s, seg_e + 1, alpha=0.18, color='orange')
        vc = 'green' if (r['want'] == (r['n_trig'] > 0)) else 'red'
        ax2.set_title(
            f'[{r["cat"]}] {r["sid"][:48]}\n'
            f'裸AI={r["mae_raw"]:.1f} → 后处理={r["mae_post"]:.1f}℃ '
            f'({r["delta"]:+.1f})  触发={r["n_trig"]}/{r["n_total"]}  {r["verdict"]}',
            fontsize=8, fontweight='bold', color=vc)
        ax2.set_ylabel('℃', fontsize=8)
        ax2.grid(lw=0.4, alpha=0.5)
        ax2.legend(fontsize=8, loc='upper left')
    for idx in range(len(records), nrows * ncols):
        axes2[idx // ncols][idx % ncols].set_visible(False)
    plt.suptitle(
        f'0601验证时序对比 (灰虚=裸AI | 红=后处理 | 橙=触发区)\n'
        f'HOT_AD>{POST_HOT_AD:.0f}  GAP<{POST_GAP_AD:.0f}  BOOST={POST_BOOST:.0f}℃',
        fontsize=12, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(os.path.join(OUT_DIR, '图2_时序曲线.png'), dpi=130, bbox_inches='tight')
    plt.close(); print('图2已保存')

    # ── 图3: ADmax vs ADmax_AD2nd 散点 ─────────────────────
    fig3, ax3 = plt.subplots(figsize=(13, 7))
    cat_colors = {}
    for r in records:
        cat_colors[r['cat']] = r['color']
        hot = r['admax'] > POST_HOT_AD
        if hot.sum() >= 3:
            ax3.scatter(r['ad2nd'][hot], r['admax'][hot],
                        s=9, alpha=0.5, color=r['color'])
    y_top = max((r['admax'].max() for r in records), default=2500) * 1.05
    y_top = max(y_top, POST_HOT_AD * 1.2)
    ax3.axvline(POST_GAP_AD, color='red',  ls='--', lw=2, label=f'GAP={POST_GAP_AD:.0f}')
    ax3.axhline(POST_HOT_AD, color='navy', ls='--', lw=1.5, label=f'HOT_AD={POST_HOT_AD:.0f}')
    ax3.fill_betweenx([POST_HOT_AD, y_top], 0, POST_GAP_AD, alpha=0.07, color='red', label='触发区')
    ax3.set_xlim(left=0); ax3.set_ylim(POST_HOT_AD * 0.88, y_top)
    ax3.set_xlabel('ADmax_AD2nd', fontsize=12); ax3.set_ylabel('ADmax', fontsize=12)
    ax3.set_title('高温段散点（红色左上=触发区）', fontsize=12, fontweight='bold')
    ax3.grid(lw=0.4, alpha=0.5)
    leg3 = [mpatches.Patch(color=c, label=l, alpha=0.8) for l, c in cat_colors.items()]
    ax3.legend(handles=leg3, fontsize=9, loc='lower right')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, '图3_AD散点分布.png'), dpi=140, bbox_inches='tight')
    plt.close(); print('图3已保存')

    print(f'\n===== 完成  输出目录: {OUT_DIR} =====\n')


if __name__ == '__main__':
    main()
