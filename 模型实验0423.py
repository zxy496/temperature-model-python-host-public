# -*- coding: utf-8 -*-
"""
实验 B：look_back 60 -> 120
在 0418 特征不变的基础上，将时序窗口从 60s 拉长到 120s。
目的：验证更长热惯性记忆是否能改善低温特殊过程和高温预测。

对照基准：4.模型训练0416快速版.py（look_back=60，0418特征）
本版本：look_back=120，其余完全一致
"""
import pandas as pd
import numpy as np
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import json
import logging
import random
import joblib
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from tensorflow.keras.layers import Conv1D, GRU, LSTM, Dense, Dropout, BatchNormalization, Input
from tensorflow.keras.optimizers.experimental import AdamW
from tensorflow.keras.regularizers import l2
from tensorflow.keras.callbacks import EarlyStopping, LearningRateScheduler
import tensorflow.keras.backend as K
import sys


class Logger(object):
    def __init__(self, filename="train_log.txt"):
        self.terminal = sys.stdout
        self.log = open(filename, "a", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        pass


sys.stdout = Logger("train_log.txt")
sys.stderr = sys.stdout

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def asymmetric_residual_mae_loss(y_true, y_pred):
    error = y_pred - y_true
    under_penalty = 1.8
    weights = tf.where(error < 0.0, under_penalty, 1.0)
    return K.mean(weights * K.abs(error))


class LRLogger(tf.keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        lr = K.get_value(self.model.optimizer.learning_rate)
        logs['lr'] = lr


class LSTMPredictor:
    def __init__(self, data_path, output_dir, look_back=60, hyperparams=None,
                 val_ratio=0.1, test_ratio=0.1, random_state=42):
        self.data_path = data_path
        self.output_dir = output_dir
        self.look_back = look_back
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.random_state = random_state
        self.model = None
        self.scaler_X = None
        self.scaler_y = None
        self.feature_cols = None
        self.target_col = 'Target_Delta_S1'
        self.absolute_target_col = 'Target_Panel'
        self.anchor_feature_col = 'S1'

        self.hp = hyperparams if hyperparams else {
            'units_1': 32, 'dropout_1': 0.1,
            'units_2': 16, 'dropout_2': 0.1,
            'dense_units': 16,
            'learning_rate': 0.0005,
            'weight_decay': 1e-4,
            'l2_reg': 1e-4,
            'batch_size': 256,
            'use_gru': True,
            'conv_filters': 16,
            'kernel_size': 3
        }
        os.makedirs(output_dir, exist_ok=True)

    # ------------------------------------------------------------------
    def load_data(self):
        logger.info(f"正在加载训练数据: {self.data_path}")
        df = pd.read_csv(self.data_path, encoding='utf-8-sig')
        df.columns = [str(col).replace('\ufeff', '').strip() for col in df.columns]
        df = df.replace([np.inf, -np.inf], np.nan).dropna()

        target_col = self.target_col
        panel_target_col = self.absolute_target_col
        anchor_col = self.anchor_feature_col
        preferred_id_col = 'Sample_ID'

        missing = [c for c in [target_col, panel_target_col, anchor_col] if c not in df.columns]
        if missing:
            raise ValueError(f"缺少必要列: {missing}")

        exclude_cols = [target_col, panel_target_col]

        if preferred_id_col in df.columns:
            id_col = preferred_id_col
        else:
            first_col = df.columns[0]
            norm = str(first_col).strip().lower().replace(' ', '').replace('-', '').replace('_', '')
            if norm in ['sampleid', 'sample', 'id']:
                id_col = first_col
                logger.warning(f"未检测到 Sample_ID，使用第一列: {id_col}")
            else:
                raise ValueError(f"未找到样本标识列 Sample_ID，当前第一列为 {first_col}")

        exclude_cols.append(id_col)
        sample_ids = df[id_col].astype(str).values
        feature_cols = [c for c in df.columns if c not in exclude_cols]

        X_raw = df[feature_cols].values.astype(np.float32)
        y_raw = df[[target_col]].values.astype(np.float32)
        panel_targets = df[[panel_target_col]].values.astype(np.float32)
        anchor_s1 = df[[anchor_col]].values.astype(np.float32)
        self.feature_cols = feature_cols

        logger.info(
            f"数据加载完成: rows={len(df)}, features={len(feature_cols)}, "
            f"sample_groups={len(pd.unique(sample_ids))}, target={target_col}"
        )
        return X_raw, y_raw, sample_ids, feature_cols, panel_targets, anchor_s1

    # ------------------------------------------------------------------
    def create_sequences(self, X, y, sample_ids, panel_targets=None, anchor_s1=None):
        Xs, ys, groups, panel_ys, anchor_ys = [], [], [], [], []

        if len(sample_ids) == 0:
            empty = np.array([], dtype=np.float32)
            return {'X_seq': empty, 'y_seq': empty, 'groups': np.array([]),
                    'panel_seq': empty, 'anchor_seq': empty}

        block_start = 0
        total_blocks = 0

        for i in range(1, len(sample_ids) + 1):
            if i < len(sample_ids) and sample_ids[i] == sample_ids[block_start]:
                continue
            curr_X = X[block_start:i]
            curr_y = y[block_start:i]
            curr_panel = panel_targets[block_start:i] if panel_targets is not None else None
            curr_anchor = anchor_s1[block_start:i] if anchor_s1 is not None else None
            curr_group = sample_ids[block_start]
            total_blocks += 1

            if len(curr_X) > self.look_back:
                for j in range(len(curr_X) - self.look_back):
                    t = j + self.look_back
                    Xs.append(curr_X[j:t])
                    ys.append(curr_y[t])
                    groups.append(curr_group)
                    if curr_panel is not None:
                        panel_ys.append(curr_panel[t])
                    if curr_anchor is not None:
                        anchor_ys.append(curr_anchor[t])
            block_start = i

        logger.info(f"序列构造完成: blocks={total_blocks}, sequences={len(Xs)}")
        return {
            'X_seq': np.array(Xs, dtype=np.float32),
            'y_seq': np.array(ys, dtype=np.float32),
            'groups': np.array(groups),
            'panel_seq': np.array(panel_ys, dtype=np.float32) if panel_ys else np.array([], dtype=np.float32),
            'anchor_seq': np.array(anchor_ys, dtype=np.float32) if anchor_ys else np.array([], dtype=np.float32)
        }

    # ------------------------------------------------------------------
    def split_holdout_by_group(self, X_seq, y_seq, groups, panel_seq=None, anchor_seq=None):
        unique_groups = np.array(sorted(pd.unique(groups)))
        if len(unique_groups) < 3:
            raise ValueError("至少需要 3 个不同的 Sample_ID。")

        rng = np.random.default_rng(self.random_state)
        shuffled = unique_groups.copy()
        rng.shuffle(shuffled)

        n = len(shuffled)
        n_test = max(1, int(np.ceil(n * self.test_ratio)))
        n_val  = max(1, int(np.ceil(n * self.val_ratio)))
        if n_test + n_val >= n:
            avail = max(2, n - 1)
            n_test = max(1, int(np.floor(avail / 2)))
            n_val  = max(1, avail - n_test)
        if n_test + n_val >= n:
            raise ValueError("划分失败，组数不足。")

        test_g  = set(shuffled[:n_test])
        val_g   = set(shuffled[n_test:n_test + n_val])
        train_g = set(shuffled[n_test + n_val:])

        tr = np.array([g in train_g for g in groups])
        va = np.array([g in val_g   for g in groups])
        te = np.array([g in test_g  for g in groups])

        logger.info(f"分组划分: train={len(train_g)}, val={len(val_g)}, test={len(test_g)}")

        def _s(seq, mask):
            return seq[mask] if seq is not None and len(seq) else None

        return {
            'X_train': X_seq[tr], 'y_train': y_seq[tr], 'train_groups': groups[tr],
            'panel_train': _s(panel_seq, tr), 'anchor_train': _s(anchor_seq, tr),
            'X_val':   X_seq[va], 'y_val':   y_seq[va], 'val_groups':   groups[va],
            'panel_val':   _s(panel_seq, va), 'anchor_val':   _s(anchor_seq, va),
            'X_test':  X_seq[te], 'y_test':  y_seq[te], 'test_groups':  groups[te],
            'panel_test':  _s(panel_seq, te), 'anchor_test':  _s(anchor_seq, te),
        }

    # ------------------------------------------------------------------
    def fit_scalers(self, X_train_seq, y_train):
        sx = MinMaxScaler(feature_range=(0, 1))
        sy = MinMaxScaler(feature_range=(0, 1))
        sx.fit(X_train_seq.reshape(-1, X_train_seq.shape[-1]))
        sy.fit(y_train)
        return sx, sy

    def transform_sequences(self, X_seq, y_seq, sx, sy, chunk_size=8000):
        """分块原地变换：峰值额外内存仅 ~chunk_size 行，避免整体复制导致 OOM。"""
        s = X_seq.shape
        # X_seq 必须是可写的独立副本（fancy-index 切片已自动复制），原地修改安全
        X_seq = X_seq.copy() if not X_seq.flags['WRITEABLE'] else X_seq
        for start in range(0, s[0], chunk_size):
            end = min(start + chunk_size, s[0])
            X_seq[start:end] = (
                sx.transform(X_seq[start:end].reshape(-1, s[-1]))
                  .reshape(end - start, s[1], s[2])
                  .astype(np.float32)
            )
        return X_seq, sy.transform(y_seq).astype(np.float32)

    # ------------------------------------------------------------------
    def build_model(self, input_shape):
        inp = Input(shape=input_shape, name='sensor_input')
        x = Conv1D(filters=self.hp.get('conv_filters', 12),
                   kernel_size=self.hp.get('kernel_size', 3),
                   activation='relu', padding='same')(inp)
        x = BatchNormalization()(x)

        rnn_cls = GRU if self.hp.get('use_gru', True) else LSTM
        x = rnn_cls(self.hp['units_1'], return_sequences=True,
                    kernel_regularizer=l2(self.hp['l2_reg']))(x)
        x = Dropout(self.hp['dropout_1'])(x)
        x = rnn_cls(self.hp['units_2'], return_sequences=False,
                    kernel_regularizer=l2(self.hp['l2_reg']))(x)
        x = BatchNormalization()(x)
        x = Dense(self.hp['dense_units'], activation='relu',
                  kernel_regularizer=l2(self.hp['l2_reg']))(x)
        x = Dropout(self.hp['dropout_2'])(x)
        out = Dense(1, name='output')(x)

        model = tf.keras.Model(inputs=inp, outputs=out)
        model.compile(
            optimizer=AdamW(learning_rate=self.hp['learning_rate'],
                            weight_decay=self.hp['weight_decay']),
            loss=asymmetric_residual_mae_loss, metrics=['mae']
        )
        return model

    # ------------------------------------------------------------------
    def cosine_decay_scheduler(self, epoch, lr):
        warmup, decay, min_lr = 3, 20, 1e-7
        if epoch < warmup:
            return lr
        cosine = 0.5 * (1 + np.cos(np.pi * min(epoch - warmup, decay) / decay))
        return self.hp['learning_rate'] * cosine + min_lr

    # ------------------------------------------------------------------
    def evaluate(self, X_test, y_test, history=None, save_plot=True,
                 plot_name='prediction_comparison_test.png',
                 groups=None, per_sample_metrics_path=None,
                 panel_targets=None, anchor_s1=None):
        y_pred_s = self.model.predict(X_test, verbose=0)
        y_test_d = self.scaler_y.inverse_transform(y_test).reshape(-1, 1)
        y_pred_d = self.scaler_y.inverse_transform(y_pred_s).reshape(-1, 1)

        pt = np.asarray(panel_targets).reshape(-1, 1)
        a1 = np.asarray(anchor_s1).reshape(-1, 1)
        y_pred_abs = a1 + y_pred_d

        delta_mae = mean_absolute_error(y_test_d, y_pred_d)
        logger.info(f"残差空间评估 - Delta MAE: {delta_mae:.4f} degC")

        hi = (pt > 200).ravel()
        high_temp_mae = mean_absolute_error(pt[hi], y_pred_abs[hi]) if np.any(hi) else None
        if high_temp_mae is not None:
            logger.info(f"[高温段(>200C)] MAE: {high_temp_mae:.4f} degC")

        mae  = mean_absolute_error(pt, y_pred_abs)
        rmse = np.sqrt(mean_squared_error(pt, y_pred_abs))
        r2   = r2_score(pt, y_pred_abs)
        logger.info(f"全局评估 - RMSE: {rmse:.4f} degC, MAE: {mae:.4f} degC, R2: {r2:.4f}")

        per_sample = []
        if groups is not None:
            groups = np.asarray(groups)
            for gid in sorted(pd.unique(groups)):
                m = (groups == gid)
                gt, gp = pt[m], y_pred_abs[m]
                gd, gpd = y_test_d[m], y_pred_d[m]
                gh = (gt > 200).ravel()
                per_sample.append({
                    'Sample_ID': str(gid),
                    'sequence_count': int(np.sum(m)),
                    'mae': float(mean_absolute_error(gt, gp)),
                    'rmse': float(np.sqrt(mean_squared_error(gt, gp))),
                    'r2': float(r2_score(gt, gp)) if len(gt) > 1 else None,
                    'high_temp_mae': float(mean_absolute_error(gt[gh], gp[gh])) if np.any(gh) else None,
                    'delta_mae': float(mean_absolute_error(gd, gpd)),
                    'max_target': float(np.max(gt)),
                    'min_target': float(np.min(gt))
                })
            if per_sample_metrics_path:
                with open(per_sample_metrics_path, 'w', encoding='utf-8') as f:
                    json.dump(per_sample, f, indent=4, ensure_ascii=False)
                logger.info(f"已保存逐样本指标: {per_sample_metrics_path}")

        if save_plot:
            plt.figure(figsize=(15, 6))
            plt.plot(pt, label='Actual', color='black', alpha=0.8)
            plt.plot(y_pred_abs, label='Predicted', color='#ff4d4d', linestyle='--', alpha=0.9)
            idx = int(np.argmax(np.abs(pt - y_pred_abs)))
            plt.scatter(idx, y_pred_abs[idx], color='blue', s=100, label='Max Error')
            plt.title(f'[Exp-B look_back=120] R2={r2:.3f}, MAE={mae:.2f}degC')
            plt.legend()
            plt.savefig(os.path.join(self.output_dir, plot_name))
            plt.close()

        return {
            'rmse': float(rmse), 'mae': float(mae), 'r2': float(r2),
            'high_temp_mae': float(high_temp_mae) if high_temp_mae is not None else None,
            'delta_mae': float(delta_mae),
            'per_sample_metrics': per_sample
        }

    # ------------------------------------------------------------------
    def save_training_artifacts(self, model_path, scaler_x_path, scaler_y_path,
                                config_path, metrics_path=None, extra_payload=None):
        self.model.save(model_path)
        joblib.dump(self.scaler_X, scaler_x_path)
        joblib.dump(self.scaler_y, scaler_y_path)

        def cvt(o):
            if isinstance(o, (np.integer,)): return int(o)
            if isinstance(o, (np.floating,)): return float(o)
            if isinstance(o, np.ndarray): return o.tolist()
            return o

        payload = {
            'hyperparameters': {k: cvt(v) for k, v in self.hp.items()},
            'look_back': self.look_back,
            'val_ratio': self.val_ratio,
            'test_ratio': self.test_ratio,
            'feature_cols': self.feature_cols,
            'target_col': self.target_col,
            'restored_eval_target_col': self.absolute_target_col,
            'restore_formula': 'Target_Panel = S1 + Predicted_Delta',
            'experiment': 'B - look_back=120，特征与0418完全一致'
        }
        if extra_payload:
            payload.update(extra_payload)
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(payload, f, indent=4, ensure_ascii=False)
        if metrics_path and extra_payload and 'metrics' in extra_payload:
            with open(metrics_path, 'w', encoding='utf-8') as f:
                json.dump(extra_payload['metrics'], f, indent=4, ensure_ascii=False)

    # ------------------------------------------------------------------
    def optimize_hyperparameters(self, n_trials=8, epochs=4, patience=2):
        logger.info(f"超参搜索: {n_trials} 次试验, 每次 {epochs} epochs")
        search_space = {
            'units_1':       [64, 72, 80],
            'dropout_1':     [0.1, 0.15],
            'units_2':       [32, 40, 48],
            'dropout_2':     [0.1],
            'dense_units':   [20, 24, 28],
            'learning_rate': [0.001, 0.0015],
            'batch_size':    [512],
            'use_gru':       [True]
        }

        X_raw, y_raw, ids, _, panel_targets, anchor_s1 = self.load_data()
        seq = self.create_sequences(X_raw, y_raw, ids,
                                    panel_targets=panel_targets, anchor_s1=anchor_s1)
        sp  = self.split_holdout_by_group(seq['X_seq'], seq['y_seq'], seq['groups'],
                                          panel_seq=seq['panel_seq'],
                                          anchor_seq=seq['anchor_seq'])
        X_tr, y_tr = sp['X_train'], sp['y_train']
        X_va, y_va = sp['X_val'],   sp['y_val']

        # ── 搜索阶段子采样：减少内存占用，look_back 大时尤为关键 ──────
        max_search_samples = 60000  # 超过此数量则随机抽样
        rng_sub = np.random.default_rng(self.random_state)
        if len(X_tr) > max_search_samples:
            idx = rng_sub.choice(len(X_tr), max_search_samples, replace=False)
            X_tr_s, y_tr_s = X_tr[idx], y_tr[idx]
            logger.info(f"搜索阶段对训练集子采样: {len(X_tr)} -> {max_search_samples}")
        else:
            X_tr_s, y_tr_s = X_tr, y_tr
        if len(X_va) > 20000:
            idx_v = rng_sub.choice(len(X_va), 20000, replace=False)
            X_va_s, y_va_s = X_va[idx_v], y_va[idx_v]
            logger.info(f"搜索阶段对验证集子采样: {len(X_va)} -> 20000")
        else:
            X_va_s, y_va_s = X_va, y_va

        # ── Scaler 只需 fit 一次（训练集特征分布不变）─────────────────
        sx, sy = self.fit_scalers(X_tr_s, y_tr_s)
        Xt, yt = self.transform_sequences(X_tr_s, y_tr_s, sx, sy)
        Xv, yv = self.transform_sequences(X_va_s, y_va_s, sx, sy)
        logger.info(f"搜索划分(子采样后): train={len(Xt)}, val={len(Xv)}")

        best_score, best_hp = float('inf'), self.hp.copy()

        for i in range(n_trials):
            hp = self.hp.copy()
            hp.update({k: random.choice(v) for k, v in search_space.items()})
            logger.info(f"Trial {i+1}/{n_trials}: {hp}")
            self.hp = hp
            K.clear_session()
            m = self.build_model((Xt.shape[1], Xt.shape[2]))
            logger.info(f"    参数量: {m.count_params():,}")
            h = m.fit(Xt, yt, epochs=epochs, batch_size=hp['batch_size'],
                      validation_data=(Xv, yv),
                      callbacks=[
                          EarlyStopping(monitor='val_loss', patience=patience,
                                        restore_best_weights=True),
                          LearningRateScheduler(self.cosine_decay_scheduler),
                          LRLogger()
                      ], verbose=2)
            vl = float(np.min(h.history['val_loss']))
            logger.info(f"Trial {i+1}: val_loss={vl:.6f}")
            if vl < best_score:
                best_score, best_hp = vl, hp.copy()
                logger.info(f"!!! 新最佳: {best_score:.6f} !!!")
            del m
            K.clear_session()

        logger.info(f"搜索完成，最佳配置: {best_hp}")
        self.hp = best_hp
        return best_hp

    # ------------------------------------------------------------------
    def summarize_split_distribution(self, y_values, groups, split_name,
                                     panel_values=None, anchor_values=None):
        y = np.asarray(y_values).reshape(-1)
        g = np.asarray(groups)
        t = (np.asarray(panel_values).reshape(-1)
             if panel_values is not None and len(panel_values) else y)
        hi = t > 200
        s = {
            'split_name': split_name,
            'sequence_count': int(len(y)),
            'group_count': int(len(pd.unique(g))),
            'residual_target_mean': float(np.mean(y)),
            'residual_target_std':  float(np.std(y)),
            'target_min':  float(np.min(t)),
            'target_max':  float(np.max(t)),
            'target_mean': float(np.mean(t)),
            'target_std':  float(np.std(t)),
            'high_temp_count': int(np.sum(hi)),
            'high_temp_ratio': float(np.mean(hi)) if len(t) > 0 else 0.0,
            'groups': sorted(pd.unique(g).tolist())
        }
        if anchor_values is not None and len(anchor_values):
            av = np.asarray(anchor_values).reshape(-1)
            s.update({'s1_min': float(np.min(av)), 's1_max': float(np.max(av)),
                      's1_mean': float(np.mean(av)), 's1_std': float(np.std(av))})
        logger.info(
            f"{split_name}: seq={s['sequence_count']}, groups={s['group_count']}, "
            f"panel_mean={s['target_mean']:.2f}, high_temp_ratio={s['high_temp_ratio']:.4f}"
        )
        return s

    # ------------------------------------------------------------------
    def train_final_model(self, epochs=20, patience=5):
        X_raw, y_raw, ids, _, panel_targets, anchor_s1 = self.load_data()
        seq = self.create_sequences(X_raw, y_raw, ids,
                                    panel_targets=panel_targets, anchor_s1=anchor_s1)
        sp  = self.split_holdout_by_group(seq['X_seq'], seq['y_seq'], seq['groups'],
                                          panel_seq=seq['panel_seq'],
                                          anchor_seq=seq['anchor_seq'])

        X_tr, y_tr = sp['X_train'], sp['y_train']
        X_va, y_va = sp['X_val'],   sp['y_val']
        X_te, y_te = sp['X_test'],  sp['y_test']
        tr_g = sp['train_groups']; va_g = sp['val_groups']; te_g = sp['test_groups']
        p_tr = sp['panel_train'];  a_tr = sp['anchor_train']
        p_va = sp['panel_val'];    a_va = sp['anchor_val']
        p_te = sp['panel_test'];   a_te = sp['anchor_test']

        logger.info(
            f"[实验B look_back={self.look_back}] 开始训练: "
            f"train={len(X_tr)}, val={len(X_va)}, test={len(X_te)}"
        )

        diag = {
            'train': self.summarize_split_distribution(y_tr, tr_g, 'train', p_tr, a_tr),
            'val':   self.summarize_split_distribution(y_va, va_g, 'val',   p_va, a_va),
            'test':  self.summarize_split_distribution(y_te, te_g, 'test',  p_te, a_te),
        }

        self.scaler_X, self.scaler_y = self.fit_scalers(X_tr, y_tr)
        X_tr, y_tr = self.transform_sequences(X_tr, y_tr, self.scaler_X, self.scaler_y)
        X_va, y_va = self.transform_sequences(X_va, y_va, self.scaler_X, self.scaler_y)
        X_te_raw, y_te_raw = X_te, y_te
        X_te = None
        y_te = None

        K.clear_session()
        self.model = self.build_model((X_tr.shape[1], X_tr.shape[2]))
        pc = self.model.count_params()
        logger.info(f"模型参数量: {pc:,} (~{pc * 4 / 1024:.1f} KB)")

        history = self.model.fit(
            X_tr, y_tr, epochs=epochs,
            batch_size=self.hp['batch_size'],
            validation_data=(X_va, y_va),
            callbacks=[
                EarlyStopping(monitor='val_loss', patience=patience,
                              restore_best_weights=True),
                LearningRateScheduler(self.cosine_decay_scheduler),
                LRLogger()
            ], verbose=2
        )

        X_te, y_te = self.transform_sequences(X_te_raw, y_te_raw, self.scaler_X, self.scaler_y)
        X_te_raw = None
        y_te_raw = None

        per_sample_path = os.path.join(self.output_dir, 'test_per_sample_metrics.json')
        metrics = self.evaluate(
            X_te, y_te, history=history,
            save_plot=True, plot_name='prediction_comparison_test.png',
            groups=te_g, per_sample_metrics_path=per_sample_path,
            panel_targets=p_te, anchor_s1=a_te
        )
        best_val = float(np.min(history.history['val_loss']))
        logger.info(f"训练完成，best_val_loss={best_val:.6f}")

        paths = {
            'model':    os.path.join(self.output_dir, 'best_lstm_model_holdout.keras'),
            'scaler_x': os.path.join(self.output_dir, 'scaler_X.pkl'),
            'scaler_y': os.path.join(self.output_dir, 'scaler_Y.pkl'),
            'config':   os.path.join(self.output_dir, 'model_hyperparameters.json'),
            'metrics':  os.path.join(self.output_dir, 'test_metrics.json'),
            'split':    os.path.join(self.output_dir, 'split_diagnostics.json'),
        }
        with open(paths['split'], 'w', encoding='utf-8') as f:
            json.dump(diag, f, indent=4, ensure_ascii=False)

        self.save_training_artifacts(
            model_path=paths['model'],  scaler_x_path=paths['scaler_x'],
            scaler_y_path=paths['scaler_y'], config_path=paths['config'],
            metrics_path=paths['metrics'],
            extra_payload={
                'best_val_loss': best_val,
                'train_groups': sorted(pd.unique(tr_g).tolist()),
                'val_groups':   sorted(pd.unique(va_g).tolist()),
                'test_groups':  sorted(pd.unique(te_g).tolist()),
                'split_diagnostics': diag, 'metrics': metrics
            }
        )
        for k, v in paths.items():
            logger.info(f"    - {k}: {os.path.basename(v)}")
        logger.info(f"    - per_sample: {os.path.basename(per_sample_path)}")
        logger.info(f"    - best_val_loss: {best_val:.6f}")
        return metrics


# ======================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("   实验 B：look_back=120（0418特征，时序窗口翻倍）")
    print("=" * 60)

    # ── 路径：使用 0418 原始特征（14维），不做任何特征改动 ──────────
    DATA_FILE  = r"F:\温度模型\面板温度实验数据汇总\长样本\特征0418_残差版\lstm_training_data_residual.csv"
    OUTPUT_DIR = r"F:\温度模型\面板温度实验数据汇总\长样本\特征0418_残差版\模型训练0424"
    ENABLE_OPT            = True
    QUICK_SEARCH_TRIALS   = 8
    QUICK_SEARCH_EPOCHS   = 4
    QUICK_SEARCH_PATIENCE = 2
    FINAL_EPOCHS          = 20
    FINAL_PATIENCE        = 5

    if os.path.exists(DATA_FILE):
        print(f"\n>>> 加载数据: {DATA_FILE}")
        base_hp = {
            "units_1": 32,    "dropout_1": 0.1,
            "units_2": 16,    "dropout_2": 0.1,
            "dense_units": 16,
            "learning_rate": 0.0005,
            "weight_decay": 0.0001,
            "l2_reg": 0.0001,
            "batch_size": 512,
            "use_gru": True,
            "conv_filters": 12,
            "kernel_size": 3
        }

        predictor = LSTMPredictor(
            data_path=DATA_FILE,
            output_dir=OUTPUT_DIR,
            look_back=120,          # <- 实验B核心改动：60 -> 120
            hyperparams=base_hp,
            val_ratio=0.1,
            test_ratio=0.1,
            random_state=42
        )

        if ENABLE_OPT:
            print("\n>>> [实验B] 超参数搜索中...")
            predictor.optimize_hyperparameters(
                n_trials=QUICK_SEARCH_TRIALS,
                epochs=QUICK_SEARCH_EPOCHS,
                patience=QUICK_SEARCH_PATIENCE
            )
        else:
            print(f">>> 跳过搜索，使用默认参数: {base_hp}")

        print("\n>>> 开始正式训练 [look_back=120]...")
        predictor.train_final_model(epochs=FINAL_EPOCHS, patience=FINAL_PATIENCE)
    else:
        logger.error(f"数据文件未找到: {DATA_FILE}")
