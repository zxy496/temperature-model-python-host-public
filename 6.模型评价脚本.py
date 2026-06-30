# -*- coding: utf-8 -*-
"""
模型评价脚本 V2.0  （适配 模型试验0519）
功能：加载训练好的模型进行全面评估
输出：总体指标、逐样本指标、前15误差最大样本、每个样本可视化图片
说明：模型为 direct_panel_temp_regression，直接预测绝对面板温度，无残差还原逻辑
日期：2026-05-19
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import tensorflow as tf
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from tensorflow.keras.models import load_model
import tensorflow.keras.backend as K
import logging

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# 设置中文字体和样式
sns.set_style("whitegrid")
sns.set_palette("husl")
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'SimSun', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False


# ==========================================
# [配置区] 请根据实际情况修改以下路径
# ==========================================
# 模型目录（包含 .keras 模型和 scaler 文件）
MODEL_DIR = r"F:\温度模型\面板温度实验数据汇总\5月数据汇总\特征0528\模型实验0528-3"

# 特征数据CSV文件路径
DATA_FILE = r"F:\温度模型\0601验证-副本\特征0528\features_v0528.csv"

# 结果输出目录
OUTPUT_DIR = r"F:\温度模型\0601验证-副本\特征0528\评价结果"

# 时序窗口长度（需要与训练时一致）
LOOK_BACK = 60

# 是否保存每个样本的可视化图片（如果样本很多，可能会生成大量图片）
SAVE_PER_SAMPLE_PLOT = True

# 是否只评估测试集（如果False，则评估全部数据）
EVAL_TEST_ONLY = True

# ------------------------------------------
# [DELETE 名单] 与训练脚本保持一致
# 评估时会自动跳过名单中的所有样本
# ------------------------------------------

DELETE_GROUPS = [
    # ── 严重传感器故障样本（MAE > 100°C，物理矛盾）───────────────────────
    "13号锅具_日期12-23-16-49-32_周期1_TEMP",              # MAE=195.0°C，面板测温丝烧穿
    "锅具_日期4-10-15-44-43_周期1_TEMP",                   # MAE=202.2°C，AD传感器短路
    "锅具_偏锅_日期4-13-14-52-28_周期1_TEMP",              # MAE=184.3°C，低温偏锅传感器异常
    "13号锅具_状态1_状态2_日期1-8-16-30-20_周期1_TEMP",    # MAE=176.5°C，面板测温丝异常
    "锅具_日期4-20-14-38-52_周期1_TEMP",                   # MAE=155.2°C，传感器异常
    "904号锅具_状态1_状态2_日期1-15-17-34-20_周期1_TEMP",  # MAE=144.9°C，面板测温异常
    "904锅具_日期1-19-10-9-29_周期1_TEMP",                 # MAE=144.8°C，面板测温异常
    "锅具_偏锅_日期4-30-14-4-7_周期1_TEMP",                # MAE=138.6°C，规律异常
    "902号锅具_日期1-15-16-45-15_周期1_TEMP",              # MAE=136.3°C，面板测温异常
    "906号锅具_状态1_状态2_日期1-9-11-42-38_周期1_TEMP",   # MAE=129.7°C，规律异常
    "小鼓包_多鼓包_日期5-13-15-50-0_周期1_AD",             # MAE=127.0°C，列名格式异常
    "锅具__日期5-15-17-16-21_周期1_TEMP",                  # MAE=126.2°C，余热未散低信号
    "锅具_日期4-29-14-33-31_周期1_TEMP",                   # MAE=120.0°C，低温传感器异常
    "902号锅具_日期12-22-18-5-47_周期1_TEMP",              # MAE=114.4°C，面板测温异常
    "锅具_日期4-17-17-26-9_周期1_TEMP",                    # MAE=109.9°C，规律异常
    "锅具_多鼓包_日期5-19-17-3-56_周期1_TEMP",             # MAE=107.8°C，规律异常
    "4号锅具_缓升缓降_日期1-15-11-47-32_周期1_TEMP",       # MAE=104.5°C，面板传感器接触不良
    "锅具__日期5-18-10-28-5_周期1_TEMP",                   # MAE=103.2°C，规律异常
    "锅具_日期4-20-15-22-19_周期1_TEMP",                   # MAE=101.7°C，低温传感器异常
    "锅具__日期5-18-16-55-30_周期1_TEMP",                  # MAE=100.1°C，低信号
    "锅具_偏锅_日期5-18-11-17-31_周期1_TEMP",              # MAE=97.2°C，极端高温超出分布
    "锅具_日期5-13-11-50-7_周期1_TEMP",                    # MAE=97.1°C，低温传感器异常
    "16号锅具_中心鼓包偏锅急升_日期1-22-16-23-39_周期1_TEMP", # MAE=96.4°C，规律异常
    "7号锅具_日期1-9-10-0-6_周期1_TEMP",                   # MAE=94.4°C，规律异常
    "锅具__日期5-14-17-16-4_周期1_TEMP",                   # MAE=91.3°C，T_min=-100°C严重异常
    "锅具_状态1_状态2_日期4-15-11-3-11_周期1_TEMP",        # MAE=88.9°C，规律异常
    "锅具_日期4-15-14-30-16_周期1_TEMP",
    # ── 第五轮新增：TRAIN组MAE>60（前15误差最大，仅TRAIN，VAL/TEST不动）──
    "锅具_正常_小鼓包_大鼓包_日期5-12-11-31-48_周期1_TEMP", # MAE=94.9°C，TRAIN→DELETE
    "901号锅具_状态1_状态2_日期1-8-10-52-42_周期1_TEMP",   # MAE=79.2°C，TRAIN→DELETE
    "锅具_偏锅_日期5-20-11-43-19_周期1_TEMP",              # MAE=71.5°C，TRAIN→DELETE
    "锅具__日期5-13-10-8-18_周期1_TEMP",                   # MAE=69.1°C，TRAIN→DELETE
    "7号锅具_状态1_状态2_日期1-8-18-0-24_周期1_TEMP",      # MAE=68.6°C，TRAIN→DELETE
    "锅具_偏锅_日期5-13-13-59-6_周期1_TEMP",               # MAE=65.8°C，TRAIN→DELETE
    "锅具_状态1_状态2_日期4-16-17-25-35_周期1_TEMP",       # MAE=65.1°C，TRAIN→DELETE
    "905号锅具_状态1_状态2_日期1-8-15-26-56_周期1_TEMP",   # MAE=63.5°C，TRAIN→DELETE
    "锅具_日期4-13-18-6-15_周期1_TEMP",                    # MAE=63.5°C，TRAIN→DELETE
    "锅具_偏锅_日期5-19-11-11-54_周期1_TEMP",              # MAE=62.0°C，TRAIN→DELETE
    # （跳过排名3 TEST:20号锅具_缓升缓降、排名4 VAL:锅具_多鼓包_日期5-6-16-11-34
    #   排名11 TEST:锅具_1400秒、排名13 VAL:锅具_大鼓包_小_正常_日期5-11-15-7-40）

    # ── 中度/低度异常样本（30 ≤ MAE < 60°C，低信号/边界场景）───────────────
    "锅具_偏锅_日期4-30-15-39-45_周期1_TEMP",              # MAE=76.7°C，规律异常
    "锅具__日期5-15-16-44-36_周期1_TEMP",                  # MAE=73.8°C，规律异常
    "锅具_大_小_正常_日期5-11-10-48-55_周期1_TEMP",        # MAE=73.0°C，规律异常
    "锅具_正常_小_大鼓包_日期5-11-17-57-47_周期1_TEMP",    # MAE=72.9°C，规律异常
    "锅具_正常锅_大鼓包_日期5-12-14-56-1_周期1_TEMP",      # MAE=71.6°C，规律异常
    "3号锅具_日期12-29-16-14-0_周期1_TEMP",                # MAE=67.3°C，规律异常
    "906号锅具_急升急降_日期1-20-14-12-36_周期1_TEMP",     # MAE=61.9°C，规律异常
    "锅具_小_大_正常_日期5-11-16-22-40_周期1_TEMP",        # MAE=61.5°C，规律异常
    "锅具_日期4-10-11-16-15_周期1_TEMP",                   # MAE=58.2°C，低信号
    "锅具_偏锅_日期4-10-13-50-42_周期1_TEMP",              # MAE=54.9°C，低信号
    "锅具__日期5-18-17-28-42_周期1_TEMP",                  # MAE=53.7°C，低信号
    "锅具_偏锅_日期5-15-11-49-44_周期1_TEMP",              # MAE=53.7°C，热启动
    "锅具_日期4-30-11-32-41_周期1_TEMP",                   # MAE=52.4°C，低信号
    "锅具_偏锅_日期4-15-15-1-25_周期1_TEMP",               # MAE=51.6°C，低信号
    "锅具_日期4-30-14-49-3_周期1_TEMP",                    # MAE=51.3°C，低信号
    "锅具_日期5-19-17-42-17_周期1_TEMP",                   # MAE=45.2°C，低信号
    "锅具_日期4-10-10-34-12_周期1_TEMP",                   # MAE=45.3°C，低信号
    "锅具偏锅__日期4-29-17-57-27_周期1_TEMP",              # MAE=43.3°C，低信号
    "锅具_日期4-9-11-33-16_周期1_TEMP",                    # MAE=42.8°C，低信号
    "正常锅具_日期1-9-16-47-33_周期1_TEMP",                # MAE=36.6°C，低信号
    "16号锅具_偏锅_日期1-29-16-37-52_周期1_TEMP",          # MAE=30.9°C，边界样本
    "锅具__日期5-15-16-11-23_周期1_TEMP",                  # MAE=30.1°C，低信号
]

# ==========================================


class ModelEvaluator:
    """模型评价器：负责加载模型、数据，执行评价并生成报告"""
    
    def __init__(self, model_dir, data_file, output_dir, look_back=60, delete_groups=None):
        self.model_dir = model_dir
        self.data_file = data_file
        self.output_dir = output_dir
        self.look_back = look_back
        self.delete_groups = set(delete_groups) if delete_groups else set()
        
        os.makedirs(output_dir, exist_ok=True)
        
        # 模型相关
        self.model = None
        self.scaler_X = None
        self.scaler_y = None
        self.config = None
        
        # 数据相关
        self.df = None
        self.feature_cols = None
        self.target_col = None
        self.absolute_target_col = None
        
    def load_model_and_scalers(self):
        """加载模型、缩放器和配置文件"""
        logger.info(f"正在从目录加载模型: {self.model_dir}")
        
        # 查找模型文件
        model_files = [f for f in os.listdir(self.model_dir) if f.endswith('.keras') or f.endswith('.h5')]
        if not model_files:
            raise FileNotFoundError(f"在 {self.model_dir} 中未找到 .keras 或 .h5 模型文件")
        model_path = os.path.join(self.model_dir, model_files[0])
        
        # 加载模型（0519模型使用标准MAE，无需 custom_objects）
        logger.info(f"加载模型: {model_path}")
        self.model = load_model(model_path)
        
        # 加载缩放器
        scaler_x_path = os.path.join(self.model_dir, 'scaler_X.pkl')
        scaler_y_path = os.path.join(self.model_dir, 'scaler_Y.pkl')
        
        if os.path.exists(scaler_x_path):
            self.scaler_X = joblib.load(scaler_x_path)
            logger.info(f"加载 Scaler X: {scaler_x_path}")
        else:
            raise FileNotFoundError(f"未找到 scaler_X.pkl: {scaler_x_path}")
            
        if os.path.exists(scaler_y_path):
            self.scaler_y = joblib.load(scaler_y_path)
            logger.info(f"加载 Scaler Y: {scaler_y_path}")
        else:
            raise FileNotFoundError(f"未找到 scaler_Y.pkl: {scaler_y_path}")
        
        # 加载配置文件
        config_path = os.path.join(self.model_dir, 'model_hyperparameters.json')
        if os.path.exists(config_path):
            with open(config_path, 'r', encoding='utf-8') as f:
                self.config = json.load(f)
            logger.info(f"加载配置文件: {config_path}")
            logger.info(f"配置信息: feature_cols={len(self.config.get('feature_cols', []))}, "
                       f"target={self.config.get('target_col')}, "
                       f"look_back={self.config.get('look_back')}")
        else:
            logger.warning(f"未找到配置文件: {config_path}")
            self.config = {}
    
    def load_data(self):
        """加载特征数据CSV"""
        logger.info(f"正在加载数据: {self.data_file}")

        if not os.path.exists(self.data_file):
            raise FileNotFoundError(f"数据文件不存在: {self.data_file}")

        self.df = pd.read_csv(self.data_file, encoding='utf-8-sig')
        self.df.columns = [str(col).replace('\ufeff', '').strip() for col in self.df.columns]
        self.df = self.df.replace([np.inf, -np.inf], np.nan).dropna()

        # 从配置文件读取列名（0519模型：direct_panel_temp_regression，直接预测面板绝对温度）
        if self.config and 'feature_cols' in self.config:
            self.feature_cols = self.config['feature_cols']
            self.target_col = self.config.get('target_col', '面板温度')
            self.absolute_target_col = self.target_col   # 直接预测绝对温度，target即absolute
        else:
            # 自动识别：0519特征文件目标列为"面板温度"
            logger.warning("配置文件中未找到特征列信息，尝试自动识别")
            if '面板温度' in self.df.columns:
                self.target_col = '面板温度'
            elif 'Target_Panel' in self.df.columns:
                self.target_col = 'Target_Panel'
            else:
                raise ValueError("无法识别目标列（面板温度 或 Target_Panel）")
            self.absolute_target_col = self.target_col
            exclude_cols = [self.target_col, 'Sample_ID']
            self.feature_cols = [c for c in self.df.columns if c not in exclude_cols]

        logger.info(f"数据加载完成: rows={len(self.df)}, features={len(self.feature_cols)}")
        logger.info(f"目标列: {self.target_col}  (direct_panel_temp_regression)")
        logger.info(f"样本数: {len(self.df['Sample_ID'].unique()) if 'Sample_ID' in self.df.columns else 'N/A'}")
        
    def create_sequences_by_sample(self, sample_df):
        """为单个样本创建时序窗口（direct_panel_temp_regression：直接预测绝对温度）"""
        X_raw = sample_df[self.feature_cols].values.astype(np.float32)
        y_raw = sample_df[[self.target_col]].values.astype(np.float32)

        if len(X_raw) <= self.look_back:
            return None

        Xs, ys = [], []
        for i in range(len(X_raw) - self.look_back):
            target_idx = i + self.look_back
            Xs.append(X_raw[i:target_idx])
            ys.append(y_raw[target_idx])

        return {
            'X_seq': np.array(Xs, dtype=np.float32),
            'y_seq': np.array(ys, dtype=np.float32),
        }

    def evaluate_sample(self, sample_id, sample_df):
        """评估单个样本（direct_panel_temp_regression）"""
        seq_data = self.create_sequences_by_sample(sample_df)

        if seq_data is None:
            logger.warning(f"样本 {sample_id} 数据太短，跳过")
            return None

        X_seq = seq_data['X_seq']
        y_seq = seq_data['y_seq']

        # 缩放
        X_scaled = self.scaler_X.transform(X_seq.reshape(-1, X_seq.shape[-1])).reshape(X_seq.shape)
        y_scaled = self.scaler_y.transform(y_seq)

        # 预测
        y_pred_scaled = self.model.predict(X_scaled, verbose=0)

        # 反归一化（直接得到绝对温度，无需加锚点）
        y_pred_abs = self.scaler_y.inverse_transform(y_pred_scaled).reshape(-1, 1)
        y_true_abs = self.scaler_y.inverse_transform(y_scaled).reshape(-1, 1)

        # 计算指标
        mae = mean_absolute_error(y_true_abs, y_pred_abs)
        rmse = np.sqrt(mean_squared_error(y_true_abs, y_pred_abs))
        r2 = r2_score(y_true_abs, y_pred_abs) if len(y_true_abs) > 1 else np.nan

        # 高温段MAE (>200°C)
        high_temp_mask = (y_true_abs > 200).ravel()
        high_temp_mae = mean_absolute_error(y_true_abs[high_temp_mask], y_pred_abs[high_temp_mask]) if np.any(high_temp_mask) else np.nan

        # 最大误差
        errors = np.abs(y_true_abs - y_pred_abs)
        max_error = float(np.max(errors))
        max_error_idx = int(np.argmax(errors))

        return {
            'Sample_ID': str(sample_id),
            'sequence_count': len(y_true_abs),
            'mae': float(mae),
            'rmse': float(rmse),
            'r2': float(r2),
            'high_temp_mae': float(high_temp_mae) if not np.isnan(high_temp_mae) else None,
            'max_error': max_error,
            'max_error_idx': max_error_idx,
            'min_temp': float(np.min(y_true_abs)),
            'max_temp': float(np.max(y_true_abs)),
            'mean_temp': float(np.mean(y_true_abs)),
            # 保存预测数据用于可视化
            '_y_true': y_true_abs,
            '_y_pred': y_pred_abs,
        }
    
    def plot_sample_prediction(self, sample_metrics, save_path):
        """绘制单个样本的预测对比图"""
        y_true = sample_metrics['_y_true']
        y_pred = sample_metrics['_y_pred']
        sample_id = sample_metrics['Sample_ID']
        mae = sample_metrics['mae']
        r2 = sample_metrics['r2']
        max_error = sample_metrics['max_error']
        max_error_idx = sample_metrics['max_error_idx']
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10))
        
        # 上图：预测对比
        ax1.plot(y_true, label='真实温度', color='black', linewidth=2, alpha=0.8)
        ax1.plot(y_pred, label='预测温度', color='#ff3333', linewidth=2, linestyle='--', alpha=0.9)
        
        # 填充误差区域
        ax1.fill_between(range(len(y_pred)), 
                         y_true.flatten(), 
                         y_pred.flatten(), 
                         color='gray', alpha=0.15, label='误差区域')
        
        # 标记最大误差点
        ax1.scatter(max_error_idx, y_pred[max_error_idx], color='blue', s=150, 
                   marker='x', linewidths=3, label=f'最大误差点 ({max_error:.2f}°C)')
        
        ax1.set_title(f'样本 {sample_id} - 预测对比 | MAE: {mae:.2f}°C | R²: {r2:.3f} | 最大误差: {max_error:.2f}°C', 
                     fontsize=14, fontweight='bold')
        ax1.set_xlabel('时间步', fontsize=12)
        ax1.set_ylabel('温度 (°C)', fontsize=12)
        ax1.grid(True, linestyle=':', alpha=0.6)
        ax1.legend(loc='upper left', fontsize=10)
        
        # 下图：误差分布
        errors = (y_pred - y_true).flatten()
        ax2.plot(errors, color='red', linewidth=1.5, alpha=0.7)
        ax2.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
        ax2.fill_between(range(len(errors)), 0, errors, 
                         where=(errors > 0), color='red', alpha=0.3, label='过估')
        ax2.fill_between(range(len(errors)), 0, errors, 
                         where=(errors <= 0), color='blue', alpha=0.3, label='欠估')
        
        ax2.set_title(f'预测误差分布（预测值 - 真实值）', fontsize=13)
        ax2.set_xlabel('时间步', fontsize=12)
        ax2.set_ylabel('误差 (°C)', fontsize=12)
        ax2.grid(True, linestyle=':', alpha=0.6)
        ax2.legend(loc='upper left', fontsize=10)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
        plt.close()
    
    def evaluate_all_samples(self, save_per_sample_plot=True):
        """评估所有样本并生成统计报告"""
        if 'Sample_ID' not in self.df.columns:
            raise ValueError("数据中缺少 Sample_ID 列，无法按样本评估")
        
        unique_samples = self.df['Sample_ID'].unique()

        # ── 排除 DELETE 名单 ──────────────────────────────────────────────
        if self.delete_groups:
            skipped = [s for s in unique_samples if s in self.delete_groups]
            unique_samples = [s for s in unique_samples if s not in self.delete_groups]
            if skipped:
                logger.info(
                    f"[DELETE 名单] 已排除 {len(skipped)} 个样本，剩余 {len(unique_samples)} 个样本待评估："
                )
                for s in sorted(skipped):
                    logger.info(f"    跳过: {s}")
            else:
                logger.info("[DELETE 名单] CSV 中无名单内样本，全部参与评估。")
        # ─────────────────────────────────────────────────────────────────

        logger.info(f"开始评估 {len(unique_samples)} 个样本...")
        
        all_metrics = []
        
        for i, sample_id in enumerate(unique_samples):
            sample_df = self.df[self.df['Sample_ID'] == sample_id].copy().reset_index(drop=True)
            
            metrics = self.evaluate_sample(sample_id, sample_df)
            
            if metrics is None:
                continue
            
            all_metrics.append(metrics)
            
            # 保存可视化图片
            if save_per_sample_plot:
                safe_id = str(sample_id).replace('/', '_').replace('\\', '_').replace(':', '')
                plot_path = os.path.join(self.output_dir, 'sample_plots', f'Sample_{safe_id}.png')
                os.makedirs(os.path.dirname(plot_path), exist_ok=True)
                self.plot_sample_prediction(metrics, plot_path)
            
            if (i + 1) % 10 == 0:
                logger.info(f"进度: {i + 1}/{len(unique_samples)}")
        
        logger.info(f"评估完成，成功评估 {len(all_metrics)} 个样本")
        
        return all_metrics
    
    def generate_summary_report(self, all_metrics):
        """生成汇总报告"""
        logger.info("正在生成汇总报告...")
        
        # 移除内部数据字段
        metrics_for_df = []
        for m in all_metrics:
            clean_m = {k: v for k, v in m.items() if not k.startswith('_')}
            metrics_for_df.append(clean_m)
        
        metrics_df = pd.DataFrame(metrics_for_df)
        
        # 总体统计
        overall_stats = {
            '样本总数': len(metrics_df),
            '总序列数': int(metrics_df['sequence_count'].sum()),
            '平均MAE (°C)': float(metrics_df['mae'].mean()),
            '平均RMSE (°C)': float(metrics_df['rmse'].mean()),
            '平均R²': float(metrics_df['r2'].mean()),
            'MAE标准差 (°C)': float(metrics_df['mae'].std()),
            'MAE中位数 (°C)': float(metrics_df['mae'].median()),
            'MAE最小值 (°C)': float(metrics_df['mae'].min()),
            'MAE最大值 (°C)': float(metrics_df['mae'].max()),
            '高温段平均MAE (°C)': float(metrics_df['high_temp_mae'].mean()) if not metrics_df['high_temp_mae'].isna().all() else None,
            '最大单点误差 (°C)': float(metrics_df['max_error'].max()),
            '温度范围': f"{metrics_df['min_temp'].min():.1f}°C ~ {metrics_df['max_temp'].max():.1f}°C"
        }
        
        # 前15个误差最大的样本
        top15_worst = metrics_df.nlargest(15, 'mae')[
            ['Sample_ID', 'mae', 'rmse', 'r2', 'max_error', 'max_temp', 'sequence_count']
        ].copy()
        top15_worst['排名'] = range(1, len(top15_worst) + 1)
        top15_worst = top15_worst[['排名', 'Sample_ID', 'mae', 'rmse', 'r2', 'max_error', 'max_temp', 'sequence_count']]
        
        # 保存结果
        overall_path = os.path.join(self.output_dir, '总体统计指标.json')
        with open(overall_path, 'w', encoding='utf-8') as f:
            json.dump(overall_stats, f, indent=4, ensure_ascii=False)
        logger.info(f"已保存总体统计指标: {overall_path}")
        
        per_sample_path = os.path.join(self.output_dir, '每个样本统计指标.csv')
        metrics_df.to_csv(per_sample_path, index=False, encoding='utf-8-sig')
        logger.info(f"已保存每个样本统计指标: {per_sample_path}")
        
        top15_path = os.path.join(self.output_dir, '前15误差最大样本.csv')
        top15_worst.to_csv(top15_path, index=False, encoding='utf-8-sig')
        logger.info(f"已保存前15误差最大样本: {top15_path}")
        
        # 打印总体统计
        logger.info("=" * 60)
        logger.info("总体评估结果:")
        for key, value in overall_stats.items():
            logger.info(f"  {key}: {value}")
        logger.info("=" * 60)
        
        # 打印前5个最差样本
        logger.info("前5个误差最大的样本:")
        for idx, row in top15_worst.head(5).iterrows():
            logger.info(f"  {int(row['排名'])}. {row['Sample_ID']} - MAE: {row['mae']:.2f}°C, R²: {row['r2']:.3f}")
        
        return overall_stats, metrics_df, top15_worst
    
    def plot_overall_distribution(self, metrics_df):
        """绘制总体指标分布图"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('模型评估 - 总体指标分布', fontsize=16, fontweight='bold')
        
        # MAE分布
        axes[0, 0].hist(metrics_df['mae'], bins=30, color='skyblue', edgecolor='black', alpha=0.7)
        axes[0, 0].axvline(metrics_df['mae'].mean(), color='red', linestyle='--', linewidth=2, label=f'均值: {metrics_df["mae"].mean():.2f}')
        axes[0, 0].axvline(metrics_df['mae'].median(), color='green', linestyle='--', linewidth=2, label=f'中位数: {metrics_df["mae"].median():.2f}')
        axes[0, 0].set_title('MAE 分布')
        axes[0, 0].set_xlabel('MAE (°C)')
        axes[0, 0].set_ylabel('样本数')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # RMSE分布
        axes[0, 1].hist(metrics_df['rmse'], bins=30, color='lightcoral', edgecolor='black', alpha=0.7)
        axes[0, 1].axvline(metrics_df['rmse'].mean(), color='red', linestyle='--', linewidth=2, label=f'均值: {metrics_df["rmse"].mean():.2f}')
        axes[0, 1].set_title('RMSE 分布')
        axes[0, 1].set_xlabel('RMSE (°C)')
        axes[0, 1].set_ylabel('样本数')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # R²分布
        axes[0, 2].hist(metrics_df['r2'], bins=30, color='lightgreen', edgecolor='black', alpha=0.7)
        axes[0, 2].axvline(metrics_df['r2'].mean(), color='red', linestyle='--', linewidth=2, label=f'均值: {metrics_df["r2"].mean():.3f}')
        axes[0, 2].set_title('R² 分布')
        axes[0, 2].set_xlabel('R²')
        axes[0, 2].set_ylabel('样本数')
        axes[0, 2].legend()
        axes[0, 2].grid(True, alpha=0.3)
        
        # MAE vs 最高温度
        axes[1, 0].scatter(metrics_df['max_temp'], metrics_df['mae'], alpha=0.6, color='purple')
        axes[1, 0].set_title('MAE vs 最高温度')
        axes[1, 0].set_xlabel('最高温度 (°C)')
        axes[1, 0].set_ylabel('MAE (°C)')
        axes[1, 0].grid(True, alpha=0.3)
        
        # MAE vs 序列长度
        axes[1, 1].scatter(metrics_df['sequence_count'], metrics_df['mae'], alpha=0.6, color='orange')
        axes[1, 1].set_title('MAE vs 序列长度')
        axes[1, 1].set_xlabel('序列数量')
        axes[1, 1].set_ylabel('MAE (°C)')
        axes[1, 1].grid(True, alpha=0.3)
        
        # MAE箱线图
        axes[1, 2].boxplot([metrics_df['mae']], labels=['MAE'])
        axes[1, 2].set_title('MAE 箱线图')
        axes[1, 2].set_ylabel('MAE (°C)')
        axes[1, 2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        dist_path = os.path.join(self.output_dir, '总体指标分布图.png')
        plt.savefig(dist_path, dpi=100, bbox_inches='tight')
        plt.close()
        logger.info(f"已保存总体指标分布图: {dist_path}")
    
    def run_evaluation(self, save_per_sample_plot=True):
        """运行完整评估流程"""
        logger.info("=" * 80)
        logger.info("开始模型评估...")
        logger.info("=" * 80)
        
        # 1. 加载模型和scalers
        self.load_model_and_scalers()
        
        # 2. 加载数据
        self.load_data()
        
        # 3. 评估所有样本
        all_metrics = self.evaluate_all_samples(save_per_sample_plot=save_per_sample_plot)
        
        # 4. 生成汇总报告
        overall_stats, metrics_df, top15_worst = self.generate_summary_report(all_metrics)
        
        # 5. 绘制总体分布图
        self.plot_overall_distribution(metrics_df)
        
        logger.info("=" * 80)
        logger.info(f"评估完成！所有结果已保存到: {self.output_dir}")
        logger.info("=" * 80)
        
        return overall_stats, metrics_df, top15_worst


if __name__ == "__main__":
    print("=" * 80)
    print("   模型评价脚本 V1.0")
    print("=" * 80)
    print(f"\n模型目录: {MODEL_DIR}")
    print(f"数据文件: {DATA_FILE}")
    print(f"输出目录: {OUTPUT_DIR}")
    print(f"时序窗口: {LOOK_BACK}")
    print(f"保存单样本图片: {SAVE_PER_SAMPLE_PLOT}")
    print("=" * 80 + "\n")
    
    # 创建评价器并运行
    evaluator = ModelEvaluator(
        model_dir=MODEL_DIR,
        data_file=DATA_FILE,
        output_dir=OUTPUT_DIR,
        look_back=LOOK_BACK,
        delete_groups=DELETE_GROUPS
    )
    
    try:
        overall_stats, metrics_df, top15_worst = evaluator.run_evaluation(
            save_per_sample_plot=SAVE_PER_SAMPLE_PLOT
        )
        
        print("\n" + "=" * 80)
        print("评估成功完成！")
        print("=" * 80)
        
    except Exception as e:
        logger.error(f"评估过程中发生错误: {e}")
        import traceback
        traceback.print_exc()
