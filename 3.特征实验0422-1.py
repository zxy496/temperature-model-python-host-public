# -*- coding: utf-8 -*-
"""
残差标签 + V1骨架重构版 特征工程脚本
版本：V4.6.1

核心思想：
1. 保留 V1 的主逻辑：绝对热状态 + 空间分布 + 功率驱动
2. 目标不再直接预测 Target_Panel，而是预测：
       Target_Delta_S1 = Target_Panel - S1
3. 去掉容易带来滞后或噪声放大的特征：
       - S1_mean_10s
       - Center_Temp_mean_10s
       - Power_Delta
       - Power_CumSum
       - 高阶形态统计量（Kurtosis / Skew）
       - 比值特征（Phy_Center_Ring_Ratio）
4. 保留更直接、更稳定、更物理的状态特征
5. 对 S1 / S7 / S_Median / Center_Temp 先做平滑，再构造新增动态特征，尽量压低噪声
"""

import os
import glob
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
except ImportError:
    print("正在安装 plotly ...")
    os.system("pip install plotly")
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class LSTMFeatureGenResidualV46:
    def __init__(self, input_dir, output_dir):
        self.input_dir = input_dir
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        # ===== 新 19 维特征 =====
        # A. 绝对热状态
        # B. 空间热分布
        # C. 功率驱动与功率历史
        # D. 相对热状态（残差学习辅助）
        # E. 平滑后的动态阶段特征
        self.fixed_features = [
            # --- A. 绝对热状态 ---
            'S1',
            'S7',
            'S_Median',
            'Center_Temp',

            # --- B. 空间热分布 ---
            'S1_minus_S7',
            'S1_minus_Center',
            'Center_minus_S7',
            'Phy_Ring_Std',

            # --- C. 功率驱动 ---
            'Power',
            'Power_RollingSum_60s',
            'Power_RollingMean_30s',
            'Power_RollingStd_30s',

            # --- D. 相对热状态 ---
            'S1_Rise',
            'Center_Temp_Rise',

            # --- E. 平滑后的动态阶段特征 ---
            # # 'S_Median_Rise_10s',
            # 'S_Median_Rise_60s',
            # 'Center_Temp_Rise_10s',
            # # 'Center_Temp_Rise_60s',
            'Power_Temp_Mismatch'
        ]

    def load_and_preprocess(self, file_path):
        """读取原始 CSV，并做基础空间对齐"""
        try:
            try:
                df = pd.read_csv(file_path, encoding='utf-8-sig')
            except Exception:
                df = pd.read_csv(file_path, encoding='gbk')

            temp_cols = [c for c in df.columns if '滤波' in c and '温度' in c and 'AD' in c]
            power_col = next((c for c in df.columns if '功率' in c), None)
            target_col = '面板温度'

            if not temp_cols or target_col not in df.columns:
                logger.warning(f"跳过文件（缺少必要列）: {file_path}")
                return None

            # 中心物理传感器优先使用 AD7
            center_sensor_col = next((c for c in temp_cols if 'AD7' in c), None)

            # 传感器排序：S1=最高温 ... S7=最低温
            temp_matrix = df[temp_cols].values
            sorted_matrix = np.sort(temp_matrix, axis=1)[:, ::-1]

            processed_df = pd.DataFrame()
            for i in range(sorted_matrix.shape[1]):
                processed_df[f'S{i+1}'] = sorted_matrix[:, i]

            processed_df['Power'] = pd.to_numeric(df[power_col], errors='coerce').fillna(0) if power_col else 0

            if center_sensor_col:
                processed_df['Center_Temp'] = pd.to_numeric(df[center_sensor_col], errors='coerce')
            else:
                center_idx = min(len(temp_cols) // 2 + 1, sorted_matrix.shape[1])
                processed_df['Center_Temp'] = processed_df[f'S{center_idx}']

            processed_df['Target_Panel'] = pd.to_numeric(df[target_col], errors='coerce')
            processed_df['Sample_ID'] = os.path.basename(file_path).split('.')[0]

            processed_df = processed_df.replace([np.inf, -np.inf], np.nan).dropna()
            if processed_df.empty:
                return None

            return processed_df

        except Exception as e:
            logger.error(f"文件读取失败 {file_path}: {e}")
            return None

    def calculate_features(self, df):
        """计算新 19 维特征 + 残差标签"""
        if df is None or df.empty:
            return None

        feat = df.copy()
        sensor_cols = [c for c in feat.columns if c.startswith('S') and len(c) <= 2]
        ring_cols = [c for c in sensor_cols if c != 'S1']

        # ===== A. 绝对热状态 =====
        feat['S_Median'] = feat[sensor_cols].median(axis=1)

        # 对关键温度状态先做平滑，并直接用平滑后的状态参与后续特征构造
        raw_s1 = feat['S1'].copy()
        raw_s7 = feat['S7'].copy()
        raw_s_median = feat['S_Median'].copy()
        raw_center = feat['Center_Temp'].copy()

        feat['S1'] = raw_s1.rolling(window=10, min_periods=1).mean().fillna(0)
        feat['S7'] = raw_s7.rolling(window=10, min_periods=1).mean().fillna(0)
        feat['S_Median'] = raw_s_median.rolling(window=10, min_periods=1).mean().fillna(0)
        feat['Center_Temp'] = raw_center.rolling(window=10, min_periods=1).mean().fillna(0)

        # ===== D. 相对热状态 =====
        # 使用样本前 10 个点均值作为初始热基线
        base_s1 = feat['S1'].iloc[:10].mean() if len(feat) >= 10 else feat['S1'].iloc[0]
        base_center = feat['Center_Temp'].iloc[:10].mean() if len(feat) >= 10 else feat['Center_Temp'].iloc[0]

        feat['S1_Rise'] = feat['S1'] - base_s1
        feat['Center_Temp_Rise'] = feat['Center_Temp'] - base_center

        # ===== B. 空间热分布 =====
        feat['S1_minus_S7'] = feat['S1'] - feat['S7']
        feat['S1_minus_Center'] = feat['S1'] - feat['Center_Temp']
        feat['Center_minus_S7'] = feat['Center_Temp'] - feat['S7']

        if ring_cols:
            feat['Phy_Ring_Std'] = feat[ring_cols].std(axis=1).fillna(0)
        else:
            feat['Phy_Ring_Std'] = 0

        # ===== C. 功率驱动 =====
        feat['Power_RollingSum_60s'] = feat['Power'].rolling(window=60, min_periods=1).sum().fillna(0)
        feat['Power_RollingMean_30s'] = feat['Power'].rolling(window=30, min_periods=1).mean().fillna(0)
        feat['Power_RollingStd_30s'] = feat['Power'].rolling(window=30, min_periods=1).std().fillna(0)

        # ===== E. 平滑后的动态阶段特征 =====
        # 基于已平滑的温度状态先构造动态量，再对动态量追加一次平滑，进一步压噪
        feat['S_Median_Rise_10s'] = feat['S_Median'].diff(periods=10).rolling(window=10, min_periods=1).mean().fillna(0)
        feat['S_Median_Rise_60s'] = feat['S_Median'].diff(periods=60).rolling(window=10, min_periods=1).mean().fillna(0)
        feat['Center_Temp_Rise_10s'] = feat['Center_Temp'].diff(periods=10).rolling(window=10, min_periods=1).mean().fillna(0)
        feat['Center_Temp_Rise_60s'] = feat['Center_Temp'].diff(periods=60).rolling(window=10, min_periods=1).mean().fillna(0)
        feat['Power_Temp_Mismatch'] = (
            np.log1p(feat['Power_RollingSum_60s'].clip(lower=0)) - np.log1p(feat['S1_Rise'].clip(lower=0))
        ).rolling(window=10, min_periods=1).mean().fillna(0)

        # ===== 残差标签 =====
        feat['Target_Delta_S1'] = feat['Target_Panel'] - feat['S1']

        # 缺列兜底
        for col in self.fixed_features:
            if col not in feat.columns:
                feat[col] = 0

        final_cols = ['Sample_ID'] + self.fixed_features + ['Target_Panel', 'Target_Delta_S1']
        return feat[final_cols].fillna(0)

    def visualize_verification(self, file_path):
        """生成交互式 HTML 可视化验证报告"""
        try:
            df_pre = self.load_and_preprocess(file_path)
            if df_pre is None:
                return

            df_feat = self.calculate_features(df_pre)
            if df_feat is None or df_feat.empty:
                return

            target_cols = [c for c in ['Target_Panel', 'Target_Delta_S1'] if c in df_feat.columns]
            plot_cols = self.fixed_features + target_cols

            scaler = StandardScaler()
            df_scaled = pd.DataFrame(
                scaler.fit_transform(df_feat[plot_cols]),
                columns=plot_cols,
                index=df_feat.index
            )

            fig = make_subplots(
                rows=2,
                cols=1,
                subplot_titles=["特征与标签趋势对比 (标准化)", "原始温度与残差"],
                vertical_spacing=0.1
            )

            # 上图：标准化后的趋势
            for col in plot_cols:
                is_target = col in target_cols
                fig.add_trace(
                    go.Scatter(
                        x=df_feat.index,
                        y=df_scaled[col],
                        name=f"{col}(Std)",
                        line=dict(width=3 if is_target else 1),
                        opacity=1.0 if is_target else 0.7
                    ),
                    row=1, col=1
                )

            # 下图：原始值
            if 'Target_Panel' in df_feat.columns:
                fig.add_trace(
                    go.Scatter(
                        x=df_feat.index,
                        y=df_feat['Target_Panel'],
                        name="面板温度(原始)",
                        line=dict(color='red', width=2)
                    ),
                    row=2, col=1
                )
            if 'S1' in df_feat.columns:
                fig.add_trace(
                    go.Scatter(
                        x=df_feat.index,
                        y=df_feat['S1'],
                        name="S1(原始)",
                        line=dict(color='green', width=2)
                    ),
                    row=2, col=1
                )
            if 'S7' in df_feat.columns:
                fig.add_trace(
                    go.Scatter(
                        x=df_feat.index,
                        y=df_feat['S7'],
                        name="S7(原始)",
                        line=dict(color='purple', width=1.5, dash='dot')
                    ),
                    row=2, col=1
                )
            if 'Target_Delta_S1' in df_feat.columns:
                fig.add_trace(
                    go.Scatter(
                        x=df_feat.index,
                        y=df_feat['Target_Delta_S1'],
                        name="残差标签(原始)",
                        line=dict(color='blue', dash='dash')
                    ),
                    row=2, col=1
                )

            fig.update_layout(
                height=850,
                title_text=f"分析报告: {os.path.basename(file_path)}"
            )

            output_html = os.path.join(self.output_dir, f"Viz_{os.path.basename(file_path)}.html")
            fig.write_html(output_html)
            logger.info(f"可视化报告已保存: {output_html}")

        except Exception as e:
            logger.error(f"可视化失败 {file_path}: {e}")

    def run(self):
        print(">>> 启动残差版 19 特征直接生成（V4.6.1 - 平滑动态增强版）")
        print(f"  |-- 输入目录: {self.input_dir}")
        print(f"  |-- 目标特征数: {len(self.fixed_features)} 个")
        print(f"  |-- 标签: Target_Delta_S1 = Target_Panel - S1")
        print("  |-- 新增逻辑: 对 S1 / S7 / S_Median / Center_Temp 先做平滑，再构造动态阶段特征")

        csv_files = glob.glob(os.path.join(self.input_dir, "*.csv"))
        all_data = []

        for i, f in enumerate(csv_files):
            if i % 10 == 0:
                print(f"  |-- 处理进度: {i}/{len(csv_files)}")

            df_pre = self.load_and_preprocess(f)
            if df_pre is not None:
                df_feat = self.calculate_features(df_pre)
                if df_feat is not None and not df_feat.empty:
                    all_data.append(df_feat)

        if all_data:
            full_df = pd.concat(all_data, ignore_index=True)
            out_path = os.path.join(self.output_dir, "lstm_training_data_residual.csv")
            full_df.to_csv(out_path, index=False, encoding='utf-8-sig')

            print("-" * 60)
            print(f">>> 成功生成训练数据: {out_path}")
            print(f">>> 数据形状: {full_df.shape}")
            print(f">>> 包含特征: {self.fixed_features}")
            print("-" * 60)

            with open(os.path.join(self.output_dir, "fixed_features_list_residual.txt"), "w", encoding="utf-8") as f:
                f.write("\n".join(self.fixed_features))

            for f in csv_files[:3]:
                self.visualize_verification(f)
        else:
            print(">>> 错误: 未能生成任何数据，请检查输入目录")


if __name__ == "__main__":
    INPUT_DIR = r"F:\温度模型\面板温度实验数据汇总\长样本"
    OUTPUT_DIR = r"F:\温度模型\面板温度实验数据汇总\长样本\特征0422-1滤波版"

    generator = LSTMFeatureGenResidualV46(INPUT_DIR, OUTPUT_DIR)
    generator.run()
