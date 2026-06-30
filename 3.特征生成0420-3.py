# -*- coding: utf-8 -*-
"""
残差标签 + 双时间尺度原始动态版
版本：V4.8 (0420-3)

核心思想：
1. 回归 0418 的稳定空间骨架，不再继续堆叠手工混合公式特征。
2. 保留 S1 为残差锚点：
       Target_Delta_S1 = Target_Panel - S1
3. 删除 Power_Temp_Mismatch，改用双时间尺度“平滑后动态量”表达阶段信息：
       - Power_RollingMean_10s / Power_RollingMean_60s
       - 先平滑，再做 10s / 60s 差分的 S_Median / Center_Temp 热响应
4. 目标是让模型自己学习“短时变化”和“长时热惯性”的关系，同时尽量压低高频噪声对动态特征的污染。
"""

import os
import glob
import logging
import numpy as np
import pandas as pd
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


class LSTMFeatureGenResidualV48:
    def __init__(self, input_dir, output_dir):
        self.input_dir = input_dir
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        # ===== 16 维特征（0420-3版本）=====
        # A. 绝对热状态
        # B. 空间热分布
        # C. 功率双时间尺度
        # D. 温度响应双时间尺度（先平滑，再取长步长差分）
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

            # --- C. 功率双时间尺度 ---
            'Power',
            'Power_RollingMean_10s',
            'Power_RollingMean_60s',
            'Power_RollingStd_30s',

            # --- D. 温度响应双时间尺度 ---
            'S_Median_Rise_10s',
            'S_Median_Rise_60s',
            'Center_Temp_Rise_10s',
            'Center_Temp_Rise_60s'
            
        ]

    def load_and_preprocess(self, file_path):
        """读取原始 CSV，并做基础空间对齐。"""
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
        """计算双时间尺度 16 维特征 + 残差标签。"""
        if df is None or df.empty:
            return None

        feat = df.copy()
        sensor_cols = [c for c in feat.columns if c.startswith('S') and len(c) <= 2]
        ring_cols = [c for c in sensor_cols if c != 'S1']

        # ===== A. 绝对热状态 =====
        feat['S_Median'] = feat[sensor_cols].median(axis=1)

        # ===== B. 空间热分布 =====
        feat['S1_minus_S7'] = feat['S1'] - feat['S7']
        feat['S1_minus_Center'] = feat['S1'] - feat['Center_Temp']
        feat['Center_minus_S7'] = feat['Center_Temp'] - feat['S7']

        if ring_cols:
            feat['Phy_Ring_Std'] = feat[ring_cols].std(axis=1).fillna(0)
        else:
            feat['Phy_Ring_Std'] = 0

        # ===== C. 功率双时间尺度 =====
        feat['Power_RollingMean_10s'] = feat['Power'].rolling(window=10, min_periods=1).mean().fillna(0)
        feat['Power_RollingMean_60s'] = feat['Power'].rolling(window=60, min_periods=1).mean().fillna(0)
        feat['Power_RollingStd_30s'] = feat['Power'].rolling(window=30, min_periods=1).std().fillna(0)

        # ===== D. 温度响应双时间尺度 =====
        # 先平滑，再做长步长差分，降低原始测温抖动带来的噪声
        smedian_smooth_10 = feat['S_Median'].rolling(window=10, min_periods=1).mean().fillna(0)
        smedian_smooth_60 = feat['S_Median'].rolling(window=60, min_periods=1).mean().fillna(0)
        center_smooth_10 = feat['Center_Temp'].rolling(window=10, min_periods=1).mean().fillna(0)
        center_smooth_60 = feat['Center_Temp'].rolling(window=60, min_periods=1).mean().fillna(0)

        feat['S_Median_Rise_10s'] = smedian_smooth_10.diff(periods=10).fillna(0)
        feat['S_Median_Rise_60s'] = smedian_smooth_60.diff(periods=60).fillna(0)
        feat['Center_Temp_Rise_10s'] = center_smooth_10.diff(periods=10).fillna(0)
        feat['Center_Temp_Rise_60s'] = center_smooth_60.diff(periods=60).fillna(0)

        # ===== 残差标签 =====
        feat['Target_Delta_S1'] = feat['Target_Panel'] - feat['S1']

        for col in self.fixed_features:
            if col not in feat.columns:
                feat[col] = 0

        final_cols = ['Sample_ID'] + self.fixed_features + ['Target_Panel', 'Target_Delta_S1']
        return feat[final_cols].fillna(0)

    def visualize_verification(self, file_path):
        """生成交互式 HTML 可视化验证报告。"""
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
            if 'S_Median' in df_feat.columns:
                fig.add_trace(
                    go.Scatter(
                        x=df_feat.index,
                        y=df_feat['S_Median'],
                        name="S_Median(原始)",
                        line=dict(color='orange', width=1.5, dash='dot')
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
                title_text=f"分析报告 (V4.8-双时间尺度版): {os.path.basename(file_path)}"
            )

            output_html = os.path.join(self.output_dir, f"Viz_{os.path.basename(file_path)}.html")
            fig.write_html(output_html)
            logger.info(f"可视化报告已保存: {output_html}")

        except Exception as e:
            logger.error(f"可视化失败 {file_path}: {e}")

    def run(self):
        print("=" * 60)
        print("   残差版 16 特征生成（V4.8 - 双时间尺度原始动态版）")
        print("=" * 60)
        print(f"  |-- 输入目录: {self.input_dir}")
        print(f"  |-- 目标特征数: {len(self.fixed_features)} 个")
        print(f"  |-- 核心改进:")
        print(f"      - 保留: 0418 的强空间骨架")
        print(f"      - 删除: Power_Temp_Mismatch")
        print(f"      - 新增: 双时间尺度功率 + 先平滑后差分的双时间尺度热响应")
        print(f"  |-- 标签: Target_Delta_S1 = Target_Panel - S1")
        print()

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
    OUTPUT_DIR = r"F:\温度模型\面板温度实验数据汇总\长样本\特征0420-3_双时间尺度新"

    generator = LSTMFeatureGenResidualV48(INPUT_DIR, OUTPUT_DIR)
    generator.run()
