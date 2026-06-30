# -*- coding: utf-8 -*-
"""
实验 C：0418基线 + Power_EMA_120
在 0418 的 14 维特征基础上，只增加一个低频动态特征：
    Power_EMA_120 = 功率的 120 秒指数加权移动平均
物理含义：捕捉更长时间尺度的热累积趋势，低噪声，不放大突变。

对照基准：3.特征生成0418.py（14维特征）
本版本：15维特征（+1）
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


class LSTMFeatureGenResidualV46_C_EMA120:
    """
    实验C：0418基线 + Power_EMA_120
    """
    def __init__(self, input_dir, output_dir):
        self.input_dir = input_dir
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        # ===== 15 维特征（0418原14维 + Power_EMA_120）=====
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

            # --- C+. 低频热累积（新增，实验C核心）---
            'Power_EMA_120',

            # --- D. 相对热状态 ---
            'S1_Rise',
            'Center_Temp_Rise',
        ]

    def load_and_preprocess(self, file_path):
        """读取原始 CSV，并做基础空间对齐（与0418完全一致）"""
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

            center_sensor_col = next((c for c in temp_cols if 'AD7' in c), None)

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
        """计算 15 维特征 + 残差标签（0418全部保留，新增Power_EMA_120）"""
        if df is None or df.empty:
            return None

        feat = df.copy()
        sensor_cols = [c for c in feat.columns if c.startswith('S') and len(c) <= 2]
        ring_cols = [c for c in sensor_cols if c != 'S1']

        # ===== A. 绝对热状态 =====
        feat['S_Median'] = feat[sensor_cols].median(axis=1)

        # ===== D. 相对热状态 =====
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

        # ===== C. 功率驱动（与0418一致）=====
        feat['Power_RollingSum_60s'] = feat['Power'].rolling(window=60, min_periods=1).sum().fillna(0)
        feat['Power_RollingMean_30s'] = feat['Power'].rolling(window=30, min_periods=1).mean().fillna(0)
        feat['Power_RollingStd_30s'] = feat['Power'].rolling(window=30, min_periods=1).std().fillna(0)

        # ===== C+. 新增：Power_EMA_120（实验C核心）=====
        # span=120 对应约 120 秒的指数加权平均，捕捉低频热累积趋势
        # adjust=False 保持递推形式，适合时序建模
        feat['Power_EMA_120'] = feat['Power'].ewm(span=120, adjust=False).mean().fillna(0)

        # ===== 残差标签 =====
        feat['Target_Delta_S1'] = feat['Target_Panel'] - feat['S1']

        # 缺列兜底
        for col in self.fixed_features:
            if col not in feat.columns:
                feat[col] = 0

        final_cols = ['Sample_ID'] + self.fixed_features + ['Target_Panel', 'Target_Delta_S1']
        return feat[final_cols].fillna(0)

    def visualize_verification(self, file_path):
        """生成交互式 HTML 可视化验证报告（与0418一致）"""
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
                is_new = col == 'Power_EMA_120'
                fig.add_trace(
                    go.Scatter(
                        x=df_feat.index,
                        y=df_scaled[col],
                        name=f"{col}(Std)" + (" [新]" if is_new else ""),
                        line=dict(
                            width=3 if is_target else (2 if is_new else 1),
                            dash='dash' if is_new else 'solid'
                        ),
                        opacity=1.0 if (is_target or is_new) else 0.7
                    ),
                    row=1, col=1
                )

            if 'Target_Panel' in df_feat.columns:
                fig.add_trace(
                    go.Scatter(x=df_feat.index, y=df_feat['Target_Panel'],
                               name="面板温度(原始)", line=dict(color='red', width=2)),
                    row=2, col=1
                )
            if 'S1' in df_feat.columns:
                fig.add_trace(
                    go.Scatter(x=df_feat.index, y=df_feat['S1'],
                               name="S1(原始)", line=dict(color='green', width=2)),
                    row=2, col=1
                )
            if 'Power_EMA_120' in df_feat.columns:
                fig.add_trace(
                    go.Scatter(x=df_feat.index, y=df_feat['Power_EMA_120'],
                               name="Power_EMA_120 [新]",
                               line=dict(color='orange', width=2, dash='dash')),
                    row=2, col=1
                )
            if 'Target_Delta_S1' in df_feat.columns:
                fig.add_trace(
                    go.Scatter(x=df_feat.index, y=df_feat['Target_Delta_S1'],
                               name="残差标签(原始)", line=dict(color='blue', dash='dash')),
                    row=2, col=1
                )

            fig.update_layout(
                height=850,
                title_text=f"实验C验证报告: {os.path.basename(file_path)}"
            )

            output_html = os.path.join(self.output_dir, f"Viz_{os.path.basename(file_path)}.html")
            fig.write_html(output_html)
            logger.info(f"可视化报告已保存: {output_html}")

        except Exception as e:
            logger.error(f"可视化失败 {file_path}: {e}")

    def run(self):
        print(">>> 启动实验C：0418基线 + Power_EMA_120")
        print(f"  |-- 输入目录: {self.input_dir}")
        print(f"  |-- 特征数: {len(self.fixed_features)} 个（0418原14维 + Power_EMA_120）")
        print(f"  |-- 标签: Target_Delta_S1 = Target_Panel - S1")
        print(f"  |-- 新增特征: Power_EMA_120 (span=120, adjust=False)")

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
            print(f">>> 特征列表:")
            for i, f in enumerate(self.fixed_features):
                mark = " ← [新增]" if f == 'Power_EMA_120' else ""
                print(f"      {i+1:02d}. {f}{mark}")
            print("-" * 60)

            with open(os.path.join(self.output_dir, "fixed_features_list_residual.txt"), "w", encoding="utf-8") as f:
                f.write("\n".join(self.fixed_features))

            for f in csv_files[:3]:
                self.visualize_verification(f)
        else:
            print(">>> 错误: 未能生成任何数据，请检查输入目录")


if __name__ == "__main__":
    INPUT_DIR  = r"F:\温度模型\面板温度实验数据汇总\长样本"
    OUTPUT_DIR = r"F:\温度模型\面板温度实验数据汇总\长样本\特征0423C_EMA120残差版"

    generator = LSTMFeatureGenResidualV46_C_EMA120(INPUT_DIR, OUTPUT_DIR)
    generator.run()
