# -*- coding: utf-8 -*-
"""
精简重构特征版 V4.8 (0425)

特征设计思路：
  去掉冗余的 S7 / S_Median / Center_Temp 绝对温度（信息量高度重叠）
  只保留最强物理约束 + 最有辨识力的动态信息

最终 11 维特征：
  A. 锚点热状态
       S1                  —— 训练锚点（残差 = Target - S1）
       S1_Rise             —— S1 相对起始的热升温幅度
       Center_Temp_Rise    —— 中心热升温幅度
       S7_Rise             —— 最冷传感器热升温幅度（低温端特征）

  B. 空间热分布
       S1_minus_Center     —— S1 与中心温差（边缘-中心梯度）
       Phy_Ring_Std        —— 环形传感器温度标准差（空间不均匀程度）
       Center_minus_S7     —— 中心与最冷点温差（中心-低温梯度）

  C. 功率驱动
       Power               —— 当前功率
       Power_RollingSum_120s —— 120s 历史功率累积（比 60s 更长，适配 look_back=120）

  D. 动态状态代理
       Power_EMA_120       —— 功率 120s 指数加权均值（低频热累积趋势）
       Power_Temp_Mismatch —— log功率累积 - log温升（热惯性失配程度）

目标标签：Target_Delta_S1 = Target_Panel - S1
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

        # ===== 11 维特征（精简重构版）=====
        self.fixed_features = [
            # --- A. 锚点热状态 ---
            'S1',
            'S1_Rise',
            'Center_Temp_Rise',
            'S7_Rise',

            # --- B. 空间热分布 ---
            'S1_minus_Center',
            'S1_minus_S7',
            'Phy_Ring_Std',
            'Center_minus_S7',

            # --- C. 功率驱动 ---
            'Power',
            'Power_RollingSum_120s',

            # --- D. 动态状态代理 ---
            'Power_EMA_120',
            'Power_Temp_Mismatch',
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

            # 传感器排序：S1=最高温 ... Sn=最低温
            temp_matrix = df[temp_cols].values
            sorted_matrix = np.sort(temp_matrix, axis=1)[:, ::-1]

            processed_df = pd.DataFrame()
            for i in range(sorted_matrix.shape[1]):
                processed_df[f'S{i+1}'] = sorted_matrix[:, i]

            processed_df['Power'] = (
                pd.to_numeric(df[power_col], errors='coerce').fillna(0)
                if power_col else 0
            )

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
        """计算 11 维精简重构特征 + 残差标签"""
        if df is None or df.empty:
            return None

        feat = df.copy()
        sensor_cols = [c for c in feat.columns if c.startswith('S') and len(c) <= 2]
        ring_cols = [c for c in sensor_cols if c != 'S1']

        # ===== A. 锚点热状态 =====
        # 使用样本前 10 个点均值作为初始热基线（与 0418 保持一致）
        n_base = min(10, len(feat))
        base_s1     = feat['S1'].iloc[:n_base].mean()
        base_center = feat['Center_Temp'].iloc[:n_base].mean()
        base_s7     = feat['S7'].iloc[:n_base].mean() if 'S7' in feat.columns else base_s1

        feat['S1_Rise']          = feat['S1'] - base_s1
        feat['Center_Temp_Rise'] = feat['Center_Temp'] - base_center
        feat['S7_Rise']          = (feat['S7'] - base_s7) if 'S7' in feat.columns else 0.0

        # ===== B. 空间热分布 =====
        feat['S1_minus_S7'] = feat['S1'] - feat['S7']
        feat['S1_minus_Center'] = feat['S1'] - feat['Center_Temp']
        feat['Center_minus_S7'] = (
            feat['Center_Temp'] - feat['S7'] if 'S7' in feat.columns else 0.0
        )
        feat['Phy_Ring_Std'] = (
            feat[ring_cols].std(axis=1).fillna(0) if ring_cols else 0.0
        )

        # ===== C. 功率驱动 =====
        feat['Power_RollingSum_120s'] = (
            feat['Power'].rolling(window=120, min_periods=1).sum().fillna(0)
        )

        # ===== D. 动态状态代理 =====
        # D1. 低频热累积趋势
        feat['Power_EMA_120'] = (
            feat['Power'].ewm(span=120, adjust=False).mean().fillna(0)
        )

        # D2. 热惯性失配：历史功率累积 vs 温升响应的 log 差值
        #   正值 → 功率累积强但温度还未充分响应（加热中 / 热惯性大）
        #   负值 → 温升已超过当前功率累积（余热释放 / 冷却期）
        feat['Power_Temp_Mismatch'] = (
            np.log1p(feat['Power_RollingSum_120s'].clip(lower=0))
            - np.log1p(feat['S1_Rise'].clip(lower=0))
        )

        # ===== 残差标签 =====
        feat['Target_Delta_S1'] = feat['Target_Panel'] - feat['S1']

        # 缺列兜底
        for col in self.fixed_features:
            if col not in feat.columns:
                feat[col] = 0.0

        final_cols = ['Sample_ID'] + self.fixed_features + ['Target_Panel', 'Target_Delta_S1']
        return feat[final_cols].fillna(0)

    def visualize_verification(self, file_path):
        """生成交互式 HTML 可视化验证报告（含新特征高亮）"""
        try:
            df_pre = self.load_and_preprocess(file_path)
            if df_pre is None:
                return

            df_feat = self.calculate_features(df_pre)
            if df_feat is None or df_feat.empty:
                return

            target_cols = [c for c in ['Target_Panel', 'Target_Delta_S1'] if c in df_feat.columns]
            new_features = ['Power_EMA_120', 'Power_Temp_Mismatch', 'S7_Rise', 'Power_RollingSum_120s']
            plot_cols = self.fixed_features + target_cols

            scaler = StandardScaler()
            df_scaled = pd.DataFrame(
                scaler.fit_transform(df_feat[plot_cols]),
                columns=plot_cols,
                index=df_feat.index
            )

            fig = make_subplots(
                rows=2, cols=1,
                subplot_titles=["特征与标签趋势对比 (标准化)", "原始温度与残差"],
                vertical_spacing=0.1
            )

            # 上图：标准化趋势
            for col in plot_cols:
                is_target  = col in target_cols
                is_new     = col in new_features
                line_style = dict(
                    width=3 if is_target else (2 if is_new else 1),
                    dash='dash' if is_new else 'solid'
                )
                fig.add_trace(
                    go.Scatter(
                        x=df_feat.index,
                        y=df_scaled[col],
                        name=f"{col}(Std){' [新]' if is_new else ''}",
                        line=line_style,
                        opacity=1.0 if (is_target or is_new) else 0.6
                    ),
                    row=1, col=1
                )

            # 下图：原始值
            raw_traces = [
                ('Target_Panel',       '面板温度(原始)',     'red',    'solid', 2),
                ('S1',                 'S1(原始)',           'green',  'solid', 1.5),
                ('Power_EMA_120',      'Power_EMA_120 [新]','orange', 'dash',  1.5),
                ('Power_Temp_Mismatch','Mismatch [新]',     'purple', 'dash',  1.5),
                ('Target_Delta_S1',    '残差标签(原始)',     'blue',   'dash',  1),
            ]
            for col, name, color, dash, width in raw_traces:
                if col in df_feat.columns:
                    fig.add_trace(
                        go.Scatter(
                            x=df_feat.index,
                            y=df_feat[col],
                            name=name,
                            line=dict(color=color, dash=dash, width=width)
                        ),
                        row=2, col=1
                    )

            fig.update_layout(
                height=900,
                title_text=f"V4.8 精简重构特征验证报告: {os.path.basename(file_path)}"
            )

            output_html = os.path.join(
                self.output_dir, f"Viz_{os.path.basename(file_path)}.html"
            )
            fig.write_html(output_html)
            logger.info(f"可视化报告已保存: {output_html}")

        except Exception as e:
            logger.error(f"可视化失败 {file_path}: {e}")

    def run(self):
        print(">>> 启动精简重构特征生成 V4.8（0425版）")
        print(f"  |-- 输入目录: {self.input_dir}")
        print(f"  |-- 目标特征数: {len(self.fixed_features)} 维")
        print(f"  |-- 标签: Target_Delta_S1 = Target_Panel - S1")
        print(f"  |-- 特征列表: {self.fixed_features}")

        csv_files = glob.glob(os.path.join(self.input_dir, "*.csv"))
        if not csv_files:
            print(">>> 错误: 输入目录下未找到任何 CSV 文件")
            return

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
            print(f">>> 特征维度: {len(self.fixed_features)} 维")
            print("-" * 60)

            with open(
                os.path.join(self.output_dir, "fixed_features_list_residual.txt"),
                "w", encoding="utf-8"
            ) as fout:
                fout.write("\n".join(self.fixed_features))

            # 可视化前 3 个样本供验证
            for f in csv_files[:3]:
                self.visualize_verification(f)
        else:
            print(">>> 错误: 未能生成任何数据，请检查输入目录")


if __name__ == "__main__":
    INPUT_DIR  = r"F:\温度模型\面板温度实验数据汇总\长样本"
    OUTPUT_DIR = r"F:\温度模型\面板温度实验数据汇总\长样本\特征0424_精简重构版"

    generator = LSTMFeatureGenResidualV48(INPUT_DIR, OUTPUT_DIR)
    generator.run()
