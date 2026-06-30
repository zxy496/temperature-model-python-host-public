# -*- coding: utf-8 -*-
"""
特征生成 v0509（0418 主线，删除 Power_RollingMean_30s → 16维）

特征集合（16 维）：
  A. 绝对热状态（4）
      1.  S1                   - 最高传感器温度
      2.  S7                   - 最低传感器温度
      3.  S_Median             - 传感器温度中位数
      4.  Center_Temp          - 中心传感器温度

  B. 空间热分布（5）
      5.  S1_minus_S7          - 最高与最低温差
      6.  S1_minus_Center      - 最高与中心温差
      7.  Center_minus_S7      - 中心与最低温差
      8.  S1_minus_S_Median    - 最高温与中位数之差
      9.  Phy_Ring_Std         - 环形传感器标准差

  C. 功率驱动（3）
      10. Power                - 当前功率
      11. Power_RollingSum_60s  - 60秒功率累积（热量代理）
      12. Power_EMA_120         - 120点功率指数移动平均（低频热趋势）

  D. 相对热状态（4）
      13. S1_Rise              - 最高温相对起点升温
      14. Center_Temp_Rise     - 中心温相对起点升温
      15. S_Median_Rise        - 中位温相对起点升温
      16. S7_Rise              - 最低温相对起点升温

移除记录：
  - Power_RollingMean_30s : 与 Power_EMA_120 高度冗余（同为功率平滑，EMA 更低噪）
  - Power_RollingStd_30s  : 未进入 Top10（0418基线已移除）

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


class LSTMFeatureGenResidualV49:
    def __init__(self, input_dir, output_dir):
        self.input_dir = input_dir
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        # ===== 16维特征集（v0509：删除 Power_RollingMean_30s）=====
        self.fixed_features = [
            'S1',
            'S7',
            'S_Median',
            'Center_Temp',
            'S1_minus_S7',
            'S1_minus_Center',
            'Center_minus_S7',
            # 'S1_minus_S_Median',
            'Phy_Ring_Std',
            'Power',
            'Power_RollingSum_60s',
            'Power_EMA_120',
            'S1_Rise',
            'Center_Temp_Rise',
            # 'S_Median_Rise',
            'S7_Rise',
        ]

    # ------------------------------------------------------------------
    def load_and_preprocess(self, file_path):
        """读取原始 CSV，做基础空间对齐（与0418一致）"""
        try:
            try:
                df = pd.read_csv(file_path, encoding='utf-8-sig')
            except Exception:
                df = pd.read_csv(file_path, encoding='gbk')

            temp_cols  = [c for c in df.columns if '滤波' in c and '温度' in c and 'AD' in c]
            power_col  = next((c for c in df.columns if '功率' in c), None)
            target_col = '面板温度'

            if not temp_cols or target_col not in df.columns:
                logger.warning(f"跳过文件（缺少必要列）: {file_path}")
                return None

            center_sensor_col = next((c for c in temp_cols if 'AD7' in c), None)

            temp_matrix   = df[temp_cols].values
            sorted_matrix = np.sort(temp_matrix, axis=1)[:, ::-1]

            processed_df = pd.DataFrame()
            for i in range(sorted_matrix.shape[1]):
                processed_df[f'S{i+1}'] = sorted_matrix[:, i]

            processed_df['Power'] = (
                pd.to_numeric(df[power_col], errors='coerce').fillna(0)
                if power_col else 0
            )

            if center_sensor_col:
                processed_df['Center_Temp'] = pd.to_numeric(
                    df[center_sensor_col], errors='coerce'
                )
            else:
                center_idx = min(len(temp_cols) // 2 + 1, sorted_matrix.shape[1])
                processed_df['Center_Temp'] = processed_df[f'S{center_idx}']

            processed_df['Target_Panel'] = pd.to_numeric(df[target_col], errors='coerce')
            processed_df['Sample_ID']    = os.path.basename(file_path).split('.')[0]

            processed_df = processed_df.replace([np.inf, -np.inf], np.nan).dropna()
            return None if processed_df.empty else processed_df

        except Exception as e:
            logger.error(f"文件读取失败 {file_path}: {e}")
            return None

    # ------------------------------------------------------------------
    def calculate_features(self, df):
        """计算16维特征集（v0509：删除 Power_RollingMean_30s）。"""
        if df is None or df.empty:
            return None

        feat        = df.copy()
        sensor_cols = [c for c in feat.columns if c.startswith('S') and len(c) <= 2]
        ring_cols   = [c for c in sensor_cols if c != 'S1']

        feat['S_Median'] = feat[sensor_cols].median(axis=1)

        n_base = min(10, len(feat))
        base_s1     = feat['S1'].iloc[:n_base].mean()
        base_s7     = feat['S7'].iloc[:n_base].mean()
        base_center = feat['Center_Temp'].iloc[:n_base].mean()
        base_median = feat['S_Median'].iloc[:n_base].mean()
        feat['S1_Rise']          = feat['S1']          - base_s1
        feat['S7_Rise']          = feat['S7']          - base_s7
        feat['Center_Temp_Rise'] = feat['Center_Temp'] - base_center
        feat['S_Median_Rise']    = feat['S_Median']    - base_median

        feat['S1_minus_S7']       = feat['S1']          - feat['S7']
        feat['S1_minus_Center']   = feat['S1']          - feat['Center_Temp']
        feat['Center_minus_S7']   = feat['Center_Temp'] - feat['S7']
        feat['S1_minus_S_Median'] = feat['S1']          - feat['S_Median']

        if ring_cols:
            feat['Phy_Ring_Std'] = feat[ring_cols].std(axis=1).fillna(0)
        else:
            feat['Phy_Ring_Std'] = 0.0

        feat['Power_RollingSum_60s']  = feat['Power'].rolling(window=60, min_periods=1).sum().fillna(0)
        feat['Power_RollingMean_30s'] = feat['Power'].rolling(window=30, min_periods=1).mean().fillna(0)
        feat['Power_EMA_120']         = feat['Power'].ewm(span=120, adjust=False).mean().fillna(0)

        feat['Target_Delta_S1'] = feat['Target_Panel'] - feat['S1']

        for col in self.fixed_features:
            if col not in feat.columns:
                feat[col] = 0.0

        final_cols = ['Sample_ID'] + self.fixed_features + ['Target_Panel', 'Target_Delta_S1']
        return feat[final_cols].fillna(0)

    # ------------------------------------------------------------------
    def visualize_verification(self, file_path):
        """生成交互式 HTML 可视化验证报告"""
        try:
            df_pre  = self.load_and_preprocess(file_path)
            df_feat = self.calculate_features(df_pre)
            if df_feat is None or df_feat.empty:
                return

            target_cols  = [c for c in ['Target_Panel', 'Target_Delta_S1'] if c in df_feat.columns]
            highlight_features = ['Power_EMA_120', 'S7_Rise', 'Power_RollingSum_60s']
            plot_cols    = self.fixed_features + target_cols

            scaler    = StandardScaler()
            df_scaled = pd.DataFrame(
                scaler.fit_transform(df_feat[plot_cols]),
                columns=plot_cols, index=df_feat.index
            )

            fig = make_subplots(
                rows=2, cols=1,
                subplot_titles=["特征与标签趋势对比 (标准化)", "原始温度与关键特征"],
                vertical_spacing=0.1
            )

            for col in plot_cols:
                is_target = col in target_cols
                is_new    = col in highlight_features
                fig.add_trace(
                    go.Scatter(
                        x=df_feat.index,
                        y=df_scaled[col],
                        name=f"{col}(Std){' [关键]' if is_new else ''}",
                        line=dict(
                            width=3 if is_target else (2 if is_new else 1),
                            dash='dash' if is_new else 'solid'
                        ),
                        opacity=1.0 if (is_target or is_new) else 0.55
                    ),
                    row=1, col=1
                )

            raw_traces = [
                ('Target_Panel',     '面板温度(原始)',   'red',    'solid', 2.0),
                ('S1',               'S1(原始)',         'green',  'solid', 1.5),
                ('Power_EMA_120',    'Power_EMA_120',    'orange', 'dash',  1.5),
                ('S7_Rise',          'S7_Rise',          'purple', 'dash',  1.3),
                ('S1_Rise',          'S1_Rise',          'brown',  'dash',  1.2),
                ('Center_Temp_Rise', 'Center_Temp_Rise', 'cyan',   'dot',   1.2),
                ('Target_Delta_S1',  '残差标签(原始)',    'blue',   'dash',  1.0),
            ]
            for col, name, color, dash, width in raw_traces:
                if col in df_feat.columns:
                    fig.add_trace(
                        go.Scatter(
                            x=df_feat.index, y=df_feat[col],
                            name=name,
                            line=dict(color=color, dash=dash, width=width)
                        ),
                        row=2, col=1
                    )

            fig.update_layout(
                height=920,
                title_text=f"特征验证报告 (15维精简版 v0506): {os.path.basename(file_path)}"
            )
            out_html = os.path.join(
                self.output_dir, f"Viz_{os.path.basename(file_path)}.html"
            )
            fig.write_html(out_html)
            logger.info(f"可视化报告已保存: {out_html}")

        except Exception as e:
            logger.error(f"可视化失败 {file_path}: {e}")

    # ------------------------------------------------------------------
    def run(self):
        print(">>> 启动特征生成（17维全量版 v0508，恢复 S1_minus_S_Median + S_Median_Rise）")
        print(f"  |-- 输入目录 : {self.input_dir}")
        print(f"  |-- 特征数量 : {len(self.fixed_features)} 维")
        print(f"  |-- 标签     : Target_Delta_S1 = Target_Panel - S1")

        csv_files = glob.glob(os.path.join(self.input_dir, "*.csv"))
        if not csv_files:
            print(">>> 错误: 输入目录下未找到任何 CSV 文件")
            return

        all_data = []
        for i, f in enumerate(csv_files):
            if i % 10 == 0:
                print(f"  |-- 进度: {i}/{len(csv_files)}")
            df_pre = self.load_and_preprocess(f)
            if df_pre is not None:
                df_feat = self.calculate_features(df_pre)
                if df_feat is not None and not df_feat.empty:
                    all_data.append(df_feat)

        if not all_data:
            print(">>> 错误: 未能生成任何数据，请检查输入目录")
            return

        full_df  = pd.concat(all_data, ignore_index=True)
        out_path = os.path.join(self.output_dir, "lstm_training_data_residual.csv")
        full_df.to_csv(out_path, index=False, encoding='utf-8-sig')

        print("-" * 60)
        print(f">>> 成功生成训练数据 : {out_path}")
        print(f">>> 数据形状         : {full_df.shape}")
        print(f">>> 特征列表:")
        key_set = {'S_Median', 'S1_minus_Center', 'Phy_Ring_Std', 'S7_Rise',
                   'Power_RollingSum_60s', 'Power_EMA_120'}
        for i, feat in enumerate(self.fixed_features):
            mark = " ← [Top重要性]" if feat in key_set else ""
            print(f"      {i+1:02d}. {feat}{mark}")
        print("-" * 60)

        with open(
            os.path.join(self.output_dir, "fixed_features_list_residual.txt"),
            "w", encoding="utf-8"
        ) as fout:
            fout.write("\n".join(self.fixed_features))

        for f in csv_files[:3]:
            self.visualize_verification(f)


# ======================================================================
if __name__ == "__main__":
    INPUT_DIR  = r"D:\MyData\prdk\Downloads\软件验证0508-副本"
    OUTPUT_DIR = r"D:\MyData\prdk\Downloads\软件验证0508-副本\特征0503"

    generator = LSTMFeatureGenResidualV49(INPUT_DIR, OUTPUT_DIR)
    generator.run()
