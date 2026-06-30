# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import os
import glob
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import logging
import re
import matplotlib.patches as mpatches
import matplotlib.cm as cm
import matplotlib.colors as mcolors
sns.set_style("whitegrid")

# 定义一套更有质感的配色 (用于区分功率档位)
POWER_PALETTE = sns.color_palette("viridis", as_cmap=False, n_colors=10)
# 配置绘图风格
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial']
plt.rcParams['axes.unicode_minus'] = False


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)

class RigorousGlobalVisualizer:
    def __init__(self, data_folder):
        self.data_folder = data_folder
        self.stats_list = []
        
    def identify_columns(self, df):
        """
        严格分离三类数据的列名，并强制过滤非温度单位的AD值
        """
        cols = df.columns
        
        # 1. 物理真值 (Ground Truth)
        gt_col = None
        # 优先找滤波后的锅底温度
        for c in cols:
            if '锅底' in c and '滤波' in c and '温度' in c: gt_col = c; break
        if not gt_col:
            for c in cols: 
                if '锅底' in c and '温度' in c: gt_col = c; break
        if not gt_col:
            for c in cols:
                if '红外' in c and '温度' in c: gt_col = c; break
                
        # 2. AD传感器组 (Sensor Array) - ⚠️ 核心修正：只认"温度"
        # 逻辑：必须包含 'AD'，必须包含 '温度'，绝不要 '异常'
        # 这能确保我们取到的是 0-300度的温度值，而不是 0-4095 的原始ADC值
        ad_cols = [c for c in cols if 'AD' in c.upper() and '温度' in c and '异常' not in c]
        
        # 优中选优：如果有滤波后的版本，就只用滤波后的，保证曲线平滑
        filt_ad = [c for c in ad_cols if '滤波' in c]
        if filt_ad:
            ad_cols = filt_ad
            
        # 3. 电气参数 (Electrical)
        power_col = None
        for c in cols:
            if ('功率' in c or 'Power' in c) and '异常' not in c: power_col = c; break
            
        # 4. 面板温度 (Panel Temp)
        panel_col = None
        for c in cols:
            if '面板' in c and '温度' in c: panel_col = c; break
            
        return gt_col, ad_cols, power_col, panel_col

    def collect_stats(self):
        csv_files = glob.glob(os.path.join(self.data_folder, "*.csv"))
        logger.info(f"开始扫描 {len(csv_files)} 个文件...")
        
        for file_path in csv_files:
            try:
                df = pd.read_csv(file_path)
                gt_col, ad_cols, power_col, panel_col = self.identify_columns(df)
                
                # 数据完整性检查
                if not gt_col:
                    logger.warning(f"跳过 {os.path.basename(file_path)}: 缺失锅底温度(真值)")
                    continue
                
                # --- 1. 物理真值统计 ---
                gt_data = pd.to_numeric(df[gt_col], errors='coerce').dropna()
                if len(gt_data) == 0: continue
                
                # --- 2. 功率统计 ---
                avg_power = 0
                max_p_duration = 0
                if power_col:
                    p_data = pd.to_numeric(df[power_col], errors='coerce').dropna()
                    if len(p_data) > 0:
                        # 取中位数代表该样本的功率设定
                        avg_power = p_data.median()
                        # [新增] 计算最大功率持续时长 (假设 > max*0.95 视为最大功率段)
                        p_max = p_data.max()
                        if p_max > 0:
                            max_p_duration = (p_data > (p_max * 0.95)).sum()
                
                # --- 3. AD传感器统计 (确保是温度!) ---
                ad_max_val = np.nan
                ad_mean_val = np.nan
                ad_min_val = np.nan
                mae = np.nan
                
                if ad_cols:
                    # 提取所有AD温度列
                    df_ad = df[ad_cols].apply(pd.to_numeric, errors='coerce')
                    if not df_ad.empty:
                        # 全局最大值 (整个过程中所有传感器测到的最高温)
                        ad_max_val = df_ad.max().max()
                        # 全局平均值 (反映整体热容量)
                        ad_mean_val = df_ad.mean().mean()
                        # 全局最小值
                        ad_min_val = df_ad.min().min()

                        # [新增] 计算全程平均偏差 (MAE)
                        try:
                            # 假设我们要对比的是：传感器组捕捉到的最高温 vs 锅底真值
                            ad_series_max = df_ad.max(axis=1)
                            # 索引对齐
                            common_idx = gt_data.index.intersection(ad_series_max.index)
                            if len(common_idx) > 0:
                                diff_series = (gt_data.loc[common_idx] - ad_series_max.loc[common_idx]).abs()
                                mae = diff_series.mean()
                        except Exception as e_mae:
                            pass
                        
                # --- 4. 面板温度统计 ---
                panel_max_val = np.nan
                if panel_col:
                    panel_data = pd.to_numeric(df[panel_col], errors='coerce').dropna()
                    if len(panel_data) > 0:
                        panel_max_val = panel_data.max()
                
                file_name = Path(file_path).stem
                # 截取文件名，避免太长
                short_id = file_name[-15:] if len(file_name) > 15 else file_name
                
                stat_item = {
                    'filename': short_id,
                    'full_filename': file_name,
                    'gt_max': gt_data.max(),     # 锅底最高温
                    'gt_start': gt_data.iloc[0] if len(gt_data) > 0 else 0, # [新增] 起始温度
                    'gt_mean': gt_data.mean(),   # 锅底平均温
                    'gt_raw': gt_data.values[::15], # 降采样存真值数据(用于箱线图)
                    'power_gear': int(avg_power), # 功率档位
                    'max_p_duration': max_p_duration, # [新增] 最大功率持续时长
                    'ad_peak': ad_max_val,        # 传感器最高温
                    'ad_avg': ad_mean_val,        # 传感器平均温
                    'mae': mae,                   # [新增] MAE
                    'panel_max': panel_max_val,   # 面板最高温
                    'duration': len(df)           # 实验时长
                }
                self.stats_list.append(stat_item)
                
            except Exception as e:
                logger.error(f"处理 {os.path.basename(file_path)} 出错: {e}")

        return pd.DataFrame(self.stats_list)

    def plot_rigorous_overview(self):
        if not self.stats_list: 
            logger.error("没有收集到有效数据，无法绘图")
            return
        
        df = pd.DataFrame(self.stats_list)
        total_count = len(df)
        
        # === 智能筛选核心逻辑 ===
        # 如果样本数超过50，则启动"离群点捕获"模式
        target_count = 50
        if total_count > target_count:
            logger.info(f"样本数量 ({total_count}) 较多，正在计算离群度以筛选 Top {target_count} 异常样本...")
            
            # 辅助函数：计算Z-score (偏离均值多少个标准差)
            def get_zscore(series):
                if series.std() == 0: return pd.Series(0, index=series.index)
                return np.abs((series - series.mean()) / series.std()).fillna(0)

            # 1. 维度一：真值温度异常 (过热或过冷)
            z_gt = get_zscore(df['gt_max'])
            
            # 2. 维度二：传感器偏差异常 (传感器读数与真值差距过大，暗示传感器贴合不良或损坏)
            # 计算绝对误差
            diff_series = (df['ad_peak'] - df['gt_max']).abs()
            z_diff = get_zscore(diff_series)
            
            # 3. 维度三：时长异常 (数据只有几行，或者特别长)
            z_dur = get_zscore(df['duration'])
            
            # 综合评分：取各项指标中的最大异常值作为该样本的"离群分"
            # 逻辑：只要有一项特别离谱，这个样本就值得被关注
            df['outlier_score'] = pd.concat([z_gt, z_diff, z_dur], axis=1).max(axis=1)
            
            # 取 Top 50 离群者
            df_plot = df.nlargest(target_count, 'outlier_score')
            
            # 重新按文件名排序，方便在图表中查找文件
            df_plot = df_plot.sort_values(by='filename').reset_index(drop=True)
            
            logger.info(f"已筛选出 {len(df_plot)} 个最具代表性的异常样本进行展示。")
            title_prefix = f"Top {target_count} 异常样本总览 (从 {total_count} 个样本中筛选)"
            output_filename = "Global_Overview_Top50_Outliers.png"
        else:
            # 样本少于50个，全部展示
            df_plot = df.sort_values(by='filename').reset_index(drop=True)
            title_prefix = f"全量数据总览 (共 {total_count} 个样本)"
            output_filename = "Global_Overview_Full.png"

        # 准备数据
        box_data = df_plot['gt_raw'].tolist()
        
        fig = plt.figure(figsize=(20, 14))
        gs = fig.add_gridspec(2, 2, height_ratios=[1, 1])
        
        # =================================================================================
        # 图1: 真实温度分布
        # =================================================================================
        ax1 = fig.add_subplot(gs[0, 0])
        
        # 绘制箱线图
        ax1.boxplot(box_data, patch_artist=True,
                   boxprops=dict(facecolor='#5D9CEC', alpha=0.8), 
                   medianprops=dict(color='black'))
        
        # [新增] 叠加起始温度点，帮助判断是冷启动还是热锅
        ax1.plot(range(1, len(df_plot) + 1), df_plot['gt_start'], 
                 'go', markersize=6, label='起始温度 (Start Temp)', zorder=10)
            
        ax1.set_xticklabels(df_plot['filename'], rotation=45, ha='right', fontsize=8)
        ax1.set_title(f'{title_prefix} - 真实物理温度分布 (绿点代表起始温度)', fontsize=14, fontweight='bold')
        ax1.set_ylabel('温度 (°C)')
        ax1.legend(loc='upper left') # 显示图例
        ax1.grid(axis='y', alpha=0.3)
        
        # =================================================================================
        # 图2: 实验工况设定
        # =================================================================================
        ax2 = fig.add_subplot(gs[0, 1])
        ax2_right = ax2.twinx()
        
        # [新增] 1. 准备颜色映射 (MAE)
        # 处理MAE数据用于颜色映射
        mae_values = df_plot['mae'].fillna(0)
        # 归一化，让颜色分布更合理
        if mae_values.max() > mae_values.min():
            norm = mcolors.Normalize(vmin=mae_values.min(), vmax=mae_values.max())
        else:
            norm = mcolors.Normalize(vmin=0, vmax=100)
            
        cmap = cm.get_cmap('Reds') 
        # 生成颜色列表
        bar_colors = [cmap(norm(v)) if pd.notna(v) else 'gray' for v in df_plot['mae']]

        # [修改] 2. 绘制左轴内容 (时间维度)
        # 柱状图：总时长 (颜色映射MAE)
        bars = ax2.bar(range(len(df_plot)), df_plot['duration'], color=bar_colors, alpha=0.8, label='总时长 (颜色=MAE误差)')
        
        # 折线图：最大功率持续时长
        line_dur, = ax2.plot(range(len(df_plot)), df_plot['max_p_duration'], color='#2980b9', marker='x', 
                           linewidth=2, linestyle='--', label='最大功率持续时长')

        # [修改] 3. 绘制右轴内容 (功率维度)
        # 折线图：功率中位数
        line_power, = ax2_right.plot(range(len(df_plot)), df_plot['power_gear'], color='#8e44ad', marker='o', 
                      linewidth=2, label='功率中位数')
        
        # 4. 设置标签和标题
        ax2.set_ylabel('时长 / 数据点数', color='#555555', fontweight='bold')
        ax2_right.set_ylabel('功率 (W)', color='#8e44ad', fontweight='bold')
        
        ax2.set_xticks(range(len(df_plot)))
        ax2.set_xticklabels(df_plot['filename'], rotation=45, ha='right', fontsize=8)
        ax2.set_title('工况统计：柱状图颜色代表MAE误差 (越红越不准)', fontsize=14, fontweight='bold')
        
        # 5. 合并图例
        # 创建一个假的红色Patch用于图例说明MAE
        patch_mae = mpatches.Patch(color=cmap(0.7), label='柱子颜色深浅: MAE误差大小')
        
        # 收集所有句柄
        handles = [bars, patch_mae, line_dur, line_power]
        labels_list = [h.get_label() for h in handles]
        
        ax2.legend(handles, labels_list, loc='upper left', fontsize=9)
        
        # 添加 Colorbar
        sm = cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax2_right, orientation='vertical', pad=0.15)
        cbar.set_label('MAE (平均绝对误差)', fontsize=10)
        
        # =================================================================================
        # 图3: 系统热响应对比
        # =================================================================================
        ax3 = fig.add_subplot(gs[1, :]) 
        
        x = range(len(df_plot))
        
        # 1. 锅底真值 (红线)
        ax3.plot(x, df_plot['gt_max'], color='#e74c3c', linestyle='-', linewidth=2, 
                marker='o', markersize=8, label='锅底实际最高温 (真值)')
        
        # 2. AD传感器峰值 (黄虚线)
        ax3.plot(x, df_plot['ad_peak'], color='#f1c40f', linestyle='--', linewidth=2, 
                marker='s', markersize=8, label='AD传感器组峰值')
                
        # [新增] 填充差异区域：直观展示传感器偏差大小
        # 红色区域越大，说明传感器测得越不准（通常是传感器测温偏低）
        ax3.fill_between(x, df_plot['gt_max'], df_plot['ad_peak'], 
                        color='#e74c3c', alpha=0.15, label='偏差区域 (真值 - 传感器)')

        # 3. 面板温度 (如果有)
        if df_plot['panel_max'].notna().any():
            ax3.plot(x, df_plot['panel_max'], color='#9b59b6', linestyle='-.', linewidth=2, 
                    marker='^', markersize=8, label='面板温度')
        
        # 标注数值 [优化]：同时显示最高温和温差
        for i, (gt, ad) in enumerate(zip(df_plot['gt_max'], df_plot['ad_peak'])):
            if pd.notna(gt):
                diff = gt - ad if pd.notna(ad) else 0
                # 如果温差超过20度，用红色加粗显示，否则用灰色
                color = '#c0392b' if abs(diff) > 20 else 'gray'
                weight = 'bold' if abs(diff) > 20 else 'normal'
                
                # 标注格式： "真值 \n (Δ温差)"
                label_text = f'{int(gt)}\n(Δ{int(diff)})'
                ax3.text(i, gt + 15, label_text, ha='center', va='bottom', 
                        color=color, fontsize=9, fontweight=weight)

        ax3.set_xticks(x)
        ax3.set_xticklabels(df_plot['filename'], rotation=45, ha='right', fontsize=9)
        ax3.set_title('系统热响应对比 (重点观察红线与黄线的偏差)', fontsize=15, fontweight='bold')
        ax3.set_ylabel('温度 (°C)', fontsize=12)
        ax3.legend(loc='upper right', fontsize=10)
        ax3.grid(True, alpha=0.5)

        plt.tight_layout()
        output_file = os.path.join(self.data_folder, output_filename)
        plt.savefig(output_file, dpi=200, bbox_inches='tight')
        logger.info(f"✓ 图表已保存至: {output_file}")

if __name__ == "__main__":
    PROCESSED_DATA_FOLDER = r"F:\温度模型\1.9huibao数据-副本" # 请修改为您的实际路径
    viz = RigorousGlobalVisualizer(PROCESSED_DATA_FOLDER)
    viz.collect_stats()
    viz.plot_rigorous_overview()
