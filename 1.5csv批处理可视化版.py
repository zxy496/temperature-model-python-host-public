# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import os
import glob
import re  # 【新增】引入正则模块
from pathlib import Path
import chardet
import logging
from scipy.signal import medfilt
from typing import Optional, List, Tuple, Dict, Any
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# 新增可视化库
import matplotlib
matplotlib.use('Agg')  # 非交互式后端，适合批量生成图片
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle

# 设置中文字体和样式
# 1. 优先设置 Seaborn 样式（⚠️必须在设置字体前调用，否则会覆盖字体设置）
sns.set_style("whitegrid")
sns.set_palette("husl")

# 2. 再强制设置 matplotlib 的字体
# Windows 推荐顺序：微软雅黑 -> 黑体 -> 宋体 -> 默认无衬线
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'SimSun', 'Segoe UI', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False # 解决负号显示为方块的问题

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("enhanced_csv_cleaner.log", encoding='utf-8', mode='w'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class EnhancedStoveDataCleanerWithViz:
    """增强版电磁炉数据清理器（含可视化模块）"""
    
    def __init__(self, enable_visualization: bool = True):
        # AD值转温度参数
        self.r0_regular = 3.3
        self.r0_main = 5.1
        self.r_ref = 6.282
        self.t0 = 100
        self.B_value = 4300
        self.adc_max = 4095
        
        # 异常检测参数
        self.sigma_threshold = 2.5
        self.temp_min = 0
        self.temp_max = 300
        self.rate_max = 15
        
        # 滤波参数
        self.filter_window = 5
        
        # 数据质量报告
        self.quality_report = {}
        self.current_file_name = ""
        
        # 【新增】可视化配置
        self.enable_visualization = enable_visualization
        self.visualization_data = {}  # 存储用于可视化的中间数据
        self.batch_stats = []  # 批量处理统计信息
        
        # 【新增】定义不同数据源的列名
        self.infrared_columns = ['锅底最高温度', '面板温度']  # 红外测温仪列
        
        # [新增] 存储面板温度检查失败的文件
        self.failed_panel_checks = []
        
        # 说明文档
        logger.info("=" * 60)
        logger.info("数据处理配置：")
        logger.info(f"  - 红外测温列: {self.infrared_columns}")
        logger.info(f"    处理策略: 跳过异常检测，但进行中值滤波(去尖峰)")
        logger.info(f"  - AD传感器列: 包含'AD'且有数字的温度列")
        logger.info(f"    处理策略: 异常检测 → 插值处理 → 滤波")
        logger.info("=" * 60)

    def _check_nan_status(self, df: pd.DataFrame, stage: str) -> None:
        """【新增】全功能NaN/Inf诊断函数"""
        logger.info(f"--- [数据诊断] 阶段: {stage} ---")
        if df is None:
            logger.error("  ❌ DataFrame 为空 (None)")
            return
            
        # 1. 检查NaN
        nan_cols = df.columns[df.isna().any()].tolist()
        if not nan_cols:
            logger.info("  ✓ 无 NaN 值")
        else:
            for col in nan_cols:
                nan_count = df[col].isna().sum()
                nan_ratio = nan_count / len(df) * 100
                # 获取前3个NaN的行索引
                nan_indices = df[df[col].isna()].index[:3].tolist()
                indices_str = ', '.join(map(str, nan_indices))
                if nan_count > 3: indices_str += "..."
                
                logger.warning(f"  ⚠️ {col}: {nan_count}个NaN ({nan_ratio:.2f}%) | 首先行: [{indices_str}]")

        # 2. 检查Inf (无穷大)
        try:
            numeric_df = df.select_dtypes(include=[np.number])
            inf_cols = []
            for col in numeric_df.columns:
                if np.isinf(numeric_df[col]).any():
                    inf_cols.append(col)
            
            if inf_cols:
                for col in inf_cols:
                    inf_count = np.isinf(df[col]).sum()
                    logger.warning(f"  ☠️ {col}: {inf_count}个 Inf (无穷大) 值")
        except Exception:
            pass # 忽略非数值列的检查错误
            
        logger.info("-" * 40)

    def detect_file_encoding(self, file_path: str, sample_size: int = 20000) -> Tuple[str, float]:
        """检测文件编码"""
        try:
            with open(file_path, 'rb') as f:
                raw_data = f.read(sample_size)
                result = chardet.detect(raw_data)
                return result['encoding'], result['confidence']
        except Exception as e:
            logger.warning(f"编码检测失败: {e}")
            return None, 0.0

    def read_csv_with_encoding(self, file_path: str) -> Optional[pd.DataFrame]:
        """使用多种编码尝试读取CSV文件"""
        detected_encoding, confidence = self.detect_file_encoding(file_path)
        logger.info(f"编码检测结果: {detected_encoding} (置信度: {confidence:.2f})")
        
        encodings_to_try = ['utf-8', 'utf-8-sig', 'gbk', 'gb18030', 'gb2312', 'latin1']
        
        if detected_encoding and confidence > 0.7:
            detected_lower = detected_encoding.lower()
            if detected_lower in encodings_to_try:
                encodings_to_try.remove(detected_lower)
            encodings_to_try.insert(0, detected_lower)
        
        for encoding in encodings_to_try:
            try:
                df = pd.read_csv(file_path, encoding=encoding, sep=None, engine='python')
                logger.info(f"成功使用编码 '{encoding}' 读取文件")
                return df
            except (UnicodeDecodeError, UnicodeError):
                continue
            except Exception as e:
                logger.warning(f"使用编码 '{encoding}' 读取时出错: {e}")
                continue
        
        logger.error(f"尝试所有编码后仍无法读取文件: {file_path}")
        return None

    def convert_ad_to_temperature(self, df: pd.DataFrame) -> pd.DataFrame:
        """将AD值转换为温度"""
        logger.info("开始AD值转温度转换")
        df_result = df.copy()
        
        ad_columns = []
        for col in df.columns:
            col_str = str(col).upper()
            if 'AD' in col_str and any(char.isdigit() for char in col_str):
                ad_columns.append(col)
        
        logger.info(f"发现AD列: {ad_columns}")
        
        for col in ad_columns:
            try:
                ad_values = pd.to_numeric(df[col], errors='coerce')
                is_main_sensor = ('主' in str(col) or '7' in str(col))
                r0 = self.r0_main if is_main_sensor else self.r0_regular
                
                ad_values = ad_values.replace(0, 0.1)
                r1_values = r0 * (self.adc_max - ad_values) / ad_values
                r1_values = r1_values.replace(0, 0.001)
                
                temp_col_name = f"{col}_温度"
                
                # 分步计算以定位NaN源头
                log_input = r1_values / self.r_ref
                if (log_input <= 0).any():
                    invalid_indices = log_input[log_input <= 0].index.tolist()[:3]
                    logger.warning(f"  ⚠️ {col}计算警告: 存在 log(x) x<=0 的情况，索引: {invalid_indices}")
                
                # 计算温度
                temp_vals = 1 / (np.log(log_input) / self.B_value + 1 / (self.t0 + 273.15)) - 273.15
                df_result[temp_col_name] = temp_vals
                
                # 立即检查计算结果
                if df_result[temp_col_name].isna().any():
                    logger.warning(f"  ⚠️ {col} -> {temp_col_name} 转换后产生NaN值")
                
                temp_stats = df_result[temp_col_name].describe()
                logger.info(f"{temp_col_name} - 平均: {temp_stats['mean']:.2f}°C, "
                          f"范围: {temp_stats['min']:.2f}°C 到 {temp_stats['max']:.2f}°C")
                
            except Exception as e:
                logger.error(f"转换{col}为温度时出错: {e}")
                continue
        
        return df_result

    def detect_temperature_anomalies(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        检测温度异常值
        跳过"锅底最高温度"和"面板温度"，这两列来自红外测温仪
        """
        logger.info("开始温度异常检测（仅针对AD传感器列）")
        df_result = df.copy()
        
        # 排除红外测温列
        temp_columns = [
            col for col in df.columns 
            if '温度' in str(col)
            and col not in self.infrared_columns
        ]
        
        if not temp_columns:
            logger.info("未发现需要异常检测的温度列（已排除红外测温列）")
            return df_result
        
        infrared_cols_found = [col for col in df.columns if col in self.infrared_columns]
        for col in infrared_cols_found:
            logger.info(f"{col}: 来自红外测温仪，跳过异常检测")
        
        for temp_col in temp_columns:
            try:
                temp_data = pd.to_numeric(df[temp_col], errors='coerce')
                anomaly_col = f"异常_{temp_col}"
                df_result[anomaly_col] = False
                
                # 1. 物理限制异常
                physical_anomalies = (
                    (temp_data < self.temp_min) |
                    (temp_data > self.temp_max) |
                    (temp_data.isna())
                )
                
                # 2. 统计异常
                mean_temp = temp_data.mean()
                std_temp = temp_data.std()
                if std_temp > 0:
                    statistical_anomalies = abs(temp_data - mean_temp) > self.sigma_threshold * std_temp
                else:
                    statistical_anomalies = pd.Series([False] * len(temp_data), index=temp_data.index)
                
                # 3. 变化率异常
                temp_diff = temp_data.diff().abs()
                rate_anomalies = temp_diff > self.rate_max
                
                df_result[anomaly_col] = physical_anomalies | statistical_anomalies | rate_anomalies
                
                anomaly_count = df_result[anomaly_col].sum()
                anomaly_percentage = anomaly_count / len(df_result) * 100
                
                logger.info(f"{temp_col}: 检测到{anomaly_count}个异常值 ({anomaly_percentage:.2f}%)")
                
                if self.enable_visualization:
                    self.visualization_data[f'{temp_col}_anomalies'] = {
                        'data': temp_data,
                        'mask': df_result[anomaly_col],
                        'physical': physical_anomalies,
                        'statistical': statistical_anomalies,
                        'rate': rate_anomalies
                    }
                
                self.quality_report[f'{temp_col}_anomalies'] = {
                    'count': int(anomaly_count),
                    'percentage': float(anomaly_percentage),
                    'physical_anomalies': int(physical_anomalies.sum()),
                    'statistical_anomalies': int(statistical_anomalies.sum()),
                    'rate_anomalies': int(rate_anomalies.sum())
                }
                
            except Exception as e:
                logger.error(f"检测{temp_col}异常时出错: {e}")
                continue
        
        return df_result

    def handle_temperature_anomalies(self, df: pd.DataFrame) -> pd.DataFrame:
        """处理温度异常值"""
        logger.info("开始处理温度异常值")
        df_result = df.copy()
        
        temp_columns = [col for col in df.columns if '温度' in str(col) and '异常' not in str(col)]
        
        for temp_col in temp_columns:
            anomaly_col = f"异常_{temp_col}"
            
            if anomaly_col not in df.columns:
                logger.info(f"{temp_col}: 无异常标记列，保持原始数据")
                continue
                
            try:
                anomaly_mask = df[anomaly_col]
                anomaly_count = anomaly_mask.sum()
                
                if anomaly_count > 0:
                    df_result.loc[anomaly_mask, temp_col] = np.nan
                    df_result[temp_col] = df_result[temp_col].ffill().bfill()
                    
                    logger.info(f"{temp_col}: 处理了{anomaly_count}个异常值")
                    
            except Exception as e:
                logger.error(f"处理{temp_col}异常值时出错: {e}")
                continue
        
        return df_result

    def apply_temperature_filtering(self, df: pd.DataFrame) -> pd.DataFrame:
        """对温度数据应用中值滤波"""
        logger.info("开始温度数据滤波")
        df_result = df.copy()
        
        # 修改：不再排除红外测温列，允许对其进行平滑处理
        temp_columns = [
            col for col in df.columns 
            if '温度' in str(col) 
            and '异常' not in str(col)
            # and col not in self.infrared_columns  <-- 删除此行，允许红外列通过
        ]
        
        if not temp_columns:
            logger.info("未发现需要滤波的温度列")
            return df_result
        
        # 删除原有的跳过逻辑
        
        for temp_col in temp_columns:
            try:
                temp_data = pd.to_numeric(df[temp_col], errors='coerce')
                original_data = temp_data.copy()
                
                filtered_col_name = f"滤波_{temp_col}"
                
                # 判断传感器类型
                is_infrared = temp_col in self.infrared_columns
                is_low_precision = 'AD7' in str(temp_col).upper() or '主' in str(temp_col)
                
                # 统一填充处理
                temp_data_filled = temp_data.ffill().fillna(0)
                
                if is_infrared:
                    # 【新增】红外列处理：使用中值滤波去除物理尖峰
                    # 锅具移动造成的尖峰通常比较陡峭，中值滤波是最佳选择
                    logger.info(f"  识别到红外测温列 {temp_col}，应用中值滤波以去除物理尖峰...")
                    df_result[filtered_col_name] = medfilt(
                        temp_data_filled.values,
                        kernel_size=5  # 使用标准窗口，足以去除孤立尖峰
                    )
                elif is_low_precision:
                    smooth_window = 12  # 较大窗口以消除量化台阶
                    logger.info(f"  识别到低精度传感器 {temp_col}，启用滑动平均模式 (窗口={smooth_window})...")
                    # [修改] 禁用居中滤波，改为因果滤波，避免数据泄漏
                    df_result[filtered_col_name] = temp_data_filled.rolling(
                        window=smooth_window, center=False, min_periods=1
                    ).mean().values
                else:
                    # 其他12位高精度传感器，继续使用中值滤波保留细节
                    # [修改] 禁用 scipy.signal.medfilt (默认居中)，改为 pandas 的因果中值滤波
                    df_result[filtered_col_name] = temp_data_filled.rolling(
                        window=self.filter_window, center=False, min_periods=1
                    ).median().values
                
                if self.enable_visualization:
                    self.visualization_data[f'{temp_col}_filtering'] = {
                        'original': original_data,
                        'filtered': df_result[filtered_col_name]
                    }
                
                # [修改] 使用一阶差分标准差来评估噪声（剥离趋势影响）
                # 原始逻辑：计算全局std，受升温趋势主导，无法反映去噪效果
                # 新逻辑：计算 diff().std()，反映相邻点的抖动程度
                before_roughness = temp_data.diff().std()
                after_roughness = df_result[filtered_col_name].diff().std()
                
                # 兼容处理：如果数据完全平直，diff std可能为0
                if pd.isna(before_roughness): before_roughness = 0
                if pd.isna(after_roughness): after_roughness = 0
                
                if before_roughness > 0:
                    noise_reduction = (1 - after_roughness / before_roughness) * 100
                    # 限制范围，避免负数（极少数情况滤波后反而波动变大）
                    noise_reduction = max(noise_reduction, 0)
                    
                    logger.info(f"{temp_col}滤波: 平滑度提升 {noise_reduction:.2f}% (差分Std: {before_roughness:.4f}->{after_roughness:.4f})")
                    
                    self.quality_report[f'{temp_col}_filtering'] = {
                        'before_std': float(before_roughness), # 存入变量名保持不变，但数值含义变为 roughness
                        'after_std': float(after_roughness),
                        'noise_reduction': float(noise_reduction)
                    }
                else:
                    self.quality_report[f'{temp_col}_filtering'] = {
                        'before_std': 0.0,
                        'after_std': 0.0,
                        'noise_reduction': 0.0
                    }
                
            except Exception as e:
                logger.error(f"滤波{temp_col}时出错: {e}")
                continue
        
        return df_result

    def apply_power_filtering(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        处理功率相关数据：
        1. 加热功率、电流：保留原始数据（不滤波）
        2. 电压、工作频率：直接删除（数据质量较差，不适合建模）
        """
        logger.info("开始处理功率相关列")
        df_result = df.copy()
        
        # 定义关键字
        keep_keywords = ['功率', '电流', 'POWER', 'CURRENT']
        drop_keywords = ['电压', '频率', 'VOLTAGE', 'FREQ', 'VOLT']
        
        cols_to_drop = []
        
        for col in df.columns:
            col_str = str(col).upper()
            
            # 策略1：识别并删除电压/频率列
            if any(k in col_str for k in drop_keywords):
                cols_to_drop.append(col)
                self.quality_report[f'{col}_processing'] = {
                    'action': 'dropped',
                    'reason': '数据质量较差且不适合建模'
                }
                continue
                
            # 策略2：识别并保留功率/电流列
            if any(k in col_str for k in keep_keywords):
                logger.info(f"{col}: 保留原始数据 (不进行滤波)")
                
                # 【新增】存入可视化数据
                if self.enable_visualization:
                     self.visualization_data[f'{col}_power_data'] = df[col]

                # 仅记录，不做处理
                self.quality_report[f'{col}_processing'] = {
                    'action': 'kept_original',
                    'reason': '保留原始特征'
                }

        # 执行删除
        if cols_to_drop:
            df_result = df_result.drop(columns=cols_to_drop)
            logger.warning(f"已删除 {len(cols_to_drop)} 个电压/频率列: {cols_to_drop}")
            
        return df_result

    def find_temperature_columns(self, df: pd.DataFrame) -> List[str]:
        """
        查找锅底温度列 (智能匹配版)
        逻辑修改：严格筛选三位数字命名的列，强力排除通道/预留等干扰项
        """
        temperature_cols = []
        
        # [修改] 根据用户反馈，必须排除"预留通道"、"通道x未配置"等干扰项
        # 且明确只提取包含三位数字(如118, 120)的列
        exclude_keywords = ['time', 'date', '时间', '日期', '通道', '预留', '配置', 'ad', 'status', '状态']
        
        for col in df.columns:
            col_str = str(col).strip()
            
            # 1. 正则匹配：必须包含至少3位连续数字 (匹配 118, 120; 排除 11, 10 等两位数干扰)
            has_3_digits = re.search(r'\d{3,}', col_str)
            
            # 2. 强力排除干扰词
            is_excluded = any(keyword in col_str.lower() for keyword in exclude_keywords)
            
            if has_3_digits and not is_excluded:
                temperature_cols.append(col)
                
        return temperature_cols

    def get_top_temperature_columns(self, df: pd.DataFrame, temperature_cols: List[str]) -> Tuple[Optional[str], Optional[str]]:
        """从温度列中找出温度峰值最高和第二高的列"""
        if not temperature_cols:
            return None, None
        
        max_values = {}
        for col in temperature_cols:
            try:
                numeric_values = pd.to_numeric(df[col], errors='coerce')
                max_val = numeric_values.max()
                
                if not pd.isna(max_val):
                    max_values[col] = max_val
            except Exception as e:
                logger.warning(f"处理温度列 {col} 时出错: {e}")
                continue
        
        if not max_values:
            return None, None
        
        sorted_cols = sorted(max_values.items(), key=lambda x: x[1], reverse=True)
        
        if len(sorted_cols) == 1:
            best_col = sorted_cols[0][0]
            logger.info(f"仅发现1列温度数据: {best_col} (峰值: {sorted_cols[0][1]:.2f}°C)")
            return best_col, None
        
        best_col = sorted_cols[0][0]
        second_col = sorted_cols[1][0]
        logger.info(f"温度峰值最高列: {best_col} (峰值: {sorted_cols[0][1]:.2f}°C)")
        logger.info(f"温度峰值第二列: {second_col} (峰值: {sorted_cols[1][1]:.2f}°C)")
        
        return best_col, second_col

    def clean_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """清理数据框"""
        patterns_to_remove = ['锅具.*类型', '锅具.*干烧', '局部.*干烧']
        
        for pattern in patterns_to_remove:
            mask = df.astype(str).apply(
                lambda x: x.str.contains(pattern, na=False, regex=True)
            ).any(axis=1)
            df = df[~mask]
        
        df = df.dropna(how='all')
        df = df.reset_index(drop=True)
        
        return df

    def check_panel_temp_physics(self, df: pd.DataFrame) -> None:
        """
        【新增】面板温度物理合理性检测
        检测规则：
        1. 不能出现负数
        2. 相邻点跳变不能超过100度
        """
        # 寻找面板温度列 (可能是 '面板温度' 或 'Target_Panel' 或包含 '面板' 的列)
        panel_col = None
        for col in df.columns:
            if '面板' in str(col) and '温度' in str(col):
                panel_col = col
                break
        
        if panel_col is None:
            return

        try:
            # 保持原始索引以获取准确行号
            series = pd.to_numeric(df[panel_col], errors='coerce')
            # 仅处理非NaN值，但保留原始索引
            valid_series = series.dropna()
            
            issues = []
            
            # 1. 负数检测
            negative_mask = valid_series < 0
            if negative_mask.any():
                # 获取行号（索引）
                neg_indices = valid_series[negative_mask].index.tolist()
                # 限制显示数量，防止过多
                neg_indices_str = ', '.join(map(str, neg_indices[:5]))
                if len(neg_indices) > 5:
                    neg_indices_str += "..."
                
                min_val = valid_series.min()
                issues.append(f"存在负数(最低{min_val:.1f}℃, 行号:[{neg_indices_str}])")
            
            # 2. 剧烈跳变检测 (差分绝对值 > 100)
            # 假设采样频率较高，1秒内温升100度物理上不可能
            jumps = valid_series.diff().abs()
            jump_mask = jumps > 100
            
            if jump_mask.any():
                # 获取跳变发生的行号
                jump_indices = jumps[jump_mask].index.tolist()
                jump_indices_str = ', '.join(map(str, jump_indices[:5]))
                if len(jump_indices) > 5:
                    jump_indices_str += "..."
                    
                max_jump = jumps.max()
                issues.append(f"存在剧烈跳变(最大单步{max_jump:.1f}℃, 行号:[{jump_indices_str}])")
            
            # 3. 常值检测 (全为常数)
            if valid_series.nunique() <= 1 or valid_series.std() == 0:
                 issues.append(f"数据为常值(始终为{valid_series.iloc[0]:.1f}℃)")
                
            if issues:
                error_msg = f"  ⚠️ [严重警告] 面板温度物理异常: {self.current_file_name} -> {', '.join(issues)}"
                logger.warning(error_msg)
                
                # [新增] 记录到全局列表以便最后汇总
                self.failed_panel_checks.append({
                    'file': self.current_file_name,
                    'column': panel_col,
                    'issues': issues
                })
                
                # 记录到质量报告中
                self.quality_report['panel_temp_physics_check'] = {
                    'status': 'FAILED',
                    'details': issues
                }
                
                # 如果是严重错误，也可以选择在这里直接标记文件处理失败，或者仅报警
                # 目前策略：报警并在控制台高亮输出
                print(f"\033[91m{error_msg}\033[0m") # 红色高亮打印
        except Exception as e:
            logger.error(f"面板温度物理检测出错: {e}")

    # ==================== 【新增】可视化模块 ====================
    
    def _create_subplot_with_stats(self, ax, title, xlabel=None, ylabel=None, stats_text=None):
        """通用绘图辅助函数：统一设置图表样式和统计信息"""
        ax.set_title(title, fontsize=12, fontweight='bold')
        if xlabel: ax.set_xlabel(xlabel)
        if ylabel: ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        
        # 仅当有图例句柄时才显示
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc='best', fontsize=9)
            
        if stats_text:
            ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
                   verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
                   fontsize=9)

    def _save_plot(self, output_dir: Path, filename: str, log_msg: str = "图表"):
        """通用图片保存函数"""
        output_file = output_dir / filename
        plt.tight_layout()
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        plt.close()
        logger.info(f"✓ {log_msg}已保存: {output_file}")

    def plot_temperature_curves(self, output_dir: Path) -> None:
        """
        绘制综合曲线图（优化版）
        内容：
        1. 上图：所有温度曲线叠加（全部使用滤波后数据）
        2. 下图：功率和电流曲线
        """
        if not self.enable_visualization or not self.visualization_data: return
        
        logger.info("生成综合曲线图...")
        
        # 创建 2行1列 的布局，上图较高
        fig, axes = plt.subplots(2, 1, figsize=(16, 12), gridspec_kw={'height_ratios': [2, 1]})
        plt.subplots_adjust(hspace=0.3)
        
        # --- 子图1: 所有温度曲线叠加 ---
        ax1 = axes[0]
        has_temp_data = False
        
        # 获取所有滤波数据 (AD列 + 红外列 均包含在内，只要它们经过了apply_temperature_filtering)
        filtering_keys = sorted([k for k in self.visualization_data.keys() if '_filtering' in k])
        
        for key in filtering_keys:
            col_name = key.replace('_filtering', '')
            data = self.visualization_data[key].get('filtered')
            
            if data is None: continue
            
            # 根据列名决定样式
            if '锅底' in col_name:
                color = 'black'
                width = 2.5
                style = '-'
                zorder = 10 # 放在最上层
                label = col_name
            elif '面板' in col_name:
                color = 'gray'
                width = 2.0
                style = '--'
                zorder = 9
                label = col_name
            else:
                # AD 传感器自动分配颜色
                color = None # 默认自动
                width = 1.5
                style = '-'
                zorder = 5
                label = col_name
            
            ax1.plot(data, label=label, linewidth=width, linestyle=style, color=color, zorder=zorder)
            has_temp_data = True
            
        if has_temp_data:
            ax1.set_title("温度曲线汇总 (全部显示滤波后数据)", fontsize=12, fontweight='bold')
            ax1.set_ylabel("温度 (°C)")
            ax1.set_xlabel("采样点")
            ax1.grid(True, alpha=0.3)
            # 图例放在图外，防止遮挡
            ax1.legend(loc='upper left', bbox_to_anchor=(1, 1), borderaxespad=0.)
        else:
            ax1.text(0.5, 0.5, "无温度数据", ha='center', va='center')

        # --- 子图2: 功率和电流 ---
        ax2 = axes[1]
        
        # 获取各类数据
        power_keys = [k for k in self.visualization_data.keys() if '_power_data' in k]
        
        has_power_data = False
        lines = []
        labels = []
        
        if power_keys:
            # 分离功率和电流列 (原始)
            raw_power_col = next((k for k in power_keys if '功率' in k or 'POWER' in k), None)
            current_col = next((k for k in power_keys if '电流' in k or 'CURRENT' in k), None)
            
            # 双Y轴
            ax2_right = ax2.twinx()
            
            # 1. 绘制原始功率 (红色实线)
            if raw_power_col:
                p_data = self.visualization_data[raw_power_col]
                p_name = raw_power_col.replace('_power_data', '')
                
                l1, = ax2.plot(p_data, color='red', alpha=0.7, linewidth=1.5, label=p_name)
                
                ax2.set_ylabel(f"{p_name} (W)", color='red')
                ax2.tick_params(axis='y', labelcolor='red')
                    
                lines.append(l1)
                labels.append(p_name)
                has_power_data = True
            
            # 2. 绘制电流 (蓝色虚线)
            if current_col:
                c_data = self.visualization_data[current_col]
                c_name = current_col.replace('_power_data', '')
                l2, = ax2_right.plot(c_data, color='blue', alpha=0.6, linewidth=1.0, linestyle='--', label=c_name)
                ax2_right.set_ylabel(f"{c_name} (A)", color='blue')
                ax2_right.tick_params(axis='y', labelcolor='blue')
                lines.append(l2)
                labels.append(c_name)
                has_power_data = True
                
            ax2.set_title("电气参数 (功率/电流)", fontsize=12, fontweight='bold')
            ax2.set_xlabel("采样点")
            ax2.grid(True, alpha=0.3)
            
            if lines:
                ax2.legend(lines, labels, loc='upper right')

        if not has_power_data:
            ax2.text(0.5, 0.5, "无功率/电流数据", ha='center', va='center')
            
        plt.tight_layout()
        output_file = output_dir / f'{self.current_file_name}_temperature_curves.png'
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        plt.close()
        logger.info(f"✓ 综合曲线图已保存: {output_file}")

    def plot_anomaly_distribution(self, output_dir: Path) -> None:
        """
        绘制详细数据分析图（原始vs滤波 + 分布直方图）
        修改说明：
        1. 纳入所有进行过滤波的列（包括锅底和面板温度）。
        2. 每个子图都显示原始vs滤波对比。
        """
        if not self.enable_visualization or not self.visualization_data: return
        
        # 筛选滤波数据 (包含 original 和 filtered)
        # 这样可以涵盖 AD 列和 红外列，只要它们被 apply_temperature_filtering 处理过
        plot_data = {k: v for k, v in self.visualization_data.items() if '_filtering' in k}
        
        if not plot_data: return
        
        logger.info("生成详细数据分析图（原始vs滤波）...")
        
        # 按名称排序
        sorted_keys = sorted(plot_data.keys())
        num_plots = len(sorted_keys)
        
        fig = plt.figure(figsize=(14, 5*num_plots))
        gs = GridSpec(num_plots, 2, figure=fig, hspace=0.3, wspace=0.3)
        
        for idx, key in enumerate(sorted_keys):
            data = plot_data[key]
            name = key.replace('_filtering', '')
            
            # 获取数据
            original = data.get('original')
            filtered = data.get('filtered')
            
            if original is None: continue

            # 子图1: 原始vs滤波对比
            ax1 = fig.add_subplot(gs[idx, 0])
            
            # 1. 绘制原始数据 (红色，加粗变宽作为背景带，半透明)
            ax1.plot(original, color='red', alpha=0.5, linewidth=3.5, label='原始数据')
            
            # 2. 绘制滤波后数据 (亮绿色，变细作为中心趋势线)
            if filtered is not None:
                 ax1.plot(filtered, color='lime', linewidth=1.5, label='滤波后')
            
            self._create_subplot_with_stats(ax1, f'{name} - 原始vs滤波对比', '采样点', '温度 (°C)')
            
            # 子图2: 温度分布 (使用滤波后数据)
            ax2 = fig.add_subplot(gs[idx, 1])
            
            # 优先显示滤波后的分布，如果不行则显示原始
            dist_data = filtered if filtered is not None else original
            # 过滤NaN
            valid_data = dist_data[~np.isnan(dist_data)]
            
            if len(valid_data) > 0:
                ax2.hist(valid_data, bins=30, alpha=0.6, color='#1f77b4', label='数据分布')
                
            self._create_subplot_with_stats(ax2, f'{name} - 温度分布', '温度 (°C)', '频数')
            
        self._save_plot(output_dir, f'{self.current_file_name}_anomaly_distribution.png', "详细分析图")

    def plot_comprehensive_quality_report(self, output_dir: Path) -> None:
        """
        绘制综合质量报告（精简版）
        修改说明：
        1. 仅保留'滤波前后标准差对比'和'温度分布箱线图'。
        2. 删除其他所有子图（异常率、雷达图、流程图等）。
        """
        if not self.enable_visualization or not self.quality_report: return
        
        logger.info("生成综合质量报告（精简版）...")
        # 布局: 2行1列
        fig = plt.figure(figsize=(12, 12)) # 增加高度以容纳两个较大的图表
        gs = GridSpec(2, 1, figure=fig, hspace=0.3)
        
        # 筛选有滤波数据的列
        filt_keys = [k for k in self.visualization_data.keys() if '_filtering' in k]
        
        # --- 子图1: 滤波前后标准差对比 (Top) ---
        ax1 = fig.add_subplot(gs[0, 0])
        
        if filt_keys:
            names = [k.replace('_filtering', '') for k in filt_keys]
            # 从 quality_report 中获取统计数据
            b_std = []
            a_std = []
            valid_names = []
            
            for k, name in zip(filt_keys, names):
                if k in self.quality_report:
                    b_std.append(self.quality_report[k]['before_std'])
                    a_std.append(self.quality_report[k]['after_std'])
                    valid_names.append(name)
            
            if valid_names:
                x = np.arange(len(valid_names))
                width = 0.35
                
                rects1 = ax1.bar(x - width/2, b_std, width, label='原始毛刺', color='#ff9999', alpha=0.9)
                rects2 = ax1.bar(x + width/2, a_std, width, label='滤波后', color='#66b3ff', alpha=0.9)
                
                ax1.set_xticks(x)
                ax1.set_xticklabels(valid_names, rotation=0, fontsize=10)
                ax1.legend()
                ax1.grid(axis='y', alpha=0.3)
                ax1.set_ylabel('差分标准差 (Diff Std)')
                ax1.set_title('滤波去噪效果评估 (数值越小线条越平滑)', fontsize=12, fontweight='bold')
                
                # 自动标注数值 (保留3位小数，因为差分数值通常很小)
                ax1.bar_label(rects1, padding=3, fmt='%.3f')
                ax1.bar_label(rects2, padding=3, fmt='%.3f')
            else:
                 ax1.text(0.5, 0.5, "无有效统计数据", ha='center', va='center')
        else:
            ax1.text(0.5, 0.5, "无滤波数据", ha='center', va='center')

        # --- 子图2: 温度分布箱线图 (Bottom) ---
        ax2 = fig.add_subplot(gs[1, 0])
        
        box_data = []
        box_labels = []
        
        for k in filt_keys:
            col_name = k.replace('_filtering', '')
            data = self.visualization_data[k]['filtered']
            # 过滤NaN
            valid_data = data[~np.isnan(data)]
            if len(valid_data) > 0:
                box_data.append(valid_data)
                box_labels.append(col_name)
        
        if box_data:
            # 绘制箱线图
            bplot = ax2.boxplot(box_data,
                               labels=box_labels,
                               patch_artist=True,
                               medianprops=dict(color="black", linewidth=1.5),
                               flierprops=dict(marker='o', markerfacecolor='red', markersize=4, linestyle='none'))
            
            # 设置颜色
            colors = ['lightblue'] * len(box_data)
            for patch, color in zip(bplot['boxes'], colors):
                patch.set_facecolor(color)
                
            ax2.grid(True, alpha=0.3, axis='y')
            ax2.set_ylabel('温度 (°C)')
            ax2.set_title('各通道温度分布 (滤波后)', fontsize=12, fontweight='bold')
        else:
            ax2.text(0.5, 0.5, "无有效数据", ha='center', va='center')
            
        fig.suptitle(f'综合质量报告 - {self.current_file_name}', fontsize=16, fontweight='bold')
        self._save_plot(output_dir, f'{self.current_file_name}_comprehensive_quality_report.png', "综合报告")

    def plot_batch_summary_charts(self, output_folder: Path) -> None:
        """绘制批量处理汇总图表 - 精简版"""
        if not self.batch_stats:
            return
        
        logger.info("生成批量处理汇总图表...")
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # 提取统计数据
        file_names = [stat['file_name'] for stat in self.batch_stats]
        success_flags = [stat['success'] for stat in self.batch_stats]
        anomaly_rates = [stat['anomaly_rate'] for stat in self.batch_stats if stat['success']]
        noise_reductions = [stat['avg_noise_reduction'] for stat in self.batch_stats if stat['success']]
        
        # 1. 处理成功率饼图
        ax1 = axes[0, 0]
        success_count = sum(success_flags)
        fail_count = len(success_flags) - success_count
        if success_count + fail_count > 0:
            ax1.pie([success_count, fail_count], labels=['成功', '失败'],
                   autopct='%1.1f%%', colors=['lightgreen', 'lightcoral'],
                   startangle=90, explode=(0.05, 0.05))
            ax1.set_title(f'批量处理成功率\n(总计: {len(success_flags)} 个文件)', 
                         fontsize=12, fontweight='bold')
        
        # 2. 各文件异常率柱状图
        ax2 = axes[0, 1]
        if anomaly_rates:
            successful_files = [name for name, success in zip(file_names, success_flags) if success]
            ax2.bar(range(len(anomaly_rates)), anomaly_rates, color='salmon', alpha=0.7)
            ax2.set_xticks(range(len(anomaly_rates)))
            ax2.set_xticklabels([f"F{i+1}" for i in range(len(anomaly_rates))], rotation=0)
            ax2.set_ylabel('异常率 (%)')
            ax2.set_title('各文件平均异常率', fontsize=12, fontweight='bold')
            ax2.grid(axis='y', alpha=0.3)
            ax2.axhline(y=np.mean(anomaly_rates), color='r', linestyle='--', 
                       label=f'平均值: {np.mean(anomaly_rates):.2f}%')
            ax2.legend()
        
        # 3. 滤波效果分布箱线图
        ax3 = axes[1, 0]
        # 提取核心数据
        core_noise_reductions = [stat.get('core_noise_reduction', 0) for stat in self.batch_stats if stat['success']]
        
        if core_noise_reductions:
            # 修改变量名为 core_noise_reductions
            ax3.boxplot(core_noise_reductions, vert=True, patch_artist=True,
                       boxprops=dict(facecolor='lightblue', alpha=0.7),
                       medianprops=dict(color='red', linewidth=2))
            ax3.set_ylabel('平滑度提升率 (%)')
            # 修改标题，明确统计对象
            ax3.set_title('核心传感器(锅底)滤波效果分布', fontsize=12, fontweight='bold')
            ax3.grid(axis='y', alpha=0.3)
            
            # 添加统计信息
            stats_text = (f"中位数: {np.median(core_noise_reductions):.1f}%\n"
                          f"平均值: {np.mean(core_noise_reductions):.1f}%\n"
                          f"标准差: {np.std(core_noise_reductions):.1f}%")
            ax3.text(1.15, np.median(core_noise_reductions), stats_text,
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        # 4. 数据质量趋势图
        ax4 = axes[1, 1]
        if anomaly_rates and core_noise_reductions:
            # 质量得分计算也使用核心数据
            quality_scores = [100 - ar * 0.5 + nr * 0.5 for ar, nr in zip(anomaly_rates, core_noise_reductions)]
            
            ax4.plot(range(len(quality_scores)), quality_scores, marker='o', 
                    linestyle='-', color='purple', linewidth=2, markersize=8)
            ax4.fill_between(range(len(quality_scores)), quality_scores, alpha=0.3, color='purple')
            ax4.set_xlabel('文件序号')
            ax4.set_ylabel('质量得分')
            ax4.set_title('批量处理质量趋势', fontsize=12, fontweight='bold')
            ax4.grid(True, alpha=0.3)
            ax4.axhline(y=np.mean(quality_scores), color='r', linestyle='--', 
                       label=f'平均分: {np.mean(quality_scores):.1f}')
            ax4.legend()
        
        plt.tight_layout()
        output_file = output_folder / 'batch_processing_visual_summary.png'
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        plt.close()
        logger.info(f"✓ 批量处理汇总图表已保存: {output_file}")

    # ==================== 原有方法的调用增强 ====================

    def generate_quality_report(self, output_dir: Path) -> None:
        """生成数据质量报告（文本 + 可视化）"""
        # 原有的文本报告生成
        report_file = output_dir / f'data_quality_report_{self.current_file_name}.txt'
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(f"增强版电磁炉数据质量报告 - {self.current_file_name}\n")
            f.write("=" * 80 + "\n\n")
            f.write(f"报告生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            f.write("=== 数据质量汇总 ===\n")
            
            total_anomalies = 0
            anomaly_count = 0
            for key, value in self.quality_report.items():
                if 'anomalies' in key and isinstance(value, dict):
                    total_anomalies += value.get('count', 0)
                    anomaly_count += 1
            
            if anomaly_count > 0:
                f.write(f"异常值检测: 共检测到 {total_anomalies} 个异常值\n")
                avg_anomaly_rate = sum(value.get('percentage', 0) 
                                     for key, value in self.quality_report.items() 
                                     if 'anomalies' in key and isinstance(value, dict)) / anomaly_count
                f.write(f"平均异常率: {avg_anomaly_rate:.2f}%\n")
            
            filter_count = 0
            total_noise_reduction = 0
            for key, value in self.quality_report.items():
                if 'filtering' in key and isinstance(value, dict):
                    total_noise_reduction += value.get('noise_reduction', 0)
                    filter_count += 1
            
            if filter_count > 0:
                avg_noise_reduction = total_noise_reduction / filter_count
                f.write(f"滤波效果: 平均噪声减少 {avg_noise_reduction:.2f}%\n")
            
            f.write("\n" + "=" * 50 + "\n\n")
            
            for key, value in self.quality_report.items():
                f.write(f"{key}:\n")
                if isinstance(value, dict):
                    for sub_key, sub_value in value.items():
                        f.write(f"  {sub_key}: {sub_value}\n")
                else:
                    f.write(f"  {value}\n")
                f.write("\n")
        
        logger.info(f"质量报告已保存至: {report_file}")
        
        # 【新增】生成可视化报告
        if self.enable_visualization:
            self.plot_temperature_curves(output_dir)
            self.plot_anomaly_distribution(output_dir)
            self.plot_comprehensive_quality_report(output_dir)

    def clean_single_csv(self, file_path: str, output_path: Optional[str] = None, 
                        include_panel_temp: bool = True) -> bool:
        """清理单个CSV文件（增强可视化版）"""
        try:
            # 重置可视化数据
            self.visualization_data = {}
            self.quality_report = {}
            
            self.current_file_name = Path(file_path).stem
            logger.info(f"开始处理: {self.current_file_name}")
            logger.info(f"面板温度列开关: {'开启' if include_panel_temp else '关闭'}")
            logger.info(f"可视化模块: {'开启' if self.enable_visualization else '关闭'}")
            
            df = self.read_csv_with_encoding(file_path)
            if df is None:
                return False
            
            # 【关键修复】读取后立即清理特定脏数据行
            # 必须在所有计算前删除包含 "锅具类型..." 的文字行，否则它会引发后续流程的连锁NaN报警
            patterns_to_remove = ['锅具.*类型', '锅具.*干烧', '局部.*干烧']
            original_len = len(df)
            
            for pattern in patterns_to_remove:
                mask = df.astype(str).apply(
                    lambda x: x.str.contains(pattern, na=False, regex=True)
                ).any(axis=1)
                if mask.any():
                    df = df[~mask]
            
            if len(df) < original_len:
                logger.info(f"已提前精准删除 {original_len - len(df)} 行描述性文本 (锅具类型等)")

            # 接着清理全空行
            df = df.dropna(how='all')
            df = df.reset_index(drop=True)
            
            original_shape = df.shape
            logger.info(f"原始数据维度: {original_shape}")
            
            # 数据处理流程
            columns_to_drop = []
            keywords_to_remove = ['通道', '预留', 'TEMP']
            specific_columns_to_remove = ["空数据(无效)", "Unnamed: 52"]
            
            temperature_cols = self.find_temperature_columns(df)
            keep_temperature_col_highest = None
            keep_temperature_col_second = None
            
            if temperature_cols:
                logger.info(f"发现锅底温度列: {temperature_cols}")
                keep_temperature_col_highest, keep_temperature_col_second = self.get_top_temperature_columns(df, temperature_cols)
                
                if not include_panel_temp:
                    logger.info("已关闭面板温度列，将不保留第二温度列")
                    keep_temperature_col_second = None
            
            for col in df.columns:
                col_str = str(col)
                if (any(keyword in col_str for keyword in keywords_to_remove) or
                    col_str in specific_columns_to_remove or
                    (col in temperature_cols and 
                     col != keep_temperature_col_highest and 
                     col != keep_temperature_col_second)):
                    columns_to_drop.append(col)
            
            if columns_to_drop:
                df = df.drop(columns=columns_to_drop)
                logger.info(f"删除了 {len(columns_to_drop)} 列")
            
            rename_dict = {}
            if keep_temperature_col_highest and keep_temperature_col_highest in df.columns:
                rename_dict[keep_temperature_col_highest] = "锅底最高温度"
                logger.info(f"将列 '{keep_temperature_col_highest}' 重命名为 '锅底最高温度'")
            
            if include_panel_temp and keep_temperature_col_second and keep_temperature_col_second in df.columns:
                rename_dict[keep_temperature_col_second] = "面板温度"
                logger.info(f"将列 '{keep_temperature_col_second}' 重命名为 '面板温度'")
            
            if rename_dict:
                df = df.rename(columns=rename_dict)
                logger.info(f"成功重命名 {len(rename_dict)} 列: {list(rename_dict.values())}")
            
            # 【新增】将红外测温数据存入可视化字典
            if self.enable_visualization:
                if "锅底最高温度" in df.columns:
                    self.visualization_data['锅底最高温度_infrared'] = df["锅底最高温度"]
                if "面板温度" in df.columns:
                    self.visualization_data['面板温度_infrared'] = df["面板温度"]

            # 【关键修改】每一步操作后进行NaN诊断
            self._check_nan_status(df, "1. 预处理后")
            
            df = self.convert_ad_to_temperature(df)
            self._check_nan_status(df, "2. AD转温度后")
            
            df = self.detect_temperature_anomalies(df)
            # detect不改变值，但为了保险也查一下
            
            df = self.handle_temperature_anomalies(df)
            self._check_nan_status(df, "3. 异常插值后")
            
            df = self.apply_temperature_filtering(df)
            self._check_nan_status(df, "4. 滤波处理后")
            
            df = self.apply_power_filtering(df)
            df = self.clean_dataframe(df)
            
            # 【新增】面板温度物理检测 (在所有处理完成后进行最终把关)
            self.check_panel_temp_physics(df)
            
            self._check_nan_status(df, "5. 最终清理后")
            
            if output_path is None:
                output_path = file_path
            
            output_dir = Path(output_path).parent
            output_dir.mkdir(exist_ok=True)
            
            columns_to_save = [col for col in df.columns if not str(col).startswith('异常_')]
            df_to_save = df[columns_to_save]
            
            df_to_save.to_csv(output_path, index=False, encoding='utf-8-sig')
            
            # 生成质量报告（含可视化）
            self.generate_quality_report(output_dir)
            
            final_shape = df_to_save.shape
            logger.info(f"处理完成! 维度变化: {original_shape} -> {final_shape}")
            
            # 【新增】保存批量统计信息
            avg_anomaly_rate = np.mean([v['percentage'] for k, v in self.quality_report.items() 
                                       if '_anomalies' in k]) if self.quality_report else 0
            
            # 修改：区分计算所有列平均和核心列(锅底最高温度)的噪声降低率
            all_reductions = [v['noise_reduction'] for k, v in self.quality_report.items() 
                              if '_filtering' in k and 'noise_reduction' in v]
            avg_noise_reduction = np.mean(all_reductions) if all_reductions else 0
            
            # 尝试获取核心列的提升率
            core_noise_reduction = 0
            if '锅底最高温度_filtering' in self.quality_report:
                core_noise_reduction = self.quality_report['锅底最高温度_filtering'].get('noise_reduction', 0)
            elif all_reductions:
                # 如果没有改名为锅底最高温度，取第一个（通常是主列）
                core_noise_reduction = all_reductions[0]

            self.batch_stats.append({
                'file_name': self.current_file_name,
                'success': True,
                'anomaly_rate': avg_anomaly_rate,
                'avg_noise_reduction': avg_noise_reduction,
                'core_noise_reduction': core_noise_reduction  # 新增核心列统计
            })
            
            return True
            
        except Exception as e:
            logger.error(f"处理文件 {file_path} 时出错: {e}")
            import traceback
            logger.error(traceback.format_exc())
            
            # 失败也记录
            self.batch_stats.append({
                'file_name': Path(file_path).stem,
                'success': False,
                'anomaly_rate': 0,
                'avg_noise_reduction': 0
            })
            
            return False

    def clean_csv_files(self, folder_path: str, output_folder: Optional[str] = None,
                       include_panel_temp: bool = True) -> None:
        """批量清理CSV文件（增强可视化版）"""
        # 重置批量统计
        self.batch_stats = []
        self.failed_panel_checks = [] # 重置异常列表
        
        if not os.path.exists(folder_path):
            logger.error(f"输入文件夹不存在: {folder_path}")
            return
        
        if output_folder:
            os.makedirs(output_folder, exist_ok=True)
            logger.info(f"输出文件夹: {output_folder}")
        
        csv_files = glob.glob(os.path.join(folder_path, "*.csv"))
        
        if not csv_files:
            logger.warning(f"在文件夹 {folder_path} 中没有找到CSV文件")
            return
        
        logger.info(f"找到 {len(csv_files)} 个CSV文件")
        logger.info(f"面板温度列开关: {'开启' if include_panel_temp else '关闭'}")
        logger.info(f"可视化模块: {'开启' if self.enable_visualization else '关闭'}")
        
        success_count = 0
        
        for csv_file in csv_files:
            output_path = None
            if output_folder:
                output_path = os.path.join(output_folder, os.path.basename(csv_file))
            
            if self.clean_single_csv(csv_file, output_path, include_panel_temp=include_panel_temp):
                success_count += 1
            
            logger.info("-" * 80)
        
        # 生成批量处理汇总报告
        if output_folder and success_count > 0:
            self.generate_batch_summary(Path(output_folder), csv_files, success_count)
            
            # 【新增】生成批量汇总可视化
            if self.enable_visualization:
                self.plot_batch_summary_charts(Path(output_folder))
        
        logger.info(f"处理完成！成功处理 {success_count}/{len(csv_files)} 个文件")
        
        # [新增] 输出面板温度异常的文件汇总
        if self.failed_panel_checks:
            print("\n" + "=" * 60)
            print("\033[91m⚠️ 面板温度物理检查未通过的文件汇总:\033[0m")
            print("=" * 60)
            for item in self.failed_panel_checks:
                print(f"  • {item['file']} (检测列:{item['column']})")
                for issue in item['issues']:
                    print(f"      - {issue}")
            print("=" * 60 + "\n")
            
            # 同时记录到日志
            logger.warning("以下文件存在面板温度物理异常:")
            for item in self.failed_panel_checks:
                logger.warning(f"  - {item['file']} (列:{item['column']}): {item['issues']}")
            
        logger.info(f"处理完成！成功处理 {success_count}/{len(csv_files)} 个文件")
        
        # [新增] 输出面板温度异常的文件汇总
        if self.failed_panel_checks:
            print("\n" + "=" * 60)
            print("\033[91m⚠️ 面板温度物理检查未通过的文件汇总:\033[0m")
            print("=" * 60)
            for item in self.failed_panel_checks:
                print(f"  • {item['file']} (检测列:{item['column']})")
                for issue in item['issues']:
                    print(f"      - {issue}")
            print("=" * 60 + "\n")
            
            # 同时记录到日志
            logger.warning("以下文件存在面板温度物理异常:")
            for item in self.failed_panel_checks:
                logger.warning(f"  - {item['file']} (列:{item['column']}): {item['issues']}")

    def generate_batch_summary(self, output_folder: Path, csv_files: List[str], success_count: int) -> None:
        """生成批量处理汇总报告"""
        summary_file = output_folder / 'batch_processing_summary.txt'
        
        with open(summary_file, 'w', encoding='utf-8') as f:
            f.write("电磁炉数据批量处理汇总报告\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"处理时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"输入文件夹: {Path(csv_files[0]).parent}\n")
            f.write(f"输出文件夹: {output_folder}\n\n")
            
            f.write(f"处理统计:\n")
            f.write(f"  总文件数: {len(csv_files)}\n")
            f.write(f"  成功处理: {success_count}\n")
            f.write(f"  失败文件: {len(csv_files) - success_count}\n")
            f.write(f"  成功率: {success_count/len(csv_files)*100:.1f}%\n\n")
            
            f.write("处理的文件列表:\n")
            for i, csv_file in enumerate(csv_files, 1):
                file_name = Path(csv_file).name
                status = "✓ 成功" if i <= success_count else "✗ 失败"
                f.write(f"  {i:2d}. {file_name:<30} {status}\n")
        
        logger.info(f"批量处理汇总报告已保存至: {summary_file}")


# 主程序入口
if __name__ == "__main__":
    print("=" * 80)
    print("电磁炉数据增强清理器 v4.1 - 红外测温优化版")
    print("=" * 80)
    
    # 配置路径
    input_folder = r"F:\温度模型\面板温度实验数据汇总\五月下寻数据"
    output_folder = r"F:\温度模型\面板温度实验数据汇总\5月数据汇总"
    
    # ===== 配置项 =====
    INCLUDE_PANEL_TEMP = False   # 是否保留面板温度列
    ENABLE_VISUALIZATION = False  # 是否启用可视化功能
    # ===================
    
    # 创建增强版清理器（可视化版）
    cleaner = EnhancedStoveDataCleanerWithViz(enable_visualization=ENABLE_VISUALIZATION)
    
    print(f"输入文件夹: {input_folder}")
    print(f"输出文件夹: {output_folder}")
    print(f"面板温度列: {'保留' if INCLUDE_PANEL_TEMP else '不保留'}")
    print(f"可视化功能: {'开启' if ENABLE_VISUALIZATION else '关闭'}")
    print(f"处理开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("-" * 80)
    
    # 执行清理
    cleaner.clean_csv_files(input_folder, output_folder, include_panel_temp=INCLUDE_PANEL_TEMP)
    
    # 显示输出结构
    if os.path.exists(output_folder):
        print(f"\n输出文件结构:")
        print(f"📁 {output_folder}/")
        print(f"  ├── 📄 *.csv (处理后的数据文件)")
        print(f"  ├── 📄 data_quality_report_*.txt (文本质量报告)")
        print(f"  ├── 📊 *_temperature_curves.png (温度曲线图)")
        print(f"  ├── 📊 *_anomaly_distribution.png (异常分布图)")
        print(f"  ├── 📊 *_comprehensive_quality_report.png (综合质量报告)")
        print(f"  ├── 📊 batch_processing_visual_summary.png (批量处理汇总图)")
        print(f"  └── 📄 batch_processing_summary.txt (批量处理文本汇总)")

    print("\n" + "=" * 80)
    print("处理完成！")
    print("=" * 80)