# -*- coding: utf-8 -*-
import os
import glob
import logging
from pathlib import Path
from datetime import datetime
from typing import Optional, Tuple, List, Dict, Any

import pandas as pd
import chardet

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('infrared_panel_audit.log', encoding='utf-8', mode='w'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class InfraredPanelTempAuditor:
    """专项复查脚本：遍历文件夹，复用原批处理脚本中的面板红外温度物理检查逻辑。"""

    def __init__(self):
        self.failed_panel_checks: List[Dict[str, Any]] = []
        self.current_file_name = ''
        self.current_file_path = ''

    def detect_file_encoding(self, file_path: str, sample_size: int = 20000) -> Tuple[Optional[str], float]:
        try:
            with open(file_path, 'rb') as f:
                raw_data = f.read(sample_size)
                result = chardet.detect(raw_data)
                return result.get('encoding'), result.get('confidence', 0.0)
        except Exception as e:
            logger.warning(f'编码检测失败 {file_path}: {e}')
            return None, 0.0

    def read_csv_with_encoding(self, file_path: str) -> Optional[pd.DataFrame]:
        detected_encoding, confidence = self.detect_file_encoding(file_path)
        logger.info(f'[{os.path.basename(file_path)}] 编码检测结果: {detected_encoding} (置信度: {confidence:.2f})')

        encodings_to_try = ['utf-8', 'utf-8-sig', 'gbk', 'gb18030', 'gb2312', 'latin1']
        if detected_encoding and confidence > 0.7:
            detected_lower = detected_encoding.lower()
            if detected_lower in encodings_to_try:
                encodings_to_try.remove(detected_lower)
            encodings_to_try.insert(0, detected_lower)

        for encoding in encodings_to_try:
            try:
                df = pd.read_csv(file_path, encoding=encoding, sep=None, engine='python')
                logger.info(f'[{os.path.basename(file_path)}] 成功使用编码 {encoding} 读取文件')
                return df
            except (UnicodeDecodeError, UnicodeError):
                continue
            except Exception as e:
                logger.warning(f'[{os.path.basename(file_path)}] 使用编码 {encoding} 读取失败: {e}')
                continue

        logger.error(f'无法读取文件: {file_path}')
        return None

    def check_panel_temp_physics(self, df: pd.DataFrame) -> Optional[Dict[str, Any]]:
        """
        复用 `1.5csv批处理可视化版.py` 的面板温度物理合理性检测逻辑：
        1. 不能出现负数
        2. 相邻点跳变不能超过100度
        3. 不能为常值
        """
        panel_col = None
        for col in df.columns:
            if '面板' in str(col) and '温度' in str(col):
                panel_col = col
                break

        if panel_col is None:
            return {
                'status': 'SKIPPED',
                'column': None,
                'issues': ['未找到面板温度列'],
                'row_numbers': []
            }

        try:
            series = pd.to_numeric(df[panel_col], errors='coerce')
            valid_series = series.dropna()

            if valid_series.empty:
                return {
                    'status': 'FAILED',
                    'column': panel_col,
                    'issues': ['面板温度列全部为空或无法转为数值'],
                    'row_numbers': []
                }

            issues: List[str] = []
            row_numbers: List[int] = []

            negative_mask = valid_series < 0
            if negative_mask.any():
                neg_indices = valid_series[negative_mask].index.tolist()
                row_numbers.extend([int(i) + 2 for i in neg_indices])
                neg_indices_str = ', '.join(str(int(i) + 2) for i in neg_indices[:10])
                if len(neg_indices) > 10:
                    neg_indices_str += '...'
                min_val = valid_series.min()
                issues.append(f'存在负数(最低{min_val:.1f}℃, 文件行号:[{neg_indices_str}])')

            jumps = valid_series.diff().abs()
            jump_mask = jumps > 100
            if jump_mask.any():
                jump_indices = jumps[jump_mask].index.tolist()
                row_numbers.extend([int(i) + 2 for i in jump_indices])
                jump_indices_str = ', '.join(str(int(i) + 2) for i in jump_indices[:10])
                if len(jump_indices) > 10:
                    jump_indices_str += '...'
                max_jump = jumps.max()
                issues.append(f'存在剧烈跳变(最大单步{max_jump:.1f}℃, 文件行号:[{jump_indices_str}])')

            if valid_series.nunique() <= 1 or valid_series.std() == 0:
                row_numbers.extend([2, len(df) + 1])
                issues.append(f'数据为常值(始终为{valid_series.iloc[0]:.1f}℃)')

            row_numbers = sorted(set(row_numbers))

            if issues:
                result = {
                    'status': 'FAILED',
                    'column': panel_col,
                    'issues': issues,
                    'row_numbers': row_numbers
                }
                self.failed_panel_checks.append({
                    'file': self.current_file_name,
                    'path': self.current_file_path,
                    'column': panel_col,
                    'issues': issues,
                    'row_numbers': row_numbers
                })
                return result

            return {
                'status': 'PASSED',
                'column': panel_col,
                'issues': [],
                'row_numbers': []
            }
        except Exception as e:
            logger.error(f'面板温度物理检测出错 {self.current_file_name}: {e}')
            return {
                'status': 'ERROR',
                'column': panel_col,
                'issues': [f'检测出错: {e}'],
                'row_numbers': []
            }

    def audit_file(self, file_path: str) -> Dict[str, Any]:
        self.current_file_name = os.path.basename(file_path)
        self.current_file_path = file_path

        df = self.read_csv_with_encoding(file_path)
        if df is None:
            return {
                'file': self.current_file_name,
                'path': file_path,
                'status': 'READ_FAILED',
                'column': None,
                'issues': ['文件读取失败'],
                'row_numbers': []
            }

        result = self.check_panel_temp_physics(df)
        result.update({
            'file': self.current_file_name,
            'path': file_path,
            'rows': len(df)
        })
        return result

    def write_summary(self, output_dir: Path, results: List[Dict[str, Any]]) -> Path:
        summary_path = output_dir / 'infrared_panel_audit_summary.txt'
        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write('红外面板温度专项复查汇总报告\n')
            f.write('=' * 80 + '\n\n')
            f.write(f'生成时间: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}\n')
            f.write(f'总文件数: {len(results)}\n')
            f.write(f'异常文件数: {sum(1 for r in results if r["status"] == "FAILED")}\n')
            f.write(f'读取失败文件数: {sum(1 for r in results if r["status"] == "READ_FAILED")}\n')
            f.write(f'未找到面板温度列文件数: {sum(1 for r in results if r["status"] == "SKIPPED")}\n\n')

            f.write('=== 文件级检查结果 ===\n\n')
            for item in results:
                f.write(f'文件: {item["file"]}\n')
                f.write(f'路径: {item["path"]}\n')
                f.write(f'状态: {item["status"]}\n')
                if item.get('column'):
                    f.write(f'检测列: {item["column"]}\n')
                if 'rows' in item:
                    f.write(f'数据行数: {item["rows"]}\n')
                if item.get('issues'):
                    f.write('问题:\n')
                    for issue in item['issues']:
                        f.write(f'  - {issue}\n')
                if item.get('row_numbers'):
                    row_text = ', '.join(str(n) for n in item['row_numbers'][:50])
                    if len(item['row_numbers']) > 50:
                        row_text += ' ...'
                    f.write(f'异常文件行号: {row_text}\n')
                f.write('\n')

            if self.failed_panel_checks:
                f.write('=' * 80 + '\n')
                f.write('=== 面板红外温度异常文件汇总 ===\n\n')
                for item in self.failed_panel_checks:
                    f.write(f'文件: {item["file"]}\n')
                    f.write(f'路径: {item["path"]}\n')
                    f.write(f'检测列: {item["column"]}\n')
                    for issue in item['issues']:
                        f.write(f'  - {issue}\n')
                    if item['row_numbers']:
                        row_text = ', '.join(str(n) for n in item['row_numbers'][:50])
                        if len(item['row_numbers']) > 50:
                            row_text += ' ...'
                        f.write(f'  - 汇总行号: {row_text}\n')
                    f.write('\n')

        logger.info(f'专项复查汇总已保存至: {summary_path}')
        return summary_path

    def audit_folder(self, folder_path: str, output_folder: Optional[str] = None) -> List[Dict[str, Any]]:
        if not os.path.exists(folder_path):
            raise FileNotFoundError(f'输入文件夹不存在: {folder_path}')

        if output_folder is None:
            output_folder = folder_path

        output_dir = Path(output_folder)
        output_dir.mkdir(parents=True, exist_ok=True)

        csv_files = sorted(glob.glob(os.path.join(folder_path, '*.csv')))
        if not csv_files:
            raise FileNotFoundError(f'在文件夹 {folder_path} 中没有找到CSV文件')

        logger.info(f'开始专项复查，共发现 {len(csv_files)} 个CSV文件')
        results: List[Dict[str, Any]] = []

        for idx, csv_file in enumerate(csv_files, start=1):
            logger.info(f'[{idx}/{len(csv_files)}] 检查文件: {os.path.basename(csv_file)}')
            result = self.audit_file(csv_file)
            results.append(result)

            if result['status'] == 'FAILED':
                logger.warning(f'  ⚠️ 检测到红外面板温度异常: {result["file"]} -> {result["issues"]}')
            elif result['status'] == 'PASSED':
                logger.info('  ✓ 面板红外温度检查通过')
            elif result['status'] == 'SKIPPED':
                logger.info('  - 未找到面板温度列，跳过')
            else:
                logger.error(f'  ✗ 文件检查失败: {result["issues"]}')

        self.write_summary(output_dir, results)
        return results


if __name__ == '__main__':
    INPUT_FOLDER = r'F:\温度模型\面板温度实验数据汇总\五月新数据-副本'
    OUTPUT_FOLDER = r'F:\温度模型\面板温度实验数据汇总\五月新数据-副本'

    auditor = InfraredPanelTempAuditor()
    auditor.audit_folder(INPUT_FOLDER, OUTPUT_FOLDER)
