# -*- coding: utf-8 -*-
"""数据标签分析脚本"""
import os
import sys
from collections import OrderedDict
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR / 'orca_detector'))
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

from database_parser import label_files
from orca_params import TARGET_LABELS_PATH
from target_metadata import TargetMetadata
import soundfile as sf


samples = label_files()
metadata = TargetMetadata(TARGET_LABELS_PATH)

print('=' * 65)
print('   水下目标声音分类识别系统 - 数据集目标类别一览')
print('=' * 65)

total_files = 0
total_duration = 0.0
sorted_labels = sorted(samples.items(), key=lambda x: len(x[1]), reverse=True)
grouped_labels = OrderedDict()

for i, (label, files) in enumerate(sorted_labels, 1):
    meta = metadata.resolve(label)
    duration = 0.0
    for f in files:
        try:
            info = sf.info(f)
            duration += info.duration
        except Exception:
            pass
    total_files += len(files)
    total_duration += duration

    grouped_labels.setdefault(meta['target_type_name'], []).append(meta['display_name'])
    print(f'{i:2d}. [{meta["target_type_name"]}] {meta["display_name"]:<40s} {len(files):4d}个音频  {duration:8.1f}秒')

print('=' * 65)
print(f'  合计: {len(samples)} 个目标类别, {total_files} 个音频文件, {total_duration/60:.1f} 分钟')
print('=' * 65)

print('\n目标大类:')
for target_type_name, display_names in grouped_labels.items():
    print(f'   {target_type_name} ({len(display_names)}类):')
    for display_name in display_names:
        print(f'      - {display_name}')

print('\n模型任务:')
print('   当前阶段: 已接入水生生物声音、DS3500 船只目标和背景噪声，输出各目标类别的 Softmax 概率。')
print('   输入: 96帧×64频带 Mel频谱图 (0.96秒音频片段)')
print(f'   输出: {len(samples)}分类 Softmax')
print('   未来扩展: 新增潜艇、UUV、水下设备等真实音频后，补充标签配置并重新提取特征、训练模型。')
