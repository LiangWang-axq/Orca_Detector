# DS3500 船只数据接入与训练记录

## 数据来源

- 数据集：ModelScope `qianpeng897/DS3500`
- 授权：CC BY 4.0
- 本项目使用文件：`data/raw/ds3500/DS3500/DS3500.zip`
- 整理后目录：`datasets/DS3500_A` 至 `datasets/DS3500_E`

DS3500 的 A-D 类在本项目中作为“船只目标”展示，E 类作为“背景噪声”展示。该数据集不包含已验证的真实潜艇类别，因此不能把本轮实验表述为潜艇识别实验。

## 5 类别对照表

DS3500 沿用 ShipsEar 的 A-E 类别体系，原始文件名中的数字 `0-4` 在本项目中分别整理为 `DS3500_A` 至 `DS3500_E`。

| 类别 | 包含的船舶 / 声音类型 |
| :---: | :--- |
| A | 挖泥船、渔船、贻贝船、拖网渔船、拖船 |
| B | 摩托艇、引航船、帆船 |
| C | 客运渡轮（客船） |
| D | 远洋班轮、滚装船 |
| E | 海洋环境噪声（风、雨、背景水声等） |

## 数据规模

| 标签目录 | 目标大类 | 文件数 | 约合时长 |
| --- | --- | ---: | ---: |
| `DS3500_A` | 船只目标 | 369 | 30.75 分钟 |
| `DS3500_B` | 船只目标 | 301 | 25.08 分钟 |
| `DS3500_C` | 船只目标 | 843 | 70.25 分钟 |
| `DS3500_D` | 船只目标 | 486 | 40.50 分钟 |
| `DS3500_E` | 背景噪声 | 224 | 18.67 分钟 |

接入 DS3500 后，当前数据集总计 28 个目标类别、4677 个音频文件、约 417.5 分钟。

## 已执行命令

```powershell
D:\anaconda3\envs\orca_detector\python.exe scripts\prepare_ds3500.py --raw-root data\raw\ds3500\extracted\DS3500 --output-root datasets
D:\anaconda3\envs\orca_detector\python.exe show_labels.py
D:\anaconda3\envs\orca_detector\python.exe orca_detector\orca.py features --overwrite
D:\anaconda3\envs\orca_detector\python.exe orca_detector\orca.py train --model-name logreg
D:\anaconda3\envs\orca_detector\python.exe orca_detector\orca.py infer --model-name logreg
D:\anaconda3\envs\orca_detector\python.exe orca_detector\orca.py train --model-name vggish
D:\anaconda3\envs\orca_detector\python.exe orca_detector\orca.py infer --model-name vggish --weights-path results\vggish\2026-06-18-12-36-24.977845\weights.best.hdf5
```

VGGish 在 CPU 环境中训练较慢，训练命令在 1 小时工具超时处停止；中途保存的最佳 checkpoint 已能正常评估，并已复制为 `results/vggish/weights.best.hdf5`。

## 测试集结果

| 模型 | 测试准确率 | Macro F1 | Weighted F1 | 结果文件 |
| --- | ---: | ---: | ---: | --- |
| `logreg` | 0.6870 | 0.7177 | 0.6768 | `results/classification_report_2026-06-18-12-35-55.581781.json` |
| `vggish` | 0.8006 | 0.8337 | 0.7971 | `results/classification_report_2026-06-18-13-37-32.292505.json` |

VGGish 对 DS3500 新类别的测试集指标：

| 标签 | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| `DS3500_A` | 0.6768 | 0.6167 | 0.6453 | 180 |
| `DS3500_B` | 0.7324 | 0.3467 | 0.4706 | 150 |
| `DS3500_C` | 0.7015 | 0.8847 | 0.7825 | 425 |
| `DS3500_D` | 0.6680 | 0.6816 | 0.6747 | 245 |
| `DS3500_E` | 0.9643 | 0.7364 | 0.8351 | 110 |

## 后续建议

1. 把 DS3500 作为“船只/背景噪声”阶段性实验结果写入报告。
2. 若要覆盖潜艇或 UUV，继续寻找包含真实潜艇/UUV/水下航行器声音的数据集，不要用 DS3500 代替潜艇数据。
3. 新增数据后保持同一扩展方式：放入 `datasets/<标签名>/`，更新 `config/target_labels.json`，重新运行 `features --overwrite`、`train` 和 `infer`。
