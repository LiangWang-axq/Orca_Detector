# 特征提取与机器学习方法对比实验

本实验用于满足“探索不同特征提取和机器学习方法在水下目标声音分类识别中的优劣势，提高识别准确性和鲁棒性”的课程要求。为保持实现简单、结果可复现，实验复用项目当前已经生成的 log-mel spectrogram 特征、训练权重和分类报告，不新增复杂算法。

## 1. 特征提取方案

当前系统先把 `.wav` 水下声音文件切分为短音频片段，再统一重采样并转换为 log-mel spectrogram。该特征把一维波形转换为“时间-频率”二维表示，可以保留船只、鲸豚、海豹和背景噪声等目标在频率分布与时间变化上的差异。

本项目没有直接使用原始波形训练分类器，而是以 log-mel spectrogram 作为通用输入特征。这样做的优点是实现稳定、计算量可控，并且能同时服务传统机器学习基线和深度学习模型。

## 2. 对比方法

| 方法 | 特征输入 | 分类模型 | 定位 |
| --- | --- | --- | --- |
| `logreg` | log-mel spectrogram | 扁平化后的 softmax 线性分类器 | 简单传统机器学习基线 |
| `vggish` | log-mel spectrogram | AudioSet 预训练 VGGish CNN + 自定义分类层 | 深度特征/迁移学习方法 |

`logreg` 的结构简单，训练和评估速度快，适合验证数据划分、标签编码和特征提取流程是否正确。但它把 spectrogram 扁平化后进行线性分类，难以充分建模水声目标在局部时频纹理上的差异。

`vggish` 使用预训练卷积网络提取时频图中的局部模式，再针对本项目的水下目标类别进行分类。它能更好地捕捉船只噪声、海洋背景声和生物声音之间的复杂差异，但训练成本更高，对 TensorFlow/Keras 环境和预训练权重文件更敏感。

## 3. 已验证结果

以下结果来自仓库 `results/` 中已有的分类报告文件。

| 方法 | 测试准确率 | Macro F1 | Weighted F1 | 结果文件 |
| --- | ---: | ---: | ---: | --- |
| `logreg` | 0.6870 | 0.7177 | 0.6768 | `results/classification_report_2026-06-18-12-35-55.581781.json` |
| `vggish` | 0.8704 | 0.9002 | 0.8693 | `results/classification_report_2026-06-21-19-16-38.991897.json` |

从结果看，VGGish 在测试准确率、Macro F1 和 Weighted F1 上都明显优于 logreg。Macro F1 的提升说明深度特征方法不仅提高了整体准确率，也改善了多类别任务中各类别的平均识别表现。

## 4. 优劣势分析

`logreg` 的优势是简单、训练快、结果易解释，适合作为快速基线。如果 logreg 指标很低，可以优先检查数据质量、标签分布和特征提取流程。但它对复杂水声场景的表达能力有限，遇到频谱形态相近的船只类别或噪声干扰时更容易混淆。

`vggish` 的优势是识别准确率更高，鲁棒性更好。预训练 CNN 已经从大规模音频数据中学习了通用声音特征，迁移到水下目标分类后，可以更有效地利用 spectrogram 中的局部频谱纹理。因此它更适合作为本项目的主模型。

`vggish` 的不足是训练慢、依赖预训练权重和深度学习环境，CPU 环境下训练时间明显长于 logreg。如果后续继续提高鲁棒性，建议优先在 VGGish 路线上做小步实验，例如补充更多真实水下目标数据、比较不同数据范围、检查混淆矩阵和针对易混类别扩充样本，而不是一次性引入大量新模型。

## 5. 可复现实验命令

生成或刷新特征：

```powershell
D:\anaconda3\envs\orca_detector\python.exe orca_detector\orca.py features --overwrite
```

训练并评估 logreg 基线：

```powershell
D:\anaconda3\envs\orca_detector\python.exe orca_detector\orca.py train --model-name logreg --weight-profile fish_vessel
D:\anaconda3\envs\orca_detector\python.exe orca_detector\orca.py infer --model-name logreg --weight-profile fish_vessel --weights-path results\logreg\weights.best.fish_vessel.hdf5
```

训练并评估 VGGish 模型：

```powershell
D:\anaconda3\envs\orca_detector\python.exe orca_detector\orca.py train --model-name vggish --weight-profile fish_vessel
D:\anaconda3\envs\orca_detector\python.exe orca_detector\orca.py infer --model-name vggish --weight-profile fish_vessel --weights-path results\vggish\weights.best.fish_vessel.hdf5
```

如只需展示已有结果，无需重新训练，可直接引用上表中的两个 `classification_report_*.json` 文件。
