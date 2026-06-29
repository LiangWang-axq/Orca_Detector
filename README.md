# 水下目标声音分类识别系统

一个基于 log-mel spectrogram 与 VGGish 迁移学习的水下声音分类项目。项目在开源仓库
[`paloukari/OrcaDetector`](https://github.com/paloukari/OrcaDetector) 的工作流基础上进行二次开发，将原有海洋生物声音识别流程扩展为面向鱼类/水生生物、船舶目标和背景噪声的水下目标分类原型系统。

当前系统支持命令行和 Web 控制台两种使用方式，可以完成数据集整理、特征提取、模型训练、测试评估、训练曲线查看和单个 `.wav` 文件预测。

## 项目特性

- 基于 VGGish + AudioSet 预训练权重进行水声分类迁移学习。
- 保留轻量 `logreg` 基线模型，便于快速验证特征和数据划分。
- 支持 `fish_only` 与 `fish_vessel` 两种实验范围，对比原始水生生物分类和加入船舶数据后的复合任务。
- 接入 DS3500 船舶/背景噪声数据，形成 28 类水下目标分类实验。
- 提供 Flask Web 控制台，支持数据概览、训练、测试、训练曲线和单文件上传预测。
- 使用 `config/target_labels.json` 管理目标类别显示名和目标大类，便于后续扩展潜航器、水下设备等标签。
- 训练流程包含 EarlyStopping、最佳权重保存、TensorBoard 日志和验证集损失触发的学习率衰减。

## 项目来源

本项目不是从零开始的模型工程，而是在 `paloukari/OrcaDetector` 基础上的复现与扩展：

- 源项目主要面向 Watkins Marine Mammal Sound Database 的海洋哺乳动物声音识别，并包含 Orcasound 水听器直播推理流程。
- 本项目保留了 VGGish、log-mel spectrogram、`features` / `train` / `infer` 等核心流程。
- 本项目新增了 DS3500 船舶/背景噪声数据接入、目标类别元数据、Web 控制台、单文件上传预测、实验范围选择和类别权重实验。

## 快速开始

已验证环境示例为 Windows + Conda：

```powershell
cd D:\NUAA\课程\人工智能技术及应用实践\OrcaDetector-master
D:\anaconda3\envs\orca_detector\python.exe orca_detector\orca.py --help
```

如果你的环境名称不同，可以先激活自己的 Conda 环境：

```powershell
conda activate orca_detector
python orca_detector\orca.py --help
```

### 生成特征

```powershell
D:\anaconda3\envs\orca_detector\python.exe orca_detector\orca.py features --overwrite
```

该命令会扫描 `datasets/` 下的 `.wav` 文件，并生成：

- `datasets/TRAIN.features`
- `datasets/VALIDATE.features`
- `datasets/TEST.features`

默认按类别分层划分数据集，比例为训练集 70%、验证集 20%、测试集 10%。

### 训练模型

训练 VGGish：

```powershell
D:\anaconda3\envs\orca_detector\python.exe orca_detector\orca.py train --model-name vggish --weight-profile fish_vessel
```

训练 logreg 基线：

```powershell
D:\anaconda3\envs\orca_detector\python.exe orca_detector\orca.py train --model-name logreg --weight-profile fish_vessel
```

如需尝试类别均衡权重：

```powershell
D:\anaconda3\envs\orca_detector\python.exe orca_detector\orca.py train --model-name vggish --weight-profile fish_vessel --class-weight-mode balanced
```

### 测试评估

```powershell
D:\anaconda3\envs\orca_detector\python.exe orca_detector\orca.py infer --model-name vggish --weight-profile fish_vessel
```

评估结果会写入 `results/`，包括分类报告和混淆矩阵。

### 单文件预测

```powershell
D:\anaconda3\envs\orca_detector\python.exe orca_detector\orca.py predict-file --audio-path "C:\path\to\audio.wav" --model-name vggish --weight-profile fish_vessel --top-k 3
```

### 启动 Web 控制台

```powershell
$env:CONDA_ENV_PATH = "D:\anaconda3\envs\orca_detector"
D:\anaconda3\envs\orca_detector\python.exe web_app.py
```

浏览器打开：

```text
http://127.0.0.1:5000
```

Web 页面提供数据概览、训练任务、模型测试、训练曲线、近期训练记录和 `.wav` 文件上传预测。

## 数据集

当前项目包含两类数据来源：

| 数据来源 | 用途 | 当前状态 |
| --- | --- | --- |
| 原 OrcaDetector / Marine 声音数据 | 水生生物声音分类基础任务 | 已接入 |
| DS3500 | 船舶目标与背景噪声扩展任务 | 已接入 |
| QiandaoEar22 | UUV/潜航器扩展候选数据 | 已准备接入脚本，需用户手动下载原始数据 |

DS3500 在本项目中的标签组织如下：

| 标签目录 | 目标大类 | 音频数量 | 约合时长 |
| --- | --- | ---: | ---: |
| `datasets/DS3500_A` | 船只目标 | 369 | 30.75 分钟 |
| `datasets/DS3500_B` | 船只目标 | 301 | 25.08 分钟 |
| `datasets/DS3500_C` | 船只目标 | 843 | 70.25 分钟 |
| `datasets/DS3500_D` | 船只目标 | 486 | 40.50 分钟 |
| `datasets/DS3500_E` | 背景噪声 | 224 | 18.67 分钟 |

接入 DS3500 后，当前完整实验范围为 28 类、4677 个音频文件，约 417.5 分钟。

查看当前数据摘要：

```powershell
D:\anaconda3\envs\orca_detector\python.exe show_labels.py
```

## 实验范围

项目通过 `weight_profile` 区分不同实验范围：

| profile | 含义 | 说明 |
| --- | --- | --- |
| `fish_only` | 鱼类/水生生物范围 | 排除 DS3500 船舶与背景类别 |
| `fish_vessel` | 鱼类/水生生物 + 船舶/背景范围 | 保留 DS3500_A 至 DS3500_E |

这两个范围会影响训练标签、评估标签、默认权重路径和标签编码器路径。命令行和 Web 控制台都支持选择实验范围。

## 模型与训练机制

### 特征

项目先将 `.wav` 音频切分为短片段，再统一转换为 log-mel spectrogram。核心特征参数：

| 参数 | 值 |
| --- | ---: |
| 采样率 | 16000 Hz |
| 输入尺寸 | `96 x 64 x 1` |
| Mel 频带数 | 64 |
| STFT 窗口长度 | 0.025 s |
| STFT hop 长度 | 0.010 s |
| 单个样本窗口 | 0.96 s |

### 模型

| 模型 | 说明 |
| --- | --- |
| `logreg` | 将 log-mel spectrogram 扁平化后输入 softmax 线性分类器，训练快，适合作为基线 |
| `vggish` | 使用 AudioSet 预训练 VGGish 卷积网络提取时频特征，再接自定义分类层 |

### 训练策略

| 机制 | 当前设置 |
| --- | --- |
| 最大 epoch | 100 |
| batch size | 64 |
| 优化器 | Adam |
| VGGish 学习率 | 0.001 |
| logreg 学习率 | 0.005 |
| 损失函数 | categorical crossentropy |
| EarlyStopping | 监控 `val_loss`，patience = 10 |
| ModelCheckpoint | 保存验证损失最低的 `weights.best.hdf5` |
| ReduceLROnPlateau | `val_loss` 停滞 2 轮后学习率乘以 0.2 |
| Dropout | 0.4 |
| L2 正则化 | 0.01 |

## 已验证结果

以下结果来自当前仓库已有分类报告，主要用于说明 baseline 与 VGGish 迁移学习方法的差异。

| 实验范围 | 模型 | 测试准确率 | Macro F1 | Weighted F1 | 结果文件 |
| --- | --- | ---: | ---: | ---: | --- |
| `fish_vessel` | `logreg` | 0.6870 | 0.7177 | 0.6768 | `results/classification_report_2026-06-18-12-35-55.581781.json` |
| `fish_vessel` | `vggish` | 0.8704 | 0.9002 | 0.8693 | `results/classification_report_2026-06-21-19-16-38.991897.json` |

更完整的模型对比见 [docs/feature-model-comparison.md](docs/feature-model-comparison.md)。DS3500 接入过程和船舶类别结果见 [docs/ds3500-training-results.md](docs/ds3500-training-results.md)。

## 项目结构

```text
.
├── web_app.py                         # Flask Web 控制台后端
├── show_labels.py                     # 数据集标签、时长和目标大类摘要
├── config/
│   └── target_labels.json             # 目标类别显示名和大类配置
├── datasets/                          # 数据集目录与 TRAIN/VALIDATE/TEST.features
├── docs/                              # 数据接入、实验结果和模型对比文档
├── orca_detector/
│   ├── orca.py                        # Click 命令行入口
│   ├── database_parser.py             # 文件索引、数据划分、特征生成
│   ├── training.py                    # 模型训练流程
│   ├── inference.py                   # 测试集评估与单文件预测
│   ├── orca_params.py                 # 路径、实验范围和训练参数
│   ├── vggish_model.py                # VGGish 模型结构
│   ├── logreg_model.py                # logreg 基线模型
│   └── target_metadata.py             # 目标元数据解析
├── results/                           # 权重、标签编码器、分类报告、混淆矩阵、训练曲线
├── scripts/
│   ├── prepare_ds3500.py              # DS3500 数据整理脚本
│   └── prepare_qiandaoear22.py        # QiandaoEar22 数据整理脚本
├── templates/
│   └── index.html                     # Web 前端页面
└── vggish_weights/                    # VGGish 预训练权重
```

## 结果与产物

训练和评估产物主要保存在 `results/`：

| 路径 | 说明 |
| --- | --- |
| `results/<model>/<profile>/<timestamp>/weights.best.hdf5` | 单次训练保存的最佳权重 |
| `results/<model>/weights.best.<profile>.hdf5` | 对应实验范围的默认权重链接/副本 |
| `results/label_encoder_latest.<profile>.p` | 对应实验范围的标签编码器 |
| `results/classification_report_*.json` | 分类报告 |
| `results/confusion_matrix_*.csv` | 混淆矩阵 |
| `results/<model>/<profile>/<timestamp>/*.png` | 训练损失和准确率曲线 |
| `results/tensorboard/` | TensorBoard 日志 |

## 新增目标类别

如果要继续扩展到潜航器、真实潜艇、水下设备或其他水声目标，建议按下面流程进行：

1. 将真实 `.wav` 数据放入 `datasets/<标签名>/`。
2. 在 `config/target_labels.json` 中配置显示名、目标大类和启用状态。
3. 运行 `show_labels.py` 检查标签、数量和时长。
4. 运行 `orca_detector\orca.py features --overwrite` 重新生成特征。
5. 使用 `train` 重新训练模型。
6. 使用 `infer` 查看测试集结果，再使用 `predict-file` 或 Web 上传进行单文件预测。

## 已知限制

- 当前已经接入 DS3500 船舶/背景数据，但尚未接入可直接验证的真实潜艇数据。
- `config/target_labels.json` 只是显示层元数据，不会让模型自动具备新类别识别能力。
- QiandaoEar22 目前提供整理脚本和说明，但原始数据需要手动下载后才能训练。
- 模型效果会受到采样设备、水域环境、噪声、距离、音频长度和类别样本量影响。
- `orca_detector/requirements.pip` 是旧版依赖参考，不适合作为 Python 3.10 环境的一键安装清单。
- Web 后端的部分子进程路径仍按本机验证环境配置，换机器运行时可能需要调整 `CONDA_ENV_PATH` 或相关路径。

## 相关文档

- [DS3500 船只数据接入与训练记录](docs/ds3500-training-results.md)
- [特征与模型对比实验](docs/feature-model-comparison.md)
- [QiandaoEar22 UUV 数据下载与接入说明](docs/qiandaoear22-download-and-training.md)

## 致谢

- [`paloukari/OrcaDetector`](https://github.com/paloukari/OrcaDetector)：本项目复现和扩展的开源基础。
- Watkins Marine Mammal Sound Database：源项目使用的海洋哺乳动物声音数据来源。
- ModelScope `qianpeng897/DS3500`：本项目船舶/背景噪声扩展实验的数据来源。
- VGGish / AudioSet：本项目迁移学习模型使用的预训练声音特征基础。
