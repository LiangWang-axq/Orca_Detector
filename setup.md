# 本地环境配置指南

本文面向 Windows/Conda 本地运行，目标是把“水下目标声音分类识别系统”的命令行和 Web 控制台跑起来。下面命令以当前已验证环境 `D:\anaconda3\envs\orca_detector` 为例。命令行 CLI 可以使用其他 Python 路径；但 Web 训练、特征提取、评估流程当前还依赖这个验证环境路径，细节见第 6 节。

## 1. 进入项目目录

```powershell
cd <项目目录>
```

不要依赖旧的云服务器或 Docker 部署说明；当前本地迁移版本主要通过 Conda 环境、命令行脚本和 Flask Web 应用运行。

## 2. Conda 环境

已验证环境示例：

```powershell
D:\anaconda3\envs\orca_detector\python.exe --version
D:\anaconda3\envs\orca_detector\python.exe orca_detector\orca.py --help
```

首选做法是复用 `D:\anaconda3\envs\orca_detector`。如果环境已经注册到 Conda，也可以使用：

```powershell
conda activate orca_detector
python orca_detector\orca.py --help
```

仓库提供了两个 Windows 辅助脚本：

```powershell
.\activate_env.bat
.\run.bat orca_detector\orca.py --help
```

`activate_env.bat` 会设置 `CONDA_ENV_PATH`、`PATH` 和 `CUDA_PATH`；`run.bat` 会用 `D:\anaconda3\envs\orca_detector\python.exe` 执行后续参数。

## 3. 依赖安装

当前仓库状态：

- `orca_detector/requirements.pip`：legacy/旧版依赖参考，包含早期固定版本。
- `environment.yml`：文件存在但为空，不能直接创建完整环境。
- 根目录没有独立的 `requirements.txt`。

当前已验证本地环境是 Python 3.10 搭配 TensorFlow/Keras 2.10 系列；而 `orca_detector/requirements.pip` 中仍有 `Keras==2.2.4`、`numpy==1.16.3`、`tensorflow-gpu==1.13.1` 等早期依赖固定版本。不要把它直接当作 Python 3.10 环境的一键安装文件，否则可能安装失败，或把可用环境降级到不兼容状态。

如果已有验证环境可用，优先复用它。若必须从零新建环境，请按本机 Python、TensorFlow、CUDA 和 GPU/CPU 需求选择互相兼容的版本，再参考 `orca_detector/requirements.pip` 中的功能性依赖名称补齐包；旧版固定版本需要逐项判断，不建议盲目照装。

## 4. VGGish 与模型资源

VGGish 相关预训练权重位于：

```text
vggish_weights/
```

训练和推理会读取或写入：

```text
results/
results/vggish/weights.best.hdf5
results/label_encoder_latest.p
results/label_encoder_latest.csv
```

如果运行预测时提示权重或标签编码器不存在，请先完成训练，或确认 `results/` 中已有可用的模型产物。

## 5. 命令行启动

查看数据标签和目标大类：

```powershell
D:\anaconda3\envs\orca_detector\python.exe show_labels.py
```

如果需要从已下载的 DS3500 原始数据重新生成船只/背景噪声标签目录：

```powershell
D:\anaconda3\envs\orca_detector\python.exe scripts\prepare_ds3500.py --raw-root data\raw\ds3500\extracted\DS3500 --output-root datasets
```

只查看 DS3500 可识别文件数量、不复制文件：

```powershell
D:\anaconda3\envs\orca_detector\python.exe scripts\prepare_ds3500.py --raw-root data\raw\ds3500\extracted\DS3500 --list-only
```

如果需要接入 QiandaoEar22 的 UUV 潜航器数据，先从 GitHub README 提供的 OneDrive 链接或论文关联的 IEEE DataPort 下载完整数据，解压到：

```text
data/raw/qiandaoear22/
```

然后只整理 UUV 类：

```powershell
D:\anaconda3\envs\orca_detector\python.exe scripts\prepare_qiandaoear22.py --raw-root data\raw\qiandaoear22 --output-root datasets --include-label Qiandao_UUV
```

下载地址和数据边界说明见：

```text
docs/qiandaoear22-download-and-training.md
```

提取特征：

```powershell
D:\anaconda3\envs\orca_detector\python.exe orca_detector\orca.py features
```

训练 VGGish 模型：

```powershell
D:\anaconda3\envs\orca_detector\python.exe orca_detector\orca.py train --model-name vggish
```

训练逻辑回归模型：

```powershell
D:\anaconda3\envs\orca_detector\python.exe orca_detector\orca.py train --model-name logreg
```

运行测试集推理/评估：

```powershell
D:\anaconda3\envs\orca_detector\python.exe orca_detector\orca.py infer --model-name vggish
```

预测单个 wav 文件：

```powershell
D:\anaconda3\envs\orca_detector\python.exe orca_detector\orca.py predict-file --audio-path "C:\path\to\audio.wav" --model-name vggish --top-k 3
```

## 6. Web 控制台启动

Flask 应用入口是 `web_app.py`，默认端口是 `5000`。

```powershell
$env:CONDA_ENV_PATH = "D:\anaconda3\envs\orca_detector"
D:\anaconda3\envs\orca_detector\python.exe web_app.py
```

实践提醒：`web_app.py` 的特征提取、训练和推理接口会启动子进程，当前代码里的子进程 `PATH` 仍硬编码了 `D:\anaconda3\envs\orca_detector\Library\bin`。因此 Web 页面上的“特征提取 / 训练 / 评估”流程目前默认假定使用这个验证环境路径。若环境安装在其他位置，单独的 CLI 命令仍可用显式 Python 路径运行；Web 流程则需要先调整代码中的硬编码路径、批处理配置或启动环境变量策略。

浏览器访问：

```text
http://127.0.0.1:5000
```

页面包含数据概览、特征状态、模型列表、训练、推理评估、最新结果和单文件上传预测。上传预测的临时文件会保存到 `results/uploads/`。

## 7. 常见问题

### TensorFlow CUDA 动态库警告

如果看到类似下面的日志：

```text
Could not load dynamic library 'cudart64_110.dll'
Ignore above cudart dlerror if you do not have a GPU set up on your machine.
```

这通常不是阻塞错误。没有 GPU 或 CUDA 动态库不完整时，TensorFlow 可能回退到 CPU；只要命令继续运行并输出帮助、训练或预测结果，就可以先忽略。

### 测试运行器

当前项目内置测试可直接用标准库 `unittest` 运行：

```powershell
D:\anaconda3\envs\orca_detector\python.exe -m unittest discover -s tests -p "test*.py"
```

当前验证环境未安装 `pytest`。如果想使用 `pytest tests` 作为额外测试运行器，再安装：

```powershell
D:\anaconda3\envs\orca_detector\python.exe -m pip install pytest
```

### 中文显示乱码

如果 PowerShell 读取中文 Markdown 或脚本输出时出现乱码，可以优先用：

```powershell
rg -n "水下目标声音分类识别系统" README.md setup.md
Get-Content -Encoding UTF8 README.md
```

必要时在终端执行：

```powershell
chcp 65001
```

### Web 预测接口字段

当前 Flask 实现的上传接口是：

```text
POST /api/predict-file
```

表单字段为：

- `audio_file`
- `model_name`
- `top_k`

上传文件大小上限为 32MB，超过后接口会返回 413。

示例：

```powershell
curl.exe -X POST http://127.0.0.1:5000/api/predict-file `
  -F "audio_file=@C:\path\to\audio.wav" `
  -F "model_name=vggish" `
  -F "top_k=3"
```

### DS3500 船只数据和潜艇数据的边界

当前已接入的 DS3500 数据可用于船只目标与背景噪声分类实验，其中 `DS3500_A` 至 `DS3500_D` 按船只目标展示，`DS3500_E` 按背景噪声展示。它不能证明系统已经具备真实潜艇识别能力；后续接入潜艇、UUV 或水下设备数据后，需要重新运行特征提取、训练和评估。

### 标签元数据没有生效

确认 `config/target_labels.json` 格式正确，并运行：

```powershell
D:\anaconda3\envs\orca_detector\python.exe show_labels.py
```

未在 `classes` 中显式配置的标签会使用默认 `fish` 类型显示。新增目标类别后，需要重新提取特征、训练并评估模型，预测结果才会反映新的训练类别。
