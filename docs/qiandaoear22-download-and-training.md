# QiandaoEar22 UUV 数据下载与接入说明

## 下载位置

QiandaoEar22 的公开说明页：

- GitHub: <https://github.com/xiaoyangdu22/QiandaoEar22>
- 论文页: <https://arxiv.org/abs/2406.04353>
- OneDrive 数据链接: <https://mailsucasaccn-my.sharepoint.com/:f:/g/personal/duxiaoyang22_mails_ucas_ac_cn/EomiGNu7mO5FmUke62y6Q7IBIP64kpJrJMJOZp_c-qkFAA?e=x8gxuL>
- IEEE DataPort: <https://ieee-dataport.org/documents/qiandaoear22>

GitHub 仓库中的 `README.md` 提供完整数据的 OneDrive 链接。该仓库本身主要是说明和占位文件，真实音频数据不在 GitHub 直接托管。当前 OneDrive 链接需要浏览器登录 Microsoft 账号后下载；如果学校网络或账号无法访问，可以尝试论文页面关联的 IEEE DataPort 入口。

推荐下载顺序：

1. 先打开 OneDrive 数据链接，使用 Microsoft 账号登录后下载完整文件夹。
2. 如果 OneDrive 无法访问，再打开 IEEE DataPort 页面搜索或下载 QiandaoEar22。
3. 下载完成后将压缩包解压到 `data/raw/qiandaoear22/`。

## 本项目采用的数据边界

本项目把 QiandaoEar22 的 `UUV` 类作为“潜航器/UUV”类别接入，标签为：

```text
datasets/Qiandao_UUV/
```

注意：`UUV` 是无人水下航行器/潜航器，不等同于真实军用潜艇。报告中建议表述为“潜航器/UUV 声音识别”，不要写成“真实军用潜艇识别”。

脚本还支持以下类别：

| 原始目录名 | 本项目标签 | 目标大类 |
| --- | --- | --- |
| `UUV` | `Qiandao_UUV` | 潜艇目标 |
| `SpeedBoat` | `Qiandao_SpeedBoat` | 船只目标 |
| `KaiYuan` | `Qiandao_KaiYuan` | 船只目标 |
| `noise_target` / `noise` / `background` | `Qiandao_Noise` | 背景噪声 |

## 下载后放置路径

手动下载并解压后，建议把完整目录放到：

```text
data/raw/qiandaoear22/
```

只要解压后的目录层级中包含 `UUV`、`SpeedBoat`、`KaiYuan` 或 `noise_target` 这些目录名，准备脚本就能递归识别 `.wav` 文件。

## 接入命令

只查看可识别的 WAV 数量：

```powershell
D:\anaconda3\envs\orca_detector\python.exe scripts\prepare_qiandaoear22.py --raw-root data\raw\qiandaoear22 --list-only
```

只接入 UUV 潜航器类别：

```powershell
D:\anaconda3\envs\orca_detector\python.exe scripts\prepare_qiandaoear22.py --raw-root data\raw\qiandaoear22 --output-root datasets --include-label Qiandao_UUV
```

接入 QiandaoEar22 中脚本支持的全部类别：

```powershell
D:\anaconda3\envs\orca_detector\python.exe scripts\prepare_qiandaoear22.py --raw-root data\raw\qiandaoear22 --output-root datasets
```

## 重新训练

接入数据后重新生成特征：

```powershell
D:\anaconda3\envs\orca_detector\python.exe orca_detector\orca.py features --overwrite
```

先跑轻量基线：

```powershell
D:\anaconda3\envs\orca_detector\python.exe orca_detector\orca.py train --model-name logreg
D:\anaconda3\envs\orca_detector\python.exe orca_detector\orca.py infer --model-name logreg
```

再跑 VGGish：

```powershell
D:\anaconda3\envs\orca_detector\python.exe orca_detector\orca.py train --model-name vggish
D:\anaconda3\envs\orca_detector\python.exe orca_detector\orca.py infer --model-name vggish
```
