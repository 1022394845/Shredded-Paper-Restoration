# 碎纸片拼接复原

将五组共 874 张灰度碎片拼成 6 张 1368 × 1980 像素的页面。程序按片号记录位置，保留原始像素，并对存在分歧的接缝生成带编号的复核图。

[项目说明](项目说明.md) · [技术选型与复原方案](技术选型与复原方案.md) · [验证报告](docs/验证报告.md)

## 查看结果

打开 [复原记录](outputs/release/复原记录.md) 可按附件查看复原图、编号图、位置表和报告。[复原结果压缩包](outputs/release/复原结果.zip) 包含六面图像及完整的复核材料。源码环境首次运行后会生成这些文件。

| 任务 | 输入 | 结果目录 | 主要文件 |
|---|---|---|---|
| 纵切纸条 | 附件 1 中文、附件 2 英文 | `outputs/release/task1/` | `attachment1.png`、`attachment2.png` |
| 单面网格 | 附件 3 中文、附件 4 英文 | `outputs/release/task2/` | `attachment3.png`、`attachment4.png` |
| 双面网格 | 附件 5 英文 | `outputs/release/task3/` | `attachment5_A.png`、`attachment5_B.png`、`attachment5_pairs.csv` |

## 运行项目

在项目根目录使用 Python 3.11 或更高版本。首次配置 Windows PowerShell 环境时执行以下命令。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[ml]"
```

运行全部任务并校验模型权重。项目已包含 `checkpoints/review.pt`，直接推理无需训练字体。

```powershell
.\.venv\Scripts\python.exe -m work.restore --review required
```

单独运行任务时，可指定该任务配置中的一个附件。单任务入口更新对应目录的文件。需要刷新汇总和压缩包时，运行统一入口。

```powershell
.\.venv\Scripts\python.exe -m work.task1_strip.main --attachment 1
.\.venv\Scripts\python.exe -m work.task2_grid.main --attachment 4
.\.venv\Scripts\python.exe -m work.task3_duplex.main
```

| 参数 | 作用 |
|---|---|
| `--review auto` | 默认按需复核，缺少 PyTorch 或权重时保留常规求解结果并记录状态 |
| `--review required` | 要求依赖和权重可用。满足互选条件的接缝仍可跳过网络 |
| `--review off` | 关闭学习复核与双面学习重试。仅使用此模式可安装 `pip install -e .` |
| `--data-dir` | 输入根目录，默认 `data/`，按 `attachment1` 至 `attachment5` 分组 |
| `--output-dir` | 统一入口指定交付根目录，单任务入口指定该任务的文件目录 |
| `--checkpoint` | 指定本地模型权重 |
| `--config`、`--attachment` | 单任务入口的 YAML 配置文件与附件编号 |

## 项目结构

| 路径 | 职责 |
|---|---|
| `data/` | 只读 BMP。每组从 `000` 开始编号，双面使用 `000a.bmp`、`000b.bmp` 等配对文件 |
| `work/restore.py` | 依次调度三个任务，校验导出清单并生成复原记录与 ZIP |
| `work/task1_strip/`、`work/task2_grid/`、`work/task3_duplex/` | 每个任务由 `config.yaml`、`main.py`、`solver.py` 和 `export.py` 组织 |
| `src/shredrestore/` | 输入校验、候选匹配、组合优化、模型推理、复核与通用导出 |
| `training/` | `synthetic.py` 生成字行与页面，`train_review.py` 训练模型，`benchmark.py` 运行独立验证 |
| `checkpoints/` | 推理与验证共用的 `review.pt` |
| `tests/` | 模块测试、附件回归、重编号与换面检查，参考矩阵仅在测试时读取 |
| `outputs/release/` | 五组附件的复原材料与归档 |
| `outputs/research/` | 合成整页与局部接缝验证数据 |
| `docs/` | 验证口径、实测指标和适用边界 |

## 测试、训练与验证

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m training.train_review
.\.venv\Scripts\python.exe -m training.benchmark
```

训练命令会写入默认检查点。需要单独保存时，在训练和验证命令中传入相同的 `--checkpoint` 路径。训练默认使用宋体和 Times New Roman，可通过 `--chinese-font` 与 `--english-font` 指定字体文件。

完整验证使用黑体、Arial、楷体、Georgia、微软雅黑和 Tahoma。运行 `python -m training.benchmark --split test --output outputs/research/test.json` 可单独验证测试组。字体版本和运行环境会影响结果。
