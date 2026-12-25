# 碎纸片拼接复原

三个任务共用一个 Python 环境和算法包 `shredrestore`。每个任务单独配置、运行、保存实验结果。需求见 [项目说明](项目说明.md)，方法选择见 [初步技术选型与复原方案](初步技术选型与复原方案.md)。

## 从项目根目录运行

本工作区已配置 `.venv`。在新的 Windows 工作区首次运行时，先用 Python 3.11 或以上版本创建环境并安装共享包。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
```

运行三个任务。也可在末尾加 `--attachment 3` 等参数，只处理该任务中的一个附件。

```powershell
.\.venv\Scripts\python.exe -m work.task1_strip.main
.\.venv\Scripts\python.exe -m work.task2_grid.main
.\.venv\Scripts\python.exe -m work.task3_duplex.main
```

| 任务 | 输入 | 默认输出 | 当前实现 |
|---|---|---|---|
| 纵切 | 附件 1、2 | `outputs/task1/` | 互为唯一最佳邻居的边构成完整单链时，给出纸条候选顺序 |
| 单面网格 | 附件 3、4 | `outputs/task2/` | 左右、上下候选接缝，以及没有任何匹配的碎片 |
| 双面网格 | 附件 5 | `outputs/task3/` | 校验 a/b 配对，筛出左右翻页假设下得到背面支持的接缝 |

每个附件写一份 `attachmentN.json`，包含本次配置、图像数、分方向候选数、候选编号对和任务结果。再次运行会更新同名报告。保留对照实验时指定新输出目录，例如

```powershell
.\.venv\Scripts\python.exe -m work.task2_grid.main --attachment 3 --output-dir outputs/task2/trial01
```

用 `--data-dir` 指定包含各 `attachmentN` 文件夹的数据根目录。用 `--config` 指向一份完整 YAML 配置。默认配置与各任务的 `main.py` 同目录。

## 训练与测试

基础流程使用 NumPy、Pillow 和 PyYAML。训练与交叉注意力自检需要 `ml` 可选依赖。Windows 下该依赖组也提供虚拟环境内的 VC++ 运行库。当前工作区已安装该组。

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[ml]"
.\.venv\Scripts\python.exe -m training.train --smoke-test
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

训练自检用随机张量模拟一张 3 × 4 网格页面，执行一次水平和垂直方向的对比学习更新，不读取真实附件，不写权重。测试包括五组实际附件回归，用临时目录保存结果。未安装 PyTorch 时自动跳过模型测试。

OpenCV 和 OR-Tools 分别预留为 `vision` 和 `optimization` 可选依赖，基础流程无需安装它们。

## 开发边界

- `src/shredrestore/` 提供共享模块，使用可编辑安装后修改立即生效。模块分工见 [架构说明](docs/architecture.md)。
- `work/` 下的每个任务含 `main.py`、`config.yaml`、`solver.py` 和 `experiments/`。任务专属逻辑写在自己的求解器，两个任务需要的代码提取到共享包。
- `training/` 用于样本切分与训练，`checkpoints/` 保存后续训练权重，`outputs/` 存放运行报告。权重、报告和虚拟环境由 Git 忽略。
- `data/` 存放原始附件，任务按只读方式加载。训练、验证与测试按源文档隔离。

**当前阶段为项目骨架和可运行基线。** 候选数量不能代表准确率。二维全局排布、双面联合选面、整页渲染及训练后模型接入仍待实现。
