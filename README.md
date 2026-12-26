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
| 纵切 | 附件 1、2 | `outputs/task1/` | 全局最优排序、无损复原、接缝编号图、CSV 和逐像素校验 |
| 单面网格 | 附件 3、4 | `outputs/task2/` | 横链指派、行距估计、二维排序、无损复原、编号图和矩阵 |
| 双面网格 | 附件 5 | `outputs/task3/` | 实体配对、行序与选面联合优化、两面无损复原及坐标对照表 |

每个附件写一份 `attachmentN.json`，包含本次配置、图像数、分方向候选数、候选编号对和任务结果。再次运行会更新同名报告。保留对照实验时指定新输出目录，例如

```powershell
.\.venv\Scripts\python.exe -m work.task2_grid.main --attachment 3 --output-dir outputs/task2/trial01
```

用 `--data-dir` 指定包含各 `attachmentN` 文件夹的数据根目录。用 `--config` 指向一份完整 YAML 配置。默认配置与各任务的 `main.py` 同目录。

## 任务一复原结果

运行任务一后，打开 `outputs/task1/attachment1.png` 和 `attachment2.png` 查看中英文复原图。带 `_seams` 的图标明纸条编号，`_order.csv` 给出每条的位置。求解器使用全部有向接缝，保留最优和次优代价。详见 [数学模型、复原顺序和核验结果](docs/task1.md)。

安装下方的学习依赖后，可执行 `python -m work.task1_strip.experiments.verify_cnn`（使用项目虚拟环境）。该步骤用合成排版样本训练 CNN，独立复核两页右邻排名，写入 `cnn_check.json`。运行前请先复原两个附件。

## 任务二复原结果

执行 `python -m work.task2_grid.main` 后，打开 `outputs/task2/attachment3.png` 和 `attachment4.png`。同目录中的 `_grid.png` 逐片标注编号，`_order.csv` 保存 11 × 19 编号矩阵。

安装学习依赖后可运行 `python -m work.task2_grid.experiments.verify_attention` 复核右邻排名。另可在完成任务一后运行 `python -m work.task2_grid.experiments.validate`，复测已知位置的切片并检查重新编号后的结果。详见 [任务二模型与结果](docs/task2.md)。

## 任务三复原结果

执行 `python -m work.task3_duplex.main` 后，打开 `outputs/task3/attachment5_A.png` 和 `attachment5_B.png`。两面按正常阅读方向显示。A、B 表示整页的两面，文件后缀 a、b 仅区分同一片的两个扫描面。用 `attachment5_pairs.csv` 可按编号查找两面的坐标。

运行 `python -m work.task3_duplex.experiments.verify_attention` 可对所有跨实体横向候选进行神经网络评分并重新拼接。运行 `python -m work.task3_duplex.experiments.validate` 可检查随机重编号、后缀交换和双面重切，需先生成任务一、二的英文复原页。详见 [任务三模型与结果](docs/task3.md)。

## 训练与测试

基础流程使用 NumPy、SciPy、Pillow 和 PyYAML。训练与交叉注意力自检需要 `ml` 可选依赖。Windows 下该依赖组也提供虚拟环境内的 VC++ 运行库。当前工作区已安装该组。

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

三个任务均已实现整页复原。原附件不含标准位置矩阵，实验中的像素回验、稳定性与模型一致率分别报告。
