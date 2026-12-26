# 模块分工与扩展方式

## 从输入到结果

三个任务均由各自的 `main.py` 调用 `shredrestore.runner.run`。运行器依次读取配置、加载图片、生成候选、调用任务求解器、调用可选导出函数并写 JSON。任务之间无直接导入。

| 共享模块 | 当前职责 | 后续扩展位置 |
|---|---|---|
| `preprocessing` | 按网格大小、单双面检查文件集合，校验 BMP 尺寸，返回灰度数组 | 倾斜校正、噪声处理 |
| `features` | 按阈值将四条边转为位序列 | 墨迹投影、梯度、留白 |
| `matching` | 汉明距离、互选候选、灰度及梯度接缝、投影距离与行距估计 | 受损边缘特征 |
| `models` | 四向 CNN 编码器、对称 InfoNCE、交叉注意力评分头 | 对接冻结视觉主干和训练权重 |
| `optimization` | 单链校验、带位置代价的 Held–Karp、网格指派、双面行序与朝向优化 | 缺片约束 |
| `evaluation` | 按方向统计候选数 | 基于真值的邻接召回率和位置准确率 |
| `utils` | JSON 报告、网格原图与编号图、逐片像素回验 | 人工干预日志 |

## 接口约定

- 配置使用 `rows`、`columns` 表示实体网格，`width`、`height` 表示单张面图尺寸。灰度小于 `ink_threshold` 的像素为墨迹。
- `tiles` 的键为三位实体编号，可附加 a/b，值为形状 `[height, width]` 的灰度数组。编号保留前导零。同一实体的两面禁止互相匹配。
- `Matcher.predict(first, second, direction)` 输入面图编号，方向使用 `right` 或 `down`，分数越高越好。初始基线用负汉明距离，保留双方互为唯一最佳且两边均有墨迹的接缝。
- `solve(tiles, pairs, config)` 接收面图字典、有向候选和配置，返回可写入 JSON 的字典。每对中的第二片位于第一片右侧或下方。任务一还利用全部面图计算完整的有向代价矩阵，保留非互选邻居。
- `export(report_path, tiles, result)` 可选。任务一通过此函数保存并回读 PNG，写编号图和顺序表，返回文件清单与校验结果。详见 [任务一](task1.md)。
- 任务二的 `result["order"]` 是二维编号列表。主流程用 SciPy 求解线性指派，深度学习实验单独复核行内接缝，见 [任务二](task2.md)。
- 任务三的 `result["order"]` 分别用 `A` 和 `B` 保存两面的可读编号矩阵。左右翻页时水平接缝反序，垂直接缝同序。面图在排序后的数组内成对相邻，索引 `i ^ 1` 为同一实体另一面。详见 [任务三](task3.md)。

## 如何新增实验

1. 在对应工作区的 `experiments/` 中复制该任务的 `config.yaml`，保留默认配置用于回归测试。
2. 分别传入 `--config` 和 `--output-dir`，将实验参数与结果一一对应。
3. 在 `tests/` 为新增规则补充小样本测试，运行全套测试检查其他任务。
4. 训练样本由 `training/generate_synthetic.py` 切分，`dataset.py` 提取相邻边带，`losses.py` 组合方向编码器和损失。`training/text_lines.py` 为三个任务提供合成文字行，`training/grid_attention.py` 为任务二、三提供共用的卷积与交叉注意力训练模块。
