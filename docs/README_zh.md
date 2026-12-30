# TrajBound 中文使用指南

本项目依据论文 v56 的第 III 节、算法 1 和第 IV-A 节实现。完整模型有 **1,125,762 个可训练参数**，按百万计保留两位小数为 **1.13 M**。输入为同一序列中连续五帧 RA、RD、AD 图，预测第 5 帧的 RA 和 RD 语义分割结果。

[工程首页](../README.md) · [数据格式](DATA.md) · [公式与代码对应关系](METHOD.md) · [复核记录](VERIFICATION.md)

## 1. 先检查工程

建议使用独立的 Python 3.12 环境，先按照 [PyTorch 安装页面](https://pytorch.org/get-started/locally/) 选择适合本机的版本。进入解压后的 TrajBound 根目录，运行以下命令。

~~~bash
python -m pip install -e .
python -m trajbound params
python -m unittest discover -s tests -v
~~~

`params` 逐模块统计可训练参数。单元测试检查参数量、轨迹响应边界、语义传输公式、损失函数及数据接口。

## 2. 准备数据

请先取得 [CARRADA](https://github.com/valeoai/carrada_dataset) 三视图数据与密集标注。第二套实验还需要 [CARRADA-RAC](https://github.com/zlw9161/CARRADA-RAC) 的校准标注。两个协议分别训练和选模。

把下表中的 SEQ 换为序列名。示例帧号 000004 为当前帧，历史帧来自同一序列。三个视图均保留原始方向。具体结构见 [DATA.md](DATA.md)。

| 相对 Carrada 根目录的路径 | 内容 |
| --- | --- |
| data_seq_ref.json | 以序列为单位的训练、验证和测试划分 |
| SEQ/adc_ts_SEQ.txt | 按帧号索引的 ADC 时间戳，每行一个整数，单位为纳秒 |
| SEQ/range_angle_processed/000004.npy | RA，256 × 256 |
| SEQ/range_doppler_processed/000004.npy | RD，256 × 64 |
| SEQ/angle_doppler_processed/000004.npy | AD，256 × 64 |
| SEQ/annotations/dense/000004/ | 原始协议的 range_angle.npy 与 range_doppler.npy |
| SEQ/new_annotations/dense/000004/ | 校准协议的同名标签文件 |

若文件名和时间戳行号没有直接对应关系，可提供 SEQ/adc_times.csv，表头为 frame,seconds，逐帧填写真实时间，单位为秒。该文件优先于纳秒文件。若需要自己指定序列划分，可提供 splits.json，结构见 DATA.md。请按实验记录确认训练、验证和测试序列，避免跨集合复用序列。

类别依次为 0 背景、1 行人、2 骑行者、3 汽车。标签支持类别索引或四通道二值图。索引 -1、255 以及多通道冲突和无标签位置均忽略。仅对共同距离域内的有效像素计算最小间隔损失。其他有效像素仍参与分割监督。

## 3. 复现训练

以下命令按 Linux 或 Bash 编写。Windows PowerShell 用户可将 $DATA 直接替换为带引号的数据路径。先检查 CUDA 环境和数据，确认没有大量无效时间戳。

~~~bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
DATA=/path/to/Carrada
python -m trajbound check-data --data "$DATA" --config configs/carrada.json
python -m trajbound train --data "$DATA" --config configs/carrada.json --device cuda:0 --run runs/carrada --workers 0
python -m trajbound evaluate --data "$DATA" --checkpoint runs/carrada/best.pt --device cuda:0 --report runs/carrada/test.json
~~~

第二套标注单独训练。

~~~bash
python -m trajbound check-data --data "$DATA" --config configs/carrada-rac.json
python -m trajbound train --data "$DATA" --config configs/carrada-rac.json --device cuda:0 --run runs/rac --workers 0
python -m trajbound evaluate --data "$DATA" --checkpoint runs/rac/best.pt --device cuda:0 --report runs/rac/test.json
~~~

示例采用单进程加载（--workers 0）。确认本机支持进程间通信后，可按 CPU 和磁盘性能增加加载进程数。

两份配置均使用单卡 FP32、Adam、300 轮、初始学习率 0.0001，每 20 轮乘 0.9。每次前向处理一个窗口，每 6 个窗口平均梯度并更新。显存紧张时可以将配置中 block 从 8 降到 4，减少同时处理的距离行数。不要改动帧数与三分支的通道配置。

运行目录包含 config.json、history.jsonl、last.pt 和 best.pt。best.pt 按验证集两视图 mIoU 的平均值选择。训练中断时可以从已完成的轮次继续。

~~~bash
python -m trajbound train --data "$DATA" --run runs/carrada --resume --device cuda:0
~~~

## 4. 单窗口推理与边界检查

~~~bash
python -m trajbound export --data "$DATA" --split test --index 0 --output runs/window.npz
python -m trajbound predict --checkpoint runs/carrada/best.pt --input runs/window.npz --output runs/pred.npz --device cuda:0
python -m trajbound bounds --input runs/window.npz --cell 55 139 23 --output runs/intervals.npz
~~~

命令中的 55、139、23 依次表示配准后的距离行、方位列和多普勒列。bounds 按式（8）检查区间包含关系，输出固定距离、共享轨迹和逐帧独立轨迹的边界。其全网格平均宽度与表 II 使用的实例帧加权统计口径不同。

~~~python
import numpy as np

with np.load("runs/pred.npz") as p:
    print(p["ra_class"].shape, p["rd_class"].shape)
    print(p["ra_prob"].shape, p["rd_prob"].shape)
    print(p["ra_accept"].sum(), p["rd_accept"].sum())
~~~

accept 表示通过稳定性判据的像素。通过判据后类别可能保持不变，因此评估分别统计接受率和标签变化率。

## 5. 消融与速度

- 表 III 可用 train 的 --variant 选取组件，使用 --no-margin 关闭最小间隔损失。每个模型使用独立的运行目录。
- 表 IV 可在同一完整模型检查点用 evaluate 的 --rule local、direct、nominal、shared，或 --variant fixed_range、independent 切换。原文未给出 Matched 的具体选点规则，本工程没有自行假设。
- 表 V 可在 evaluate 中加入 --instances 指向对应协议的逐帧实例 JSON。用 --variant static、reversed、center、full 分别统计。分组结果中的 local_iou_pct 按 RA、RD 两视图输出。
- 测量表 VI 的推理时延与显存占用时，使用第 4 节导出的五帧窗口和训练所得的检查点。计时从输入和模型加载完成后开始，包含归一化和模型前向计算，排除文件读写。

~~~bash
python -m trajbound benchmark --input runs/window.npz --checkpoint runs/carrada/best.pt --device cuda:0 --warmup 20 --repeats 100
~~~

## 6. 发布说明

仓库包含算法实现和测试。数据集、实验训练权重、其他论文的对比网络及其成绩不随包发布。请按原始实验记录核对数据版本、预处理文件、序列划分、随机种子及掩码处理。论文没有唯一指定的工程细节列在 METHOD.md。公开发布前由作者确定代码许可证、正式引用信息和权重发布权限。
