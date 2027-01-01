# 中文粗筛模型训练与实测复现

本目录用 32×32 单字墨量图训练 3500 类残差 CNN，导出 ONNX 供 `--cjk-onnx` 粗筛与单帧中文联合解码。训练脚本与推理代码共用字表和裁剪约定。虚拟环境、权重与评测图放在仓库之外。下表列出脚本默认路径，v7 实验用显式路径另存。

## 目录与默认路径

以下命令均在仓库根目录的 PowerShell 中执行。`..` 表示仓库的上级目录，实验目录与仓库并列。脚本按自身位置推导默认目录，不依赖仓库名称或盘符。

| 用途 | 相对于仓库根目录的路径 |
|---|---|
| [训练脚本](./train.py) 默认输出 | `../unmosaic-lab/v6/run` |
| [评测脚本](./evaluate.py) 默认输入 | `../unmosaic-lab/v6/eval` |
| 默认评测模型 | `../unmosaic-lab/v6/run/cjk.onnx` |
| [v7 实验](#v7-实验记录) 指定的输出目录 | `../unmosaic-lab/v7` |

用 `--run-dir` 指定训练输出目录。评测时可用 `--eval-root` 和 `--model` 指定数据目录和模型，也可分别设置 `UNMOSAIC_EVAL_ROOT` 和 `UNMOSAIC_MODEL`。仓库不含预训练权重和评测图。

## 环境与依赖

以下示例使用 `uv` 在仓库外创建训练环境。`$py` 指向该环境的解释器。后续命令可在同一 PowerShell 窗口运行，重新打开窗口时只需再次设置 `$py`。

```powershell
$py = "../unmosaic-lab/v6/.venv/Scripts/python.exe"
uv venv --python 3.12 ../unmosaic-lab/v6/.venv
uv pip install --python $py --index-url https://download.pytorch.org/whl/cu126 torch
uv pip install --python $py -r training/requirements.txt
```

`requirements.txt` 包含 torch、numpy、pillow、freetype-py、fonttools、onnx、onnxruntime、pytest。训练环境无需安装本仓库，`train.py` 会把仓库根插入 `sys.path`。仅做推理时可在仓库根目录安装 `python -m pip install -e ".[onnx]"`。

## 字符表与字频来源

字符表由 [`train.py`](./train.py) 的 `build_charset` 生成，取 `unmosaic.lattice._load_top_cjk_chars(4000)` 中前 3500 个汉字并去重。字频来自 `engines/wechat-mosaic/scripts/data/chars.json` 的 `chars` 与 `freq` 两个字段，按频次降序排序。该文件缺失或两字段长度不一致时，回退到 `get_alphabet("common")` 的前若干字。需要先通过 `setup.ps1` 拉取上游引擎，或自行放置该文件。

字符表按顺序写入 `charset.txt`，同时写进 ONNX 的 `charset` 元数据。推理端按元数据还原类别顺序，训练、导出与评测必须使用同一份字符表。换字符表后旧检查点会因校验值不同被拒绝，需换一个 `--run-dir` 或加 `--no-resume`。

## 字体

训练字体来自 [`data.py`](./data.py) 的候选列表，依次尝试仓库 `fonts/` 与系统字体，能覆盖 `国中` 两字即可进入采样池。整份字符表不要求单一字体全覆盖，几种字体合起来覆盖即可，`_build_bank` 只在所有字体都缺同一个字时才会报错。PingFang、vivo、SimSun 不参与训练，只作为评测的留出字体角色。

推理时参与渲染的字体只需覆盖当前筛选出的字集，不必覆盖整表。

## 训练

```powershell
& $py training/train.py --steps 5000 --batch-size 512
```

默认步数 4000、批大小 512，其余默认值含 bf16 混合精度、AdamW、余弦退火、每 200 步存盘、每 1000 步阶段性导出。中断后重跑同一 `--run-dir` 会从 `ckpt_last.pt` 续训，`--no-resume` 强制从头开始，`--export-only` 只对现有检查点重新导出。

产物写入 run 目录。

- `ckpt_last.pt` 最新检查点，含优化器状态与字符表校验值
- `cjk.onnx` 最终模型
- `stage_*.onnx` 阶段性导出
- `charset.txt` 有序字符表
- `metrics.jsonl` 逐步损失与准确率
- `train.log` 完整日志
- `train_summary.json` 步数、吞吐、参数量与导出校验结果

导出流程会跑 onnx checker，再用 onnxruntime 与 torch 参考实现在批 1 和 5 上对比，确认输入输出名为 `images` 与 `logits`，输入为动态批维度的 32×32 单通道，并把 `charset` 与 `schema` 写进元数据。引入外部张量的导出会被拒绝。

采样器每次取一张单字墨量图。默认渲染到 48 像素，裁剪并缩放到 32×32 后打码。使用 `--native-sizes` 时，按指定字号建字库，先在原始尺寸打码，最后抗锯齿缩放到 32×32。裁剪框取 `x = 笔起点`、`y = baseline - 0.86 * size`。块宽按字号的 7% 到 29% 采样，最小 2 像素。75% 的纵向相位对齐到裁剪框上方 0 到 3 像素，其余随机。横向相位在块内均匀分布，另加少量整数像素平移。

逐字随机选择填充方式。块均值、单点采样、逐块等概率二选一各占三成左右，剩余约 6% 保留连续混合。另有增益抖动、噪声和 25% 概率的邻字边缘干扰。推理只需一张图。

## v7 实验记录

v7 把训练分布对齐到单帧合成图的实际生成方式，并新增按原始字号先打码再缩放的采样路径。参数与结果如下。

| 实验 | 命令要点 | 步数 | 用时 | `top1` | `top128` | `line_at128` |
|---|---|---|---|---|---|---|
| v6 run2 | 旧采样 | 5000 | 3.15m | 0.5287 | 0.7831 | 0.5556 |
| v7 同分布 5k | 新采样 | 5000 | 3.38m | 0.5057 | 0.7695 | 0.5072 |
| v7 14k | 新采样 | 14000 | 8.96m | 0.5248 | 0.7886 | 0.5314 |
| v7 微调 | `--init-from` 14k，`--native-sizes 24,28,32,36,40,44 --legacy-share 0.25`，`--lr 4e-4 --warmup 100` | 5500 | 4.16m | 0.5378 | 0.7982 | 0.5507 |

表中指标来自 v6 开发集的 138 行、1,102 个字。每个字按原位、偏移 1 像素和偏移 2 像素各评一次。微调第 2500 步的三种裁剪合计 Top-1 为 53.99%，Top-128 为 79.95%。只看原位时，v6 的 Top-1 和 Top-128 为 54.63% 和 79.22%，该检查点为 58.08% 和 82.12%。偏移 2 像素时，Top-128 从 76.86% 变为 76.32%。这些指标用于选模型，整行解码另行评测。

依次执行主训练和微调即可生成 `run_ft/stage_0002500.onnx`。5,000 步对照训练仅用于比较训练时长，可跳过。`$py` 的设置见 [环境与依赖](#环境与依赖)。

```powershell
$v7 = "../unmosaic-lab/v7"
& $py training/train.py --run-dir "$v7/run" --steps 14000 --batch-size 512 --export-every 1000 --ckpt-every 200 --seed 20270101
& $py training/train.py --run-dir "$v7/run_ft" --steps 5500 --batch-size 512 --export-every 500 --ckpt-every 200 --seed 20270102 --native-sizes "24,28,32,36,40,44" --legacy-share 0.25 --init-from "$v7/run/ckpt_last.pt" --lr 4e-4 --warmup 100 --min-lr-ratio 0.05

# 可选的独立对照实验
& $py training/train.py --run-dir "$v7/run_5k" --steps 5000 --batch-size 512 --export-every 1000 --ckpt-every 200 --seed 20270101
```

`--init-from` 只读取检查点里的权重，不继承优化器状态，学习率与预热按新参数重新设定。检查点现在只记录纯量、字符串和字典，可用 `weights_only=True` 加载；早期检查点在 `args` 里存过 `Path`，加载时会走一个仅放行 `pathlib.WindowsPath` 与 `pathlib.PosixPath` 的允许清单，其他对象仍被拒绝。

## 实测复现

```powershell
& $py training/evaluate.py --freeze

# 任选已训练的模型。下面默认使用 v7 微调检查点，常规训练可改用 ../unmosaic-lab/v6/run/cjk.onnx
$model = $env:UNMOSAIC_MODEL
if (-not $model) { $model = "../unmosaic-lab/v7/run_ft/stage_0002500.onnx" }
& $py training/evaluate.py --measure --model $model
```

`--freeze` 用固定种子生成合成裁剪图，覆盖三档模糊强度、三种填充方式与三个字号，写 `manifest.json` 与 `SHA256SUMS.txt`。再次运行会先校验哈希，输入被改动时需要 `--force` 重建。

冻结输入依赖本地字体，`seen` 角色用仓库 `fonts/` 内的无衬线中文字体并回退 `msyh.ttc`，另需 `PingFangSC-Regular.otf` 以及 `vivoSans-Regular.ttf` 或 `simsun.ttc`。缺字体时会直接报错，可用 `--font-dir` 追加字体目录。

`--measure` 只调用 `unmosaic.cjk_topk.predict_line`，按字体角色、字号、填充、强度与偏移分层，输出 `report.json` 与 `records.jsonl`。评测图由脚本用 Pillow 独立绘制，复用同一渲染契约，不读取训练数据，也不走训练代码路径。

报告同时给出逐字 Top-K 命中率与整行 Top-K 覆盖率。Top-K 是逐字累计命中，整行覆盖随 K 增大而上升，但单字首选仍可能出错，所以整行 Top-K 覆盖不等于首选全对，比较模型时应同时看 `top1` 与 `line_at1`。

## 推理侧接入

v7 使用 14,000 步主训练之后的第 2,500 步微调检查点。该 ONNX 文件约 7.16 MB，SHA-256 为 `329012aff7e2a8060162b373645e0290d58c8a45a721e5827b7e7e83143129fa`。复训时请用新的输出目录。训练种子和评测输入可固定，不同设备与软件版本生成的权重可有差异。

```python
import os
from pathlib import Path
from unmosaic.pipeline import solve

model = Path(os.environ.get("UNMOSAIC_MODEL") or "../unmosaic-lab/v7/run_ft/stage_0002500.onnx")
if not model.is_file():
    raise FileNotFoundError(model)

report = solve(
    [Path("line.png")], lang="zh", mode="stochastic_point",
    block=6, size=32, count=8,
    cjk_onnx=model,
)
```

每字沿一轴覆盖不超过 4 块时跳过 S1 模型粗筛。超过 4 块后逐渐增加模型所占预算，最多一半，保留高频候选。对于非混排单帧中文 `stochastic_point`，联合解码可处理每字至少约 2.5 块的等距整数网格。其他输入按原路径处理。诊断中的 `status` 反映 S1，`joint.status` 反映联合解码。

联合解码先用物理候选与模型 Top-K 在整行共享的局部位置上搜索，再对选定位置全表评分。对每块分别计算所有像素作为采样点的平均似然，以及块均值的似然。两者用固定 72% 与 28% 权重混合，并为异常块留出概率。背景接近零墨量的样本足够时，用其第 84 百分位估计噪声下限。`--noise-std` 可以提供已知噪声标准差。该近似模型并未验证微信内部的打码方式。

默认候选表有 2,000 个汉字和 7 个标点。粗筛拿到模型输出，且模型的 3,500 个类别均在本地训练候选池内时，联合阶段会并入模型字表，保留标点。显式传入 `top_n_chars` 时保留指定范围。模型按精调后的字框重算 logits，单个字位最多增加 3.5 的排序代价。候选物理门限、对数似然与纯物理首选独立计算。原始 GMM 粗排记录在 `joint.coarse_text` 和 `joint.coarse_nll`，不宜与换用随机块模型后的似然直接比较。冲突标注见 `raw_engine_meta.cjk_onnx.conflicts`。

有关命令行参数和输出字段，见 [项目说明](../README.md)。

## v7 单帧联合解码评测

独立测试集包含 162 条不同的合成中文短句，共 1,573 字。每条只有一张打码图。使用微软雅黑、苹方和 vivo Sans，后两种字体未参与训练。每种字体与 24、32、44 像素三个字号、三种填充方式和三档强度交叉组合，每个组合两行。测试给定打码区域、字体、字号、字数和块宽。均值填充用 `mean_srgb`，随机点和逐块混合用 `stochastic_point`。未使用真实微信截图。

| 解码器 | 字形模型 | 首选字正确 | 整行全对 | 未遮盖正确字 | 未遮盖错字 |
|---|---|---:|---:|---:|---:|
| v6 | v6 | 818 | 58 | 786 | 123 |
| v6 | v7 | 819 | 58 | 788 | 140 |
| v7 | v6 | 1,414 | 124 | 1,167 | 5 |
| v7 | v7 | 1,419 | 123 | 1,221 | 5 |

完整方案的首选字正确率从 52.00% 提高到 90.21%。按行配对重采样 4,000 次，增幅的 95% 区间为 31.68 到 45.07 个百分点。固定 v7 解码器后，换用新权重多答对 5 字，少 1 行全对，未遮盖正确字增加 54。单看新权重的首选增幅，95% 区间为 −0.77 到 +1.56 个百分点。当前证据支持优先改进随机块似然和对齐。

| 填充方式 | v6 首选字正确率 | v7 首选字正确率 | v7 重度样本 | v7 重度未遮盖正确字 / 未遮盖总数 |
|---|---:|---:|---:|---:|
| 均值 | 97.74% | 97.74% | 173/175 | 158/158 |
| 随机点 | 34.56% | 78.76% | 58/162 | 11/13 |
| 逐块混合 | 22.90% | 93.89% | 148/176 | 84/84 |

另取 27 行做两轮串行计时，第二轮反转新旧顺序。单行平均耗时从 757 毫秒降到 703 毫秒，中位数从 539 毫秒升到 651 毫秒。在这 27 行上移除字数提示，正确字从 231/272 降至 220/272，23 行估对长度，4 行各多输出一个字。额外字未计入按位置正确率。此结果只用于考察字数提示的影响。
