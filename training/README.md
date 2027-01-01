# 中文粗筛模型训练与实测复现

本目录训练一个单字 32×32 墨量图的 3500 类残差 CNN，导出 ONNX 供 `--cjk-onnx` 在 S1 阶段粗筛候选字。模型、权重与评测图都放在仓库之外，默认落在与仓库同在 D 盘的 `unmosaic-lab/v6` 目录。

## 目录与默认路径

| 用途 | 默认路径 |
|---|---|
| 仓库根 | `D:/unmosaic` |
| 实验根 | `D:/unmosaic-lab/v6` |
| 训练输出 | `D:/unmosaic-lab/v6/run` |
| 评测输入 | `D:/unmosaic-lab/v6/eval` |
| 评测模型 | `D:/unmosaic-lab/v6/run/cjk.onnx` |

[`train.py`](./train.py) 的 `--run-dir` 默认为 `REPO_ROOT.parent / "unmosaic-lab" / "v6" / "run"`，与 [`evaluate.py`](./evaluate.py) 的 `LAB_ROOT` 保持一致。两份默认值都可用 `--run-dir`、`--eval-root`、`--model` 覆盖，也可用环境变量 `UNMOSAIC_EVAL_ROOT`、`UNMOSAIC_MODEL` 指定。仓库内不存权重和评测图。

## 环境与依赖

训练环境与仓库的 `.venv` 分开，用 `uv` 创建。uv 创建的虚拟环境不带 pip，后续安装全部通过 `uv pip install --python` 完成。

```powershell
uv venv --python 3.12 D:/unmosaic-lab/v6/.venv
uv pip install --python D:/unmosaic-lab/v6/.venv/Scripts/python.exe --index-url https://download.pytorch.org/whl/cu126 torch
uv pip install --python D:/unmosaic-lab/v6/.venv/Scripts/python.exe -r training/requirements.txt
```

`requirements.txt` 包含 torch、numpy、pillow、freetype-py、fonttools、onnx、onnxruntime、pytest。训练环境不需要再安装本仓库，`train.py` 会把仓库根插入 `sys.path`。推理端只需要 onnxruntime，在运行环境的仓库里用 `pip install ".[onnx]"` 安装即可。

## 字符表与字频来源

字符表由 [`train.py`](./train.py) 的 `build_charset` 生成，取 `unmosaic.lattice._load_top_cjk_chars(4000)` 中前 3500 个汉字并去重。字频来自 `engines/wechat-mosaic/scripts/data/chars.json` 的 `chars` 与 `freq` 两个字段，按频次降序排序。该文件缺失或两字段长度不一致时，回退到 `get_alphabet("common")` 的前若干字。需要先通过 `setup.ps1` 拉取上游引擎，或自行放置该文件。

字符表按顺序写入 `charset.txt`，同时写进 ONNX 的 `charset` 元数据。推理端按元数据还原类别顺序，训练、导出与评测必须使用同一份字符表。换字符表后旧检查点会因校验值不同被拒绝，需换一个 `--run-dir` 或加 `--no-resume`。

## 字体

训练字体来自 [`data.py`](./data.py) 的候选列表，依次尝试仓库 `fonts/` 与系统字体，能覆盖 `国中` 两字即可进入采样池。整份字符表不要求单一字体全覆盖，几种字体合起来覆盖即可，`_build_bank` 只在所有字体都缺同一个字时才会报错。PingFang、vivo、SimSun 不参与训练，只作为评测的留出字体角色。

推理时参与渲染的字体只需覆盖当前筛选出的字集，不必覆盖整表。

## 训练

```powershell
D:/unmosaic-lab/v6/.venv/Scripts/python.exe training/train.py --steps 5000 --batch-size 512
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

采样过程按字取一张字形墨量图，渲染到 48 像素后裁到 32×32，裁剪框取 `x = 笔起点`、`y = baseline - 0.86 * size`。随后按批施加随机块宽与块内相位，做整数像素的横向和纵向随机平移，块内按比例混合块均值与点采样，再叠加少量噪声与增益抖动。还会以一定概率把另一个字贴在左右边缘，模拟少量横向贴边干扰。

## 实测复现

```powershell
D:/unmosaic-lab/v6/.venv/Scripts/python.exe training/evaluate.py --freeze
D:/unmosaic-lab/v6/.venv/Scripts/python.exe training/evaluate.py --measure
```

`--freeze` 用固定种子生成合成裁剪图，覆盖三档模糊强度、三种填充方式与三个字号，写 `manifest.json` 与 `SHA256SUMS.txt`。再次运行会先校验哈希，输入被改动时需要 `--force` 重建。

冻结输入依赖本地字体，`seen` 角色用仓库 `fonts/` 内的无衬线中文字体并回退 `msyh.ttc`，另需 `PingFangSC-Regular.otf` 以及 `vivoSans-Regular.ttf` 或 `simsun.ttc`。缺字体时会直接报错，可用 `--font-dir` 追加字体目录。

`--measure` 只调用 `unmosaic.cjk_topk.predict_line`，按字体角色、字号、填充、强度与偏移分层，输出 `report.json` 与 `records.jsonl`。评测图由脚本用 Pillow 独立绘制，复用同一渲染契约，不读取训练数据，也不走训练代码路径。

报告同时给出逐字 Top-K 命中率与整行 Top-K 覆盖率。Top-K 是逐字累计命中，整行覆盖随 K 增大而上升，但单字首选仍可能出错，所以整行 Top-K 覆盖不等于首选全对，比较模型时应同时看 `top1` 与 `line_at1`。

## 推理侧接入

生成 `cjk.onnx` 后在命令行加 `--cjk-onnx`，或用同一参数名走 Python API。

```python
from pathlib import Path

from unmosaic.pipeline import solve

report = solve(
    [Path("line.png")],
    lang="zh",
    mode="mean_srgb",
    cjk_onnx=Path("D:/unmosaic-lab/v6/run/cjk.onnx"),
)
```

生效范围限于单帧中文的 `mean_srgb`、`mean_linear`、`point_sample` 与 `stochastic_point`。已知字数时的 `stochastic_point` 走另一条解码路径，不受该模型影响。每个字位覆盖的块数不超过 4 时整行跳过，4 到 8 块之间可替换比例线性增加，超过 8 块后保持一半并保留高频字头，最终仍由全量候选精排。诊断字段见 `raw_engine_meta.cjk_onnx`。单帧 `stochastic_point` 在显式开启且模型可用时还有一层冲突标注，估计字数与精排字数一致时，原本未被标不确定且模型可识别、却不在该位置非空 Top-128 内的字会在 `honest_text` 标成 `□`，位置见 `raw_engine_meta.cjk_onnx.conflicts`，`best_text` 与物理分数不变。
