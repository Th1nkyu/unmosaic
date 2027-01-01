# unmosaic — Unified Probabilistic Text De-Redaction Operator

基于**零依赖 Rust 原生求解内核**（`native/unmosaic_core` → `bin/unmosaic_core.dll`，ABI v1）与 Python 编排层（`unmosaic/`）的统一参数化确定性 + 概率边缘化前向算子 $\mathcal{P}_\theta(Y \mid X)$，同时面向自然语言聊天截图与高熵随机字符/扰动打码场景。

默认运行时（`detect` / `solve` / `verify`）**完全进程内执行、零外部子进程**（包括基于 `green.bin.gz` 的向量化进程内微信绿气泡模板解码）。`engines/` 下的三个上游仓库均为可选依赖，仅在 `--rectify` 斜拍纠偏（`bin/unpixel.exe`）、可选词表/DirectWrite/Unihan 繁简映射、离线网页实验台与六象限基线对比中按需使用。

## 核心架构与能力

### 五层流水线

1. **Detect（[`detect.py`](./unmosaic/detect.py)）**：自动探测聊天气泡/马赛克区域、退化模式（点采样、块均值、高斯模糊、随机扰动/磨砂散射）、裁剪网格相位偏移与有色气泡中性墨色闭式斜率反解。
2. **NativeGrid / Raster（[`grid.py`](./unmosaic/grid.py)、[`raster.py`](./unmosaic/raster.py)）**：整数/交替原生网格拟合；FreeType 零拷贝渲染（含 1-bit `FT_PIXEL_MODE_MONO` 位图安全解包）、DirectWrite 与 Pillow 后端；前缀字形缓存与 Rust 积分图 `prep_sprites`（2D 盒均值 + 中心差分梯度平方 `grad2`）。
3. **Rust Lattice DP（[`native/unmosaic_core/src/lib.rs`](./native/unmosaic_core/src/lib.rs)、[`lattice.py`](./unmosaic/lattice.py)）**：多线程并行求解 `MODEL_EXACT`、`MODEL_CONTINUOUS_PSF`（预计算 `PsfTables`）与 `MODEL_GMM_EXACT`；支持跨块叠加 `box_mean` 变宽晶格 DP、5,000 词权推 CSR Trie Beam 搜索与跨 `(font, size)` 重排、分组 CJK 槽位分支定界，以及硬约束 DFA（`--prefix` / `--suffix` / `--subseq` / `--not-substr`）。
4. **Bilingual MeanFit & Gated Rescorer（[`mean_fit.py`](./unmosaic/mean_fit.py)、[`lm.py`](./unmosaic/lm.py)、[`rescorer.py`](./unmosaic/rescorer.py)）**：中英共享整行对比度与亚像素位移鲁棒拟合；离线轻量先验（49k 微信中文 bigram + 过滤后的英文词表与词级 bigram/句法加分），可通过 `--lm-url` 接入 OpenAI 兼容句级模型；高熵字符集自动切回零 LM，自然语言强制经过硬物理残差门控（`--phys-gate`）。
5. **Verify & Honest Calibration（[`pipeline.py`](./unmosaic/pipeline.py)、[`cjk_blur.py`](./unmosaic/cjk_blur.py)、[`stochastic.py`](./unmosaic/stochastic.py)）**：同时输出 `best_text`（综合首选）、`phys_only_text`（零 LM 纯物理）与 `honest_text`（95% 贝叶斯可信集，`□` 标定证据不足位），并支持物理重打码与红框差异图导出。

### 中英文网格与扰动校准要点

- **裁剪相位估算**：对于整数块宽且默认偏移为 `0` 的裁剪图，按多帧边缘位置投票估算偏移（至少两条独立边界一致且支持度足够），结果写入 `spec.offset_x` / `spec.offset_y`；非零偏移、非整数周期和显式原生网格沿用原值。
- **跨字体与小字号搜索**：英文与 `auto` 模式下，使用 5,000 词 Trie Beam 对 top-`(font, size)` 候选重排，避免无词典字符 DP 在更大字号上用乱码过拟合；小字号仅占两行块时保留范围内的奇偶字号。中文按字位联合计算相邻字重叠块并对易混字二次评分，最终全字表槽位审计；重复路径会跳过并在残差接近噪声底时提前结束。
- **整行对比度与亚像素位移拟合**：中英文均值解码共用 `MeanSearch`，整行拟合单个 `gain`（`[0.80, 1.12]`）与 `(dx, dy)`（`±0.95 px`）。初筛对孤立噪点做离群截断，最终验收始终计算全帧全块完整 SSE，改善不足 15% 则保留原候选。
- **诊断字段**：JSON `notes` 中 `mean_fit` 记录对比度系数与亚像素位移，`posterior_sigma` 记录后验掩码使用的噪声尺度；`raw_engine_meta.font_candidates` 记录通过残差门限的各字体初筛结果。竞争读法与逐位不确定性见 `candidates` 与 `positions`。

### 彩字、低对比度和稀疏点采样

对于背景较均匀的单行截图，程序会尝试在 RGB 空间估计从背景到笔画的颜色方向，保留灰度接近的异色文字。自动估计对比度时会参考候选字体的笔画分布。JSON 中的 `raw_engine_meta.color_fit` 给出背景和估计字色。模糊图往往缺少实心笔画，原始字色有多种可能。该路径的 `spec.fg` 与 `spec.bg` 描述归一化后的灰度坐标。复杂纹理、渐变或多个字色共存时，建议先按行、按颜色裁剪。

中文点采样会保留没有命中笔画的空白格，搜索字距、起点和基线。已知单一字体、字号、字数与块宽时，若有多张**同一位置、同一尺寸、网格相位不同**的截图，可使用多帧联合解码。各帧应裁出相同的单行区域。以下示例只指定字数和图像参数，位置及网格相位自动检测。

~~~powershell
unmosaic solve line1.png --frame line2.png --frame line3.png --mode point_sample --lang zh --font "C:/Windows/Fonts/simsun.ttc" --size 37 --count 6 --block 19 --format json
~~~

多帧成功匹配时，`raw_engine_meta.point_phases` 列出不同的采样相位。重复同一张截图不会提供新信息。若确认多帧相位不同但无法得到逐帧都成立的精确读法，只返回首帧假设，整句标为不确定，诊断中记录 `first_frame_only=true`。对同分字符请核对 `honest_text` 中的 □ 与 `positions[].credible_set_95`。高频词可改变首选读法，仍有多种等价字形时需要保留不确定性。

### 单行高斯、多遍均值与毛玻璃

先裁出一行文字，保留笔画外的背景。可以只指定语言和字符集，知道字体或字号时加上 `--font`、`--size` 会减少搜索量。重新构建原生库后可用以下命令。

```powershell
unmosaic solve "中文行.png" --lang zh --mode auto --format json
unmosaic solve "英文行.png" --lang en --mode auto --charset "abcdefghijklmnopqrstuvwxyz "
unmosaic solve "高斯.png" --lang zh --mode gaussian_blur --sigma 2.5
unmosaic solve "均值.png" --lang zh --mode box_blur --box-radius 2 --box-passes 3
unmosaic solve "磨砂.png" --lang zh --mode frosted_glass --sigma 2 --scatter 2
unmosaic verify "均值.png" --mode box_blur --box-radius 2 --box-passes 3 --font "C:\Windows\Fonts\msyh.ttc" --size 24 --x 10 --baseline 30 --compare "明早出发" --compare "明早到达"
```

| 模式 | 图像模型 | 参数 |
|---|---|---|
| `gaussian_blur` 或 `blur` | 各向同性高斯模糊 | `--sigma` 为像素标准差 |
| `box_blur` | 每个像素取邻域滑动平均，重复多遍 | 整数半径 `r`，窗口边长 `2r+1`。默认半径 2、3 遍 |
| `frosted_glass` | 先做高斯模糊，再在正方形邻域内独立随机采样 | `--sigma` 和整数偏移半径 `--scatter`。同一画面的独立采样可用 `--frame` 追加 |
| `pixel_scatter` | 直接随机偏移像素 | `--scatter` 为整数偏移半径 |

`auto` 通过频谱衰减估计模糊宽度。检测到明显的频谱零点和旁瓣时可识别两遍均值。多遍均值和高斯的频谱可能非常接近，缺少足够证据时使用等效高斯宽度。已知处理参数时使用显式模式可保留原卷积核。块马赛克继续使用 `mean_srgb` 或 `mean_linear`。

毛玻璃的 `verify` 对每个像素枚举可能的邻域位移，用各位移的平均似然比较候选，不依赖马赛克块大小。显式 `--sigma 0` 表示省略预模糊，`--scatter 0` 表示省略随机位移。多帧需要同尺寸、同位置且随机位移相互独立。

极强毛玻璃会降低高频信号。自动模式结合空间相关性与低频能量估计位移半径和模糊宽度。中文用局部亮度均值、方差复核相近读法，英文在完整的降噪区域上比较候选及相邻横向起点。先随机位移再模糊的图像仍主要按等效高斯处理，这种顺序在小字号上更难识别。

中文采用固定字距和相邻字联合评分，英文比例字体先用垂直投影筛选字号与基线。极小字、宽模糊核、透明图层与复杂背景都可能造成多个读法。请结合 `honest_text`、`positions` 和候选残差判断，`credible_set_95` 的 95% 是模型内累计概率目标。实际覆盖率取决于图像、字库和搜索范围。

### 代码结构速览

| 路径 | 职责 |
|---|---|
| [`native/unmosaic_core/src/lib.rs`](./native/unmosaic_core/src/lib.rs) | 零依赖 Rust 原生求解器（ABI v1，多线程批处理、`PsfTables`、Trie/DFA DP、分组 CJK 槽位、`prep_sprites`） |
| [`line.rs`](./native/unmosaic_core/src/line.rs)、[`blur.rs`](./native/unmosaic_core/src/blur.rs) | 整句批量残差、稳健亚像素拟合、相邻字共享列评分和字形卷积 |
| [`unmosaic/detect.py`](./unmosaic/detect.py) | 区域/气泡检测、退化参数与相位探测 |
| [`unmosaic/color.py`](./unmosaic/color.py) | 彩字方向估计、低对比度标定与灰度投影 |
| [`unmosaic/grid.py`](./unmosaic/grid.py) | 原生网格拟合、中性墨色闭式斜率反解、跨气泡校准分组 |
| [`unmosaic/raster.py`](./unmosaic/raster.py) | FreeType / DirectWrite / Pillow 渲染、1-bit MONO 解包、前缀字形缓存 |
| [`unmosaic/lattice.py`](./unmosaic/lattice.py) | 变宽晶格 / CJK / 混合脚本求解器、跨 `(font, size)` Trie 重排与多行 DFA 联合 |
| [`unmosaic/mean_fit.py`](./unmosaic/mean_fit.py) | 中英文共享整行 `(gain, dx, dy)` 鲁棒拟合与 `MeanSearch` |
| [`unmosaic/cjk_blur.py`](./unmosaic/cjk_blur.py) | 连续模糊的字号、起点与基线估计，相邻字联合解码和全图复核 |
| [`unmosaic/stochastic.py`](./unmosaic/stochastic.py) | 等宽随机扰动/磨砂散射边缘似然解码器与兼容入口 |
| [`unmosaic/lm.py`](./unmosaic/lm.py) | 离线词表/49k bigram、权推英文 CSR Trie、句法加分与进程内绿气泡解码器 |
| [`unmosaic/rescorer.py`](./unmosaic/rescorer.py) | 可插拔重排器（`NullRescorer` / `LocalNGramRescorer` / `OpenAICompatibleRescorer`）与硬物理门控 |
| [`unmosaic/pipeline.py`](./unmosaic/pipeline.py) | 端到端编排（`solve` / `verify`）、自动升阶与跨气泡共享校准 |
| [`unmosaic/bench.py`](./unmosaic/bench.py) | 六象限基准、`--perturbations` 扰动基准与 `--bilingual` 双语裁剪基准 |
| [`unmosaic/cli.py`](./unmosaic/cli.py) | `unmosaic solve | verify | detect | bench | check` CLI 入口 |
| [`docs/invariants.md`](./docs/invariants.md) | `I1`–`I12` 隐式不变量、证明提纲、反例修复与校准约束 |
| `tests/` | 回归测试（含独立穷举 oracle、属性测试、扰动与双语回归） |

### 中文粗筛模型（可选）

`--cjk-onnx` 指向一个单字 32×32 粗分类 ONNX 模型，用于在 S1 阶段替换部分高频字预算。默认关闭，不传该参数时行为与之前一致。推理只在本机 CPU 上进行，不发起外部请求。运行期只额外需要 onnxruntime，可用 `pip install ".[onnx]"` 安装。模型自带有序字符表元数据，推理字体只需覆盖当前筛选出的字集。

```powershell
$model = "D:/unmosaic-lab/v6/run/cjk.onnx"   # 训练默认输出，或换成自己的权重路径
unmosaic solve "行.png" --lang zh --mode mean_srgb --block 2 --size 24 --cjk-onnx $model --format json
```

Python API 使用同一参数名，`unmosaic.pipeline.solve([Path("行.png")], ..., cjk_onnx=Path("D:/unmosaic-lab/v6/run/cjk.onnx"))` 即可传入。

生效范围限于单帧中文的 `mean_srgb`、`mean_linear`、`point_sample` 与 `stochastic_point`。已知字数时的 `stochastic_point` 会走另一条解码路径，示例因此不传 `--count`。每个字位覆盖的块数不超过 4 时整行跳过，4 到 8 块之间模型可替换的比例线性上升，超过 8 块后保持一半。高频字头始终保留，最终候选仍经过全量精排。诊断写入 `raw_engine_meta.cjk_onnx`，`status`、`reason`、`blocks`、`share`、`recommended` 可用于核对是否真正生效。另外，显式开启且模型可用时，单帧 `stochastic_point` 的中文 lattice 在估计字数与精排字数一致时，原本未被标不确定且模型可识别、却不在该位置非空 Top-128 内的字会在 `honest_text` 标成 `□`，冲突位置见 `raw_engine_meta.cjk_onnx.conflicts`，`best_text` 与物理分数不变。

模型、权重与评测图都放在仓库之外，默认根目录为 `D:/unmosaic-lab/v6`，与仓库同在 D 盘的不同目录。训练环境、字体与字符表要求、复现命令见 [`training/README.md`](./training/README.md)。

## 安装与构建

需要 Python `>= 3.10` 和 Rust 工具链（`cargo`）。

```powershell
# 可选：拉取上游引擎、创建 .venv、安装 Python 依赖并构建 bin/unpixel*.exe
powershell -ExecutionPolicy Bypass -File .\setup.ps1

# 编译零依赖 Rust 原生核心（生成 bin/unmosaic_core.dll，优先 --offline）
.\.venv\Scripts\python.exe scripts/build_native.py
```

## 快速开始

```powershell
# 检查本机依赖、字体、Rust 内核与可选上游引擎
unmosaic check

# 自动探测区域与退化模式
unmosaic detect "截图.png" --format json

# 统一解码（确定性马赛克 / 高斯模糊 / 随机扰动 / 多帧）
unmosaic solve "截图.png" --lang auto --mode auto --format json
unmosaic solve "hex气泡.png" --charset 0123456789abcdef --format json
unmosaic solve "hex气泡.png" --charset 0123456789abcdef --subseq 01f4 --not-substr 01f4 --format text
unmosaic solve frame1.png --frame frame2.png --frame frame3.png --mode stochastic_point --lang zh

# 接入外部 OpenAI 兼容句级模型并指定物理残差门控
unmosaic solve "截图.png" --lang en --lm-url http://127.0.0.1:8000 --lm-model your-model --phys-gate 0.01

# 斜拍纠偏（调用可选上游 bin/unpixel.exe）
unmosaic solve "斜拍图.png" --rectify auto --lang en

# 物理重打码核对竞争读法并导出红框差异图
unmosaic verify "模糊图.png" --compare "明天去公园" --compare "昨天去医院" --mode blur --diff diff.png
```

## 基准测试与验证

```powershell
# 六象限基准（Q3 的 point_sample 由本项目中文解码器独立计分，point_sample_engine 记录实际引擎名）
unmosaic bench --out bench_out/latest.json

# 英文小字号在对比度偏差、亚像素位移与块噪声下的整句命中率与字符错误率（可加 --quick）
unmosaic bench --perturbations --out bench_out/perturbations.json

# 中英文裁剪基准：自动估计块宽与相位，默认 3 英 + 3 中（可加 --quick）
unmosaic bench --bilingual --out bench_out/bilingual.json

# 串行运行全量测试（19 个测试文件；勿并发跑 pytest）
.\.venv\Scripts\pytest.exe -q tests/
```

关键验证包括独立穷举 oracle 对照（`tests/test_native_parity.py`）、`I1`–`I12` 不变量与历史 Bug 属性测试（`tests/test_invariants_and_properties.py`）、英文均值扰动拟合回归（`tests/test_mean_fit.py`）和双语网格相位回归（`tests/test_bilingual.py`），详见 [`docs/invariants.md`](./docs/invariants.md)。

> 切换包含 `native/unmosaic_core/` 改动的版本后，请先执行 `.\.venv\Scripts\python.exe scripts/build_native.py` 重建本机 DLL。

## 可选上游引擎与交互工具

- **[`engines/unpixel`](https://github.com/oioio-space/unpixel)**（Go, GPL-3.0）：用于 `--rectify` 斜拍纠偏（`bin/unpixel.exe`）、英文词表 `freq_en.txt`/`corpus.txt`、基线对比与 Go MCP Server（`bin/unpixel-mcp.exe`）。
- **[`engines/mosaic-lens`](https://github.com/huhuowo/mosaic-lens)**（Python/HTML, MIT）：用于汉字表、Unihan 繁简对照与离线 HTML 实验台。
- **[`engines/wechat-mosaic`](https://github.com/enoughnow/wechat-mosaic)**（Python/Node/HTML, 无 LICENSE）：提供 `chars.json`、`green.bin.gz`、Windows DirectWrite 适配与离线 HTML 实验台。

## 许可与边界说明

- 本仓库原创代码（`unmosaic/`、`native/unmosaic_core/`、`scripts/`、`tests/`）采用 **[MITNC-1.0（MIT + NO CLAUDE License）](https://github.com/the-shop/mitnc)**（`LicenseRef-MITNC-1.0`）发布，详见 [`LICENSE`](./LICENSE)：对非排除主体按 MIT 宽松条款授权（含商用），明确排除 Anthropic, PBC 及 Claude 相关主体与训练/抓取流水线。
- 可选上游引擎（`engines/unpixel` GPL-3.0、`engines/mosaic-lens` MIT、`engines/wechat-mosaic` 未声明 LICENSE）及本地字体（`fonts/`）均在 `.gitignore` 中排除、**不包含在本仓库分发内容内**；如需通过 [`setup.ps1`](./setup.ps1) 拉取并在本机联动使用，请自行遵守各上游项目许可条款。
- 仅分析自己有权处理的图片；对于零互信息遮挡（纯色覆盖、独立纯噪声覆盖）和厚涂油画笔，任何算法均无法无中生有。
