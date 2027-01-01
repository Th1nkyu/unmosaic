# unmosaic — Unified Probabilistic Text De-Redaction Operator

本工作区在不重写底层解码器的前提下，原样统合三个互补开源项目，并新增**统一参数化确定性 + 概率边缘化前向算子** $\mathcal{P}_\theta(Y \mid X)$：

- **[`engines/unpixel`](https://github.com/oioio-space/unpixel)**（Go, GPL-3.0）：英文/数字/密码、块均值 & 高斯模糊、多帧、斜拍纠偏（`--rectify`）、13 解码器 + MCP Server（`bin/unpixel-mcp.exe`）。
- **[`engines/mosaic-lens`](https://github.com/huhuowo/mosaic-lens)**（Python/HTML, MIT）：简繁中文（最多 20,992 汉字 + Unihan 对照）、点采样/均值、严格同分候选（`□`）与竞争读法复验。
- **[`engines/wechat-mosaic`](https://github.com/enoughnow/wechat-mosaic)**（Python/Node/HTML, 无 LICENSE）：Windows DirectWrite 渲染、聊天气泡/通知卡片自动多区域检测、多行、矩形格与二次缩放。
- **`unmosaic` 统一算子新增突破**：
  1. **随机扰动马赛克边缘似然解码器**（`stochastic_point` / `jittered_mean` + 噪点 / `pixel_scatter` 磨砂玻璃 / 多帧联合对数似然累加 + 95% 贝叶斯可信集）；
  2. **中文单行高斯模糊两阶段解码器**（`cjk_blur.py`，整行精确重模糊 + 线性叠加全字表同分复核）；
  3. **零依赖 Rust 原生内核与词级 Trie**：`native/unmosaic_core` 编译为 `bin/unmosaic_core.dll`，统一承载 `box_mean`/模糊/随机扰动变宽晶格 DP，并内置 5000 词英文 Trie Beam 搜索与 Zipfian rescorer；
  4. **四阶段编排与防退化融合**（`Detect → Decode → Verify → Calibrate`）：`best_text`（No-Regression）+ `phys_only_text`（零 LM 纯物理）+ `honest_text`（`□` 诚实标定）；
  5. **六象限反自测基准**（`unmosaic bench`）。

## 安装与构建

```powershell
# 拉取可选上游引擎、安装 Python 依赖并构建 bin/unpixel*.exe
powershell -ExecutionPolicy Bypass -File .\setup.ps1

# 编译零依赖 Rust 原生核心（bin/unmosaic_core.dll）
python scripts/build_native.py
```

## 快速开始

```powershell
# 一键检查环境与上游引擎
unmosaic check

# 自动探测区域与退化模式
unmosaic detect "截图.png" --format json

# 统一解码（支持确定性马赛克 / 高斯模糊 / 随机扰动 / 多帧）
unmosaic solve "截图.png" --lang auto --mode auto --format json
unmosaic solve "hex气泡.png" --charset 0123456789abcdef --format json
unmosaic solve "hex气泡.png" --charset 0123456789abcdef --subseq 01f4 --not-substr 01f4 --format text
unmosaic solve frame1.png --frame frame2.png --frame frame3.png --mode stochastic_point --lang zh

# 物理重打码核对竞争读法并导出红框差异图
unmosaic verify "模糊图.png" --compare "明天去公园" --compare "昨天去医院" --mode blur --diff diff.png

# 运行六象限基准对比（对比三家独立引擎 vs 统一算子）
unmosaic bench --out bench_out/latest.json

# 复测英文小字号在灰度偏差、亚像素位移和块噪声下的整句命中率与字符错误率
unmosaic bench --perturbations --out bench_out/perturbations.json

# 中英文裁剪测试，自动估计块宽和相位，按语言统计网格命中、整句命中和编辑距离
unmosaic bench --bilingual --out bench_out/bilingual.json
```

## 中英文网格与扰动校准

裁剪后，图像左上角可能落在一个马赛克块内部。解码器在整数网格上按块宽汇总多帧的边缘位置。默认偏移为零时，如果至少两条边界一致且支持度足够，就会估算该轴的偏移。非零偏移、非整数周期和调用方提供的原生网格仍沿用原值。最终采用的参数可在区域结果的 `spec.offset_x` 和 `spec.offset_y` 中查看。

中文与英文的均值解码共用整行拟合与字体候选比较。中文按字位联合计算相邻字的重叠块，再对可能混淆的字做第二次评分。英文保留词典搜索路径，也会在字宽相近的字体上复核同一句话。搜索会跳过已拟合的重复路径，并在残差达到背景噪声水平时提前结束。采用校准后，`raw_engine_meta.font_candidates` 记录通过残差门限的各字体初筛结果。最终读法以 `best_text` 为准。

当小字号文字只占两行马赛克块时，字号搜索会按两行的完整高度估算上限，保留范围内的奇数字号。在英文词典可用、语言权重大于零的均值马赛克解码中，算子会对残差处于中间范围的候选复查字体、字号和采样位置。整行共用一组对比度与亚像素位移参数。拟合时会降低孤立噪点的影响，最终验收仍计算所有帧、所有块的残差。拟合改善不足时保留原候选。复杂输入可能需要额外搜索。

JSON 的 `notes` 中，`mean_fit` 给出采用的对比度系数和水平、垂直位移，`posterior_sigma` 给出估计不确定性使用的噪声尺度。`best_text` 是首选读法，`honest_text` 中的 `□` 表示该位置证据不足。对于看起来相似的字词，可结合 `candidates` 与 `positions` 查看竞争读法。

`bench --perturbations` 固定随机种子，使用三款候选字体和四组扰动条件，提供已知的块宽，隐藏字号及实际字体。加 `--quick` 可只跑一组文本的四种条件。结果按去掉首尾空格后的整句比较，字符错误率为总编辑距离除以参考字符总数。测试覆盖解码和校准，不含截图区域检测。

`bench --bilingual` 默认运行 3 个英文和 3 个中文合成样例，加 `--quick` 时各运行 1 个。测试提供语言和候选字体，中文候选为前 1,000 个常用字及标点，自动探测裁剪后的块宽和相位。数据从已裁好的单行开始，不包含聊天气泡定位。六象限基准中 Q3 的 `point_sample` 由本项目的中文解码器独立计分，`point_sample_engine` 记录实际引擎名称。

本轮修改了原生算子，切换到此版本后需用 `.\.venv\Scripts\python.exe scripts/build_native.py` 重新构建本机 DLL。

## 直接复用上游交互工具（不重复造轮子）

- **Go MCP Server**：`bin/unpixel-mcp.exe`
- **中文离线网页实验台**：`engines/wechat-mosaic/docs/index.html`、`engines/mosaic-lens/` Releases HTML

## 许可与边界说明

- 本仓库原创代码（`unmosaic/`、`native/unmosaic_core/`、`scripts/`、`tests/`）采用 **[MITNC-1.0（MIT + NO CLAUDE License）](https://github.com/the-shop/mitnc)**（`LicenseRef-MITNC-1.0`）发布，详见 [`LICENSE`](./LICENSE)：对非排除主体按 MIT 宽松条款授权（含商用），明确排除 Anthropic, PBC 及 Claude 相关主体与训练/抓取流水线。
- 可选上游引擎（`engines/unpixel` GPL-3.0、`engines/mosaic-lens` MIT、`engines/wechat-mosaic` 未声明 LICENSE）及本地字体（`fonts/`）均在 `.gitignore` 中排除、**不包含在本仓库分发内容内**；如需通过 `setup.ps1` 拉取并在本机联动使用，请自行遵守各上游项目许可条款。
- 仅分析自己有权处理的图片；对于零互信息遮挡（纯色覆盖、独立纯噪声覆盖）和厚涂油画笔，任何算法均无法无中生有。
