# DFA 原生布局优化：loc 判负，feature 多尺度转正（22.27 → 21.18ms）

日期：2026-11-29　|　结论：**loc 原生布局放弃；feature 多尺度原生布局转正**

## 最终结果

| 指标 | 现役 locvalid | native-feature | 判据 | 裁决 |
|---|---:|---:|---|---|
| e2e graph（同输入，200 iters×2） | 22.2833 / 22.2776ms | **21.1670 / 21.1734ms** | 稳定净收益 ≥0.5ms | PASS |
| graph 均值 | 22.2805ms | **21.1702ms** | −1.1103ms / −4.98% | PASS |
| 最终生产 graph（100 iters） | — | **21.1846ms** | 转正复核 | PASS |
| 最终生产 eager（100 iters） | — | **22.1094ms** | — | — |
| gather A / B / C | 6.25 / 1.22 / 0.58ms | **5.44 / 0.88 / 0.43ms** | 模块 A/B | PASS |
| 模块 dense/native-feature | — | 三组输出、counts、entry 数学字段逐位一致 | 数值门禁 | PASS |
| M2 24 样本 | `m2_align_locvalid.json` | `m2_align_native_feat.json` | ALL PASS | PASS |
| M3 138 场景 PDMS | 0.7476879659986096 | **0.7476879659986096** | Δ=0 | PASS |
| M3 138×8 输出文件 | 现役 dump | **1104/1104 逐位一致** | 板对板 | PASS |

M2 聚合仍为 `traj_l1=0.0468771`、`metric_mae=0.4503700`、
`gt_dist=1.1290582`，与现役完全相同。

## 第 1 项：loc 原生布局（判负）

原图先把 loc 从 `[bs,cams,A,pts,2]` Transpose 成 `[bs,A,pts,cams,2]`，
再 Reshape 成 `[bs,N,cams,2]`。候选让插件直接索引原生布局，并删除三处
`Transpose_1 + Reshape_4`。

- 模块 dense/native-loc 输出逐位一致；
- 整引擎 graph：基线 `22.2620 / 22.2531ms`，候选 `22.3334 / 22.3154ms`；
- 平均净回归约 **0.067ms**。

原因：原生布局把三个相机分到三段较远内存，插件 loc 读取的合并性/缓存性变差，
抵消了删除布局链的收益。**该候选放弃，不改生产。**

## 第 2 项：feature 多尺度原生布局（转正）

原图把四个 `[bs,cams,HW_l,C]` level 先 Concat 成单张
`[bs,cams,sumHW,C]`，后续 DFA 再传一张 Cast。候选改为：

- 四个 level 分别作为插件输入，保留 channels-last 布局与 16B 向量读；
- 删除 `Concat_4` 和两个无用 `Cast_9`；
- Entry48 的 offset 打包为 `(level << 24) | level内局部offset`；
- gather 每个 entry 只解析一次 level、选择一次 feature 基址，四个角点复用；
- 旧 5 输入 Pg 路径完整保留，新 `.so` 可直接加载旧引擎；
- 增加 24-bit offset 上界检查。

模块中 gather 从 `6.25/1.22/0.58ms` 降至 `5.44/0.88/0.43ms`，整引擎最终
省约 `1.11ms`。

## 生产指纹与回滚

- 主源码 `dfa_plugin.cu`：`0141a30ced565bf3c8fc173e42cdf399`；
- 图：`sparsedrive_fp16_graph_native_feat.onnx`，md5 `2e425819f455f8b28c2cb13407de8108`；
- 生产 `.so`：`5d2b99d3998a34f27db8ee4b58f370bc`；
- 生产引擎：`df90d2c58559a4c80ac7c09fffcff1b9`；
- 回滚 `.so`：`libdfa_sd.pre_native_feat.bak`（`7a583f51…`）；
- 回滚引擎：`e_fix3sumf.pre_native_feat.bak`（`407aebb8…`）。

新 `.so` 保留旧 5 输入路径，因此回滚也可只换引擎；最稳妥仍是 `.so` 与引擎成对恢复。
