# DFA locvalid 稀疏读战报 —— 22.92 → 22.27ms

日期：2026-11-28　|　引擎：`e_fix3sumf.engine`（不变）　|　插件：DFA v5 + locvalid plan
结论：**通过模块 A/B、整引擎 A/B、M2、M3，转正**

## 结果

| 指标 | 现役基线 | locvalid | 判据 | 裁决 |
|---|---:|---:|---|---|
| e2e graph（同引擎，仅换 `.so`） | 22.9201 / 22.8852 ms | **22.2669 / 22.2816 ms** | 稳定净收益 ≥0.5ms | PASS |
| e2e graph 均值 | 22.9027 ms | **22.2743 ms** | −0.6284ms / −2.74% | PASS |
| e2e eager 均值 | 23.8110 ms | **23.1865 ms** | −0.6246ms | PASS |
| plan A / B / C | 2.687 / 0.401 / 0.231 ms | **2.166 / 0.328 / 0.182 ms** | 1.240× / 1.221× / 1.272× | PASS |
| 模块 dense/locvalid | — | 三组输出、counts、entries 逐位一致 | 数值门禁 | PASS |
| val_00 整引擎 8 路输出 | 基准 hash | 逐位一致；两次重复各自一致 | 数值门禁 | PASS |
| M2 24 样本 | `m2_align_sumf.json` | `m2_align_locvalid.json` | ALL PASS | PASS |
| M3 138 场景 PDMS | 0.7476879659986096 | **0.7476879659986096** | Δ=0 | PASS |
| M3 138×8 输出文件 | 现役 dump | **1104/1104 逐位一致** | 板对板 | PASS |
| M3 逐场景 CSV | 现役 sumf | 按 token 对齐后全部字段一致 | 板对板 | PASS |

M2 聚合：`traj_l1=0.0468771`、`metric_mae=0.4503700`、
`gt_dist=1.1290582`，与现役基线完全相同。

## 根因：为什么不能只用 loc camera guard

`DeformableFeatureAggregation._get_weights` 的语义是：

```python
masked_fill((~mask) & (mask.sum(dim=2, keepdim=True) != 0), -inf)
```

- 某点至少一个相机 valid：界外相机的 logits 被置 `-inf`；
- 某点所有相机都 invalid：**所有 logits 保持 finite**，仍参与 anchor 级 softmax。

因此真实数据中 loc guard 只有 32.17%，但 masked logits 有 45.60% entry 含 finite 值。
早期按 loc guard 直接跳读会删掉“整点无 valid camera”的有限 logits，改变 softmax 分母，
整引擎输出出现 17–56% 的相对 L2 差异，候选否决。

## 实现：不增加图边，在插件内精确重算

主引擎 ONNX 与绑定完全不变，只替换插件 `.so`。plan 增加一份 per-point
`unsigned short` softmax-valid mask：

- `gather_mask = camera guard`：决定 entry 与 counts，保持原语义；
- `softmax_mask = camera guard`（存在 guard）或 `全开`（整点无 guard）；
- phase A 只跳过确定已为 `-inf` 的 entry；跳过项在 dense online softmax 中是恒等操作
  （`exp(-inf-m)=0`），所以归约顺序与统计量不变；
- 5 输入 dense launcher 保留，供对拍和回滚诊断；生产插件 dispatch 到 locvalid launcher。

三处几何的额外 shared memory 仅为 `pts*2` 字节，最大约 8KB，不改变 workspace ABI。
适用前提是生产相机前方输入（`depth>1e-5`）与现役 TRT 的 half-loc 精度；24+138
门禁样本及 1104 个输出已逐位验证。

## 负结果：给插件加 mask 图边会诱发 myelin 重规划

曾尝试把图中 `Where` 条件作为第 6 个插件输入：

- 完整 `Not→Expand→Reshape` 候选数值正确，但 graph 24.48ms（回归约 1.56ms）；
- 紧凑 `Reshape` 候选数值正确，但 graph 24.35ms（回归约 1.45ms）；
- profile 显示三处 DFA 插件合计只省约 0.40ms，而主干 myelin `ForeignNode`
  从 3.2492ms 增至 4.8150ms（+1.5658ms）。

结论：**mask 图边路线关闭**。locvalid 不增加消费边，因此同引擎 A/B 能兑现模块收益。

## 门禁与复现

- 模块 bench：`dfa_bench_locvalid.cu`，真实 `loc.bin`，三组几何；
- 整引擎：`e_fix3sumf.engine` + 候选 `.so`，200 iters graph；
- 转正复核：主 `dfa_plugin.cu` 重编 staging `.so`，输出对拍后切换生产；
- M2：`outs/locvalid24` → `cmp_engine_ref.py` → `m2_align_locvalid.json`；
- M3：`outs/locvalid138` → `eval_board_pdms.py` → `m3_board_pdms_locvalid.{json,csv,md}`。

## 生产指纹

- 主源码 `dfa_plugin.cu`：`a5c8955dd59d7cdc73995e788dbbac63`；
- 板端生产 `.so`：`7a583f51a98d240712df872da445546e`；
- 最终 100-iters graph：`22.2635ms`；eager：`23.1865ms`；
- 引擎保持 `407aebb874d47e277858aa0e70f1280f`。

## 回滚

- 插件源码：`dfa_plugin.cu.bak_pre_locvalid`（md5 `bd772758...`）；
- 板端 `.so`：`/usr/local/lib/libdfa_sd.pre_locvalid.bak`（md5 `184c79f8...`）；
- 引擎无需回滚：仍为 `e_fix3sumf.engine`（md5 `407aebb8...`）。
