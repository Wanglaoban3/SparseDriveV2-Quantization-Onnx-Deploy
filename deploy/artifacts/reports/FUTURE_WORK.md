# FUTURE_WORK：剩余优化建议（按预期收益排序）

截至 21.18ms（见 [BOARD_OPTIMIZE.md](BOARD_OPTIMIZE.md)）结束时，逐桶剩余空间与
候选方案如下。A1 与 C1 已转正，其余是**已经归因、但尚未实施**的方向，按
"预期收益 × 实现代价"排序；作者暂不打算继续，欢迎接手。

当前延迟构成：DFA ~9.05 / myelin ForeignNode 5.85 / backbone+neck conv ~3.9 /
FusedMHA 1.60 / 杂项 ~0.9（ms，合计 21.18）。

## A. 消灭 98MB logits 往返（上限 ~1-2ms，6-9%）——最大剩余单点

`weights_fc` GEMM 在 myelin 区产出 [1024,6000,8] fp16 ≈ 98MB logits，写一次、
DFA 插件的 plan 阶段再整读一次做 softmax——纯 DRAM 流量约 196MB ≈ 1.5ms，
而 GEMM 本身只有 ~25 GFLOP。

- **A1 plan 稀疏读（2026-11-28 已转正）**：插件内从 loc 精确重算 softmax validity，
  只跳过已为 `-inf` 的 logits；不增加图边。同引擎 graph **22.9027 → 22.2743ms**
  （−0.6284ms），M2/M3 全过且 138×8 输出逐位一致。见 `dfa_locvalid.md`。
  - 关键语义：`_get_weights` 只在“该点至少一个相机 valid”时屏蔽界外项；整点无
    valid camera 时全部 logits 仍 finite。因此 validity = guard（有 guard）或全开
    （无 guard），不能只用 loc camera guard。
  - 给插件加第 6 个 mask 输入已判负：完整/紧凑图边分别 24.48/24.35ms，主干 myelin
    ForeignNode +1.57ms，吃掉插件省下的 0.40ms。该图边路线关闭。
- **A2（重）GEMM+softmax+pack 全融合**：flash 式分块 GEMM + 在线 softmax，
  直接产出 entry，写侧 98MB 也消掉。需自写 fp16 GEMM 或 cublasLt+epilogue，
  工程量大，M2/M3 全过门。
- 注意 E1 教训：在 myelin 区插 QDQ 会触发重规划（+4.16ms），这条路线必须走
  插件/图手术，不能走量化。

## B. DFA 本体内部再抠（~0.5-1ms？）

v5 之后没有再拆过 plan/gather/finalize 的账。先做半天级 phase 拆分计时
（8.87ms 的 layers.0 调用里排序占多少、访存占多少），再决定打哪里。候选：
entry 宽度进一步压缩（48B → 更紧编码）、softmax 尾部权重剪枝（动数值，必须
M2/M3 全过门）、两个小调用（1.34/0.46ms）的 SPLIT 特调。

## C. 布局协商消拷贝

- **C1 feature 多尺度原生布局（2026-11-29 已转正）**：四个 level 直接进 DFA，
  删除 Concat/Cast，Entry offset 打包 level+局部偏移；graph 22.2805→21.1702ms。
  见 `dfa_native_layout.md`。
- **C2 loc 原生布局（判负）**：删除 Transpose/Reshape 后插件 loc 访问合并性变差，
  整引擎净回归 0.067ms，放弃。
- 剩余 `Reshape/Transpose` 仍需逐点 profile；myelin 重规划风险仍在，不能凭理论一次性改多处。

## D. 不建议再投入的

- **FusedMHA**：2.0ms/7 kernel 已是 LDS 带宽地板（l0+membar 1.32ms），无算法级空间。
- **backbone/neck INT8**：净零已定案且机理对账闭环（int8 conv −0.660ms 被量化税
  +0.885ms 抵消，见 BOARD_OPTIMIZE §5.2）。重启条件：conv 占 e2e >20% 的更大
  backbone，或 Q-fusion 更好的 TRT 版本（10.x 把 act-Q 融进 ReLU epilogue 的比例
  高得多）；届时也应重新校准 + 重过 M2/M3。
- **CUDA Graph 差距**：eager 与 graph 已只差 0.02ms，无油水。
- 训练侧长期项（完整 navtrain QAT、loc INT8、2:4 稀疏、ORT 自定义算子）见根
  README Roadmap。

## 尺度参考：这条管线还剩多少可优化空间

21.18ms 里的结构地板：DFA 是数据依赖 gather（采样集合由输入决定）、conv ~3.9ms、
MHA 1.6ms——A+B+C 全部吃满的理论极限约 **20ms（再 −6%）**。再往下必须动模型
结构（更小 backbone / 蒸馏 / 剪枝），那是训练侧行为，不是部署侧能解决的。
