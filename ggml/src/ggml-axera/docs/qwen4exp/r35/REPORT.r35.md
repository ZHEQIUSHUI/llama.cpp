# r35 — Qwen4-35B-A3B decode 投机解码（MTP）阶段 A

日期：2026-12-06  
工作目录：`/data/junda/work/qsmall/q4a35`  
Kernel worktree：`npu-r35`，分支 `wip/q4a35-r35`（未改代码，不推 origin）  
Host worktree：`llama_mtp`，分支 `wip/q4a35-mtp`（阶段 A 未改代码）  
基线：发布版 `dec_loop40` 14,120,978 CRUN cycles / 22.481–22.743 ms，
`dec_head` 2.622–2.779 ms；端到端约 36 tok/s（按 28.5 ms/token 计）。

## 0. 结论（先读）

**阶段 A 门槛未过，按任务要求停在阶段 A，不进入阶段 B。** 在实测的多行验证
成本下，通用文本（中文长文 / 英文）无论用 K=1 还是 K=3，预期都只有
**0.70× / 0.73×（K=1）** 和 **0.65× / 0.68×（K=3）**，远低于 1.25×。
代码/对话/JSON 也只能到 0.95× 左右。因此“叠加 MTP 打到 60–80 tok/s”在当前
kernel 结构下不成立。

原因不是草稿接受率：中文/英文 K=3 每轮仍能拿到 1.78/1.87 个 token，
代码 2.63 个，并不差。也不是 MoE 专家权重带宽：按 r33 字节表，N=4 的
routed-expert 增量只有 +0.76–0.93 GB，纯字节模型只预测 1.27–1.35×。
真正的问题是 **AX8860 上多行验证的逐行算术/同步近似线性增长**：

| 验证图 | CRUN cycles | 相对 N=1 | 说明 |
|---|---:|---:|---|
| N=1（r33 `dec_loop40`，4 层子图） | 1,172,272 | 1.000× | 发布版路径 |
| N=2（真实 2 行，MoE 按 4 核约束 pad 到 4 行） | 2,759,900 | **2.355×** | 4 层同一子图 |
| N=4（真实 4 行） | 3,061,845 | **2.612×** | 与 N=2 同一专家并集 |

`verify_moe` 硬性要求行数是 4 的倍数（`rows % cores == 0`），所以 **N=2 也要
付出 4 行 MoE 的成本**；N=2→N=4 只多 9.4%（HC/GDN/QSA 的 3–4 行），MoE 部分
完全一样。因此没有“便宜的 N=2”：K=1/N=2 对 p2/p3 很低的散文略好，
K=3/N=4 对高接受率的代码/对话更好；两点的实测成本都已超过各自场景的破平点。

**即使把 MTP block、MTP head 和 host 开销全部当成 0**，只用 verify 本身：

| 场景 | K=3/N=4 verify-only ms/token | 对 28.5 ms 的比值 |
|---|---:|---:|
| 中文长文 | 34.4 | 0.83× |
| 英文 | 32.8 | 0.87× |
| 代码 | 23.3 | 1.22× |
| 对话 | 23.4 | 1.22× |
| JSON | 24.6 | 1.16× |

通用文本连“免费 MTP”都过不了 1.0×，代码/对话即使免费也只有 1.22×，仍低于
1.25× 门槛。加上真实的 MTP 成本（K=3 约 17 ms/round）后，代码/对话也回落到
0.95× 左右。

**建议**：先按 r33 的路线把单 token kernel 做到 40 tok/s；MTP 只有在多行
验证的行边际成本能降到 **<1.10×（中文 K=3）/ <1.20×（英文 K=3）** 时才值得
重启，而实测是 2.61×，差 2 倍以上。这不是接受率或 MoE 带宽能补回来的。

## 1. 阶段 A 数字表

接受率来自真实 GGUF + llama-server（x86 CPU，greedy，K=3，每段 512 token）。
成本来自 r33 发布版和本轮 CRUN。`R2/R4` 是同一 4 层子图的 verify cycles / N=1。
K=1 对应 N=2，K=3 对应 N=4；两者都受 4 行 MoE 约束，N=3 没有独立实现点
（pad 到 4 行后成本≈N=4、token 更少，被 K=1/K=3 支配，表中不列）。

| 场景 | p1 | p2 | p3 | tokens/round K=1 | tokens/round K=3 | 最好实现的 K | ms/token | 预期加速 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 中文长文 | .5664 | .1923 | .0245 | 1.566 | 1.783 | K=1 (N=2) | 40.97 | **0.696×** |
| 英文 | .6337 | .2088 | .0293 | 1.634 | 1.872 | K=1 (N=2) | 39.28 | **0.726×** |
| 代码 | .9227 | .5412 | .1649 | 1.923 | 2.629 | K=3 (N=4) | 29.82 | **0.956×** |
| 对话 | .8615 | .5179 | .2410 | 1.862 | 2.621 | K=3 (N=4) | 29.92 | **0.953×** |
| JSON lines | .8146 | .4976 | .1805 | 1.815 | 2.493 | K=3 (N=4) | 31.45 | **0.906×** |

成本模型（全部为板时，单位 ms）：

- 现状：`dec_loop40` 22.48 + `dec_head` 2.62 + host 3.4 = **28.5 ms/token**。
- verify N 行：`22.48 × R_N + 2.62`（head 的行数无关，沿用 r16m 的 role 比 1.00）。
- MTP 每步：block **1.6**（约 160 MB BF16 MTP 权重 / 120 GB/s + 小算子）+ head **2.62**
  （复用同一份 FP8 lm_head，和 `dec_head` 同量级）= 4.22 ms/步。
- host：现状 3.4 + MTP 记账/草稿链 1.0 = **4.4 ms/round**。
- round = verify + K×4.22 + 4.4；tokens/round = 1 + p1 + … + pK。

## 2. MTP 头的输入、注意力与自回归草拟

依据：vLLM `qwen4_exp/nvidia/mtp.py` 的 `Qwen4ExpMultiTokenPredictor`，
以及本 fork `llama_mtp/src/models/qwen4exp.cpp:568` 的 `graph_mtp`；两者与
GGUF `blk.40.nextn.*` 一一对应。已装 transformers 的
`qwen4_exp/modeling_qwen4_exp.py` 把 `^mtp.*` 列为
`_keys_to_ignore_on_load_unexpected`（1439/1704 行），标准 HF 前向**不执行 MTP**，
所以可执行语义要以 vLLM / llama.cpp 为准。

1. **输入有两路**：
   - 目标模型最后一层 **final mixer 之前的 4 路 HC 残差**（`n_embd_out = 4×2048 = 8192`）。
     这就是目标 decode 已有的 `res_in`/`h_nextn`，不需要额外导出。
   - **当前 token 的普通 token embedding**（2048 维）。先做
     `pre_fc_norm_embedding`，再 `fc_embedding`（H→H）；目标 hidden 先做
     `pre_fc_norm_hidden`（8192 维），再 `fc_hidden`（H→H，**四个分支共享同一矩阵**）。
     两路 concat 后等价于 GGUF 的 `nextn.eh_proj [4096,2048]`，得到每个 HC 分支的
     初始残差 `res_hc`。
   - `mtp_use_dedicated_embeddings=false`：**没有专用 embedding**，复用目标的
     `token_embd`。**PLE / n-gram 嵌入不进入 MTP**（vLLM 明确 “forces PLE off”）；
     这里说的 n-gram 是主干第 2 层的 PLE 表（`ngram_size=3`, `ple_layer_ids=[2]`），
     MTP 不使用它。
2. **MTP block 结构**：1 层 full-attention QSA（带 indexer）+ 两个 HC 模块
   （attn/ffn）+ MoE。MoE 是 256 选 8 的 routed experts + 1 个 shared expert；
   任务书里“只有 shared_expert、没有路由专家”的说法来自原始 checkpoint 里
   **可读的 23 个张量**：另外 8 个 MTP 张量在缺失的 `model-00031-of-00033`
   分片里，正好包括 `mlp.experts.gate_up_proj/down_proj`、`mlp.gate.weight` 和
   几个 HC mixer 输入矩阵。完整 GGUF `blk.40` 有全部 256 个专家，且是 BF16。
   因此本轮实测的是完整结构（也是 checkpoint index 的真实结构），不是 shared-only。
   原始 README 也写 “35B with 3B activated, plus 20B n-gram embedding and 2B MTP”
和 “MTP: 1 layer, trained with multi-steps”；2B 与完整 256 专家 + shared lm_head
一致（shared-only 会少掉约 0.8B 的 routed experts），并确认了多步草稿的训练方式。
3. **能否连续自回归草拟 2/3/4 个 token**：可以。每一步输出两个流：
   - `multi_hidden`：final mixer 之前的 4×2048，作为下一步的 hidden 输入；
   - `sample_hidden`：final mixer 之后的 2048，喂 shared lm_head 得到 argmax。
   下一步把 `multi_hidden` 和刚草拟 token 的 embedding 再喂同一个 MTP 头即可。
   `mtp_num_hidden_layers=1`，所以多步就是串行复用同一层（与
   `llama/common/speculative.cpp` 的 `draft-mtp` 一致），没有独立的第 2/3 个训练头；
   README 的 “trained with multi-steps” 也确认了训练时就是这种自回归链。
4. **它自己的 attention 要 KV**：要。它是独立的一层 full-attention QSA，有自己的
   KV/indexer cache（不是共享 10 个主干 QSA 层的 cache）。草拟每步 append 一个
   position；接受判定后按接受前缀裁剪逻辑长度，被拒绝的槽位下一轮覆盖。主干
   的 GDN/PLE/KV 则按“接受前 k 个”回退（见 §6）。

## 3. 接受率实测

原始 BF16 权重不可跑：`/data2/qsmall/models/Qwen4-35B-A3B` 的 33 个分片里
**17/19/21/23/25/27/29/31 共 8 个缺失**（index 里 211 个张量不可读，含 MTP 的
8 个专家/HC 张量）；本机也没有 CUDA torch，且 BF16 全模型约 72 GB > 48 GB 卡。
因此改用完整可跑的 NVFP4 GGUF（47.3 GB，41 个 block：0–39 主干、40 MTP；
主干 NVFP4、MTP BF16）+ x86 `llama-server`，greedy，K=3，每段 512 token。
目标量化与板包一致，MTP 精度与 checkpoint 一致；这是当前唯一可执行的实测，
和纯 BF16 target 的接受率可能有小幅差异。

命令（每段一个场景，`--spec-draft-n-max 3`）：

```sh
LLAMA_SPEC_ADAPTIVE=0 LLAMA_SPEC_PROF=1 \
  llama_mtp/build-cpu/bin/llama-server \
    -m /data2/qsmall/q4a35/hf_stage/Qwen4-35B-A3B-NVFP4.gguf \
    -c 1024 -b 256 -ub 256 -t 24 -np 1 --metrics \
    --host 127.0.0.1 --port 1810x --spec-type draft-mtp \
    --spec-draft-n-max 3 --no-warmup --no-webui
```

统计来自 `/metrics` 的 `spec_decode_num_accepted_tokens_per_pos_total`；
p1/p2/p3 分别是 position 0/1/2 的接受数 / draft rounds。原始 JSON/文本在
`build/r35/accept/{zh,en,code,dialog,json}.{json,txt,log}`。

| 场景 | steps | 生成 token | p1 | p2 | p3 | E[接受草稿] K=1 | K=2 | K=3 | K=3 平均长度 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 中文长文 | 286 | 512 | .5664 | .1923 | .0245 | .566 | .759 | .783 | 1.783 |
| 英文 | 273 | 512 | .6337 | .2088 | .0293 | .634 | .842 | .872 | 1.872 |
| 代码 | 194 | 512 | .9227 | .5412 | .1649 | .923 | 1.464 | 1.629 | 2.629 |
| 对话 | 195 | 512 | .8615 | .5179 | .2410 | .862 | 1.379 | 1.621 | 2.621 |
| JSON lines | 205 | 512 | .8146 | .4976 | .1805 | .815 | 1.312 | 1.493 | 2.493 |

结论：代码/结构化输出接受率高（p1 0.92，K=3 2.63 token/round），但它们
本来就不是瓶颈；通用文本 p1 0.57–0.63，已经足以覆盖一个 draft 的成本，
问题仍然是 verify 太贵。

## 4. 验证成本：字节模型 + CRUN 实测

### 4.1 先用 r33 字节表算

- routed expert 全 bank：**18,119.52 MB**；每层每专家
  `18,119.52/(40×256) = 1.769 MB`。
- 一行 top-8：`8×40×1.769 = 566 MB`（r33 发布版 MoE gather 实测 574.3 MB，含 6% 开销）。
- 专家并集（512-token 轨迹上的 top-8 union，单位：专家/层）：

| 场景 | N=1 | N=2 | N=3 | N=4 | N=2 routed 增量 | 纯字节 R(N=4) |
|---|---:|---:|---:|---:|---:|---:|
| 中文长文 | 8 | 12.03 | 15.52 | 18.72 | +289 MB | 1.277× |
| 英文（用中文代理） | 8 | 12.03 | 15.52 | 18.72 | +289 MB | 1.277× |
| 代码 | 8 | 12.91 | 17.16 | 21.09 | +352 MB | 1.338× |
| 对话（用 table 代理） | 8 | 13.34 | 18.06 | 21.54 | +383 MB | 1.350× |
| JSON（用 table 代理） | 8 | 13.34 | 18.06 | 21.54 | +383 MB | 1.350× |

r33 发布版总 DDR 流量 2,776.3 MB（read+write）。即使 N=4 把所有专家并集都算上，
纯字节也只到 **1.27–1.35×**；这是 MTP 能成立的前提，但实测远不止。

### 4.2 N=2/N=4 CRUN 实测

同一 4 层真实权重子图、真实 256-expert 路由、scratch state、4 核。
N=2 的 MoE 必须 pad 到 4 行（`verify_moe` 的 `row_count % cores == 0`），
但专家并集仍按 2 个真实行计算；N=4 的两个重复行只用于让行数满足 4 的倍数。
两者的 routed-expert 并集相同，所以 N=2→N=4 的差只来自 HC/GDN/QSA/PLE 的第 3–4 行。

| 运行 | 行数 | CRUN cycles | 相对 N=1 | 峰值 RSS | 产物 |
|---|---:|---:|---:|---:|---|
| N=1（r33 `dec_loop40`，`--blocks 1`） | 1 | 1,172,272 | 1.000× | 29.2 GiB | `build/r35/work/base1` |
| N=2（2 真实行，MoE pad 4） | 2 | 2,759,900 | **2.355×** | 27.0 GiB | `build/r35/work/v2_run2` |
| N=4（4 行） | 4 | 3,061,845 | **2.612×** | 27.0 GiB | `build/r35/work/v4_run2` |

说明：

- 第一次运行用 `RLIMIT_AS=30 GiB` 失败，是因为模拟器要一次性分配
  19.8 GB DDR 镜像 + 19.8 GB 权重 mmap，虚拟地址空间超过 30 GiB；这不是物理
  RSS 超限。改为只监控/proc VmHWM（上限 30 GiB）后通过，峰值 27.0 GiB。
- N=2 和 N=4 只差 9.4%，因为 MoE 的 4 行成本两者都付了。**N=2 也要付 4 行 MoE 的成本**；
  它只比 N=4 便宜 9.4%，没有“便宜的最小 round”。
- probe 只用于周期，不做数值验收：它的入口是 `state_active=1`、
  `query_count=2/4` 的窗口中段，row0 的 logits 不应拿来和 token-0 的 1 行参考比。
  阶段 B 必须重新做 cos≥0.999 / 两遍逐比特的数值验收。
- 该 probe 还没有导出“每行状态快照”（`state_rows_out`）；真实 verify 还要多写
  N 份 GDN/conv/PLE 状态。另外 probe 的 `rows>1` 走了 `Q38_FRESH_PREFILL=1`
  快路径，GDN 根本不读 prior state；真实 verify 必须从中段 state 继续，成本更高。
  因此 **2.61× 是真实 verify 的下界，不是上界**。

### 4.3 为什么 2.35×：r33 阶段归因

r33 `dec_loop40` 的 CORE-0 union 占比（§2）：

| 阶段 | CORE-0 % | N=2 时的行为 | 大致增量 |
|---|---:|---|---:|
| state_scratch | 29.4 | 每行 select/scatter 一份 | +29 pp |
| gdn_proj | 26.0 | 权重共享，M=2 算术翻倍 | +8–10 pp |
| hc_read | 24.8 | M=2 算术翻倍 | +12 pp |
| qsa | 13.2 | 2 个 query，cache 共享 | +7 pp |
| moe_compute | 12.3 | pad 到 4 行 → 4× 小算子 | +37 pp |
| moe_gather | 19.4 | 并集只 +5–13% 字节 | +3 pp |
| router_shared | 10.1 | 4 行 shared/路由 | +5 pp |
| gdn_core + oproj | 19.2 | 逐行 recurrence，2× | +19 pp |

合计约 +120%，与实测 2.35× 一致。**MoE 字节只占 21%，而逐行小算子/同步占大头**；
所以“读一次权重、多行摊薄”在 AX8860 上并没有发生。r33 的 state-scratch 移除会同时降低 N=1 和 N=2 的绝对时间；按上面的占比，
N=2 的 copy 量也翻倍，所以 N=2/N=1 的比值反而略升到约 2.5×。它能省绝对毫秒，
但不能把 MTP 拉过 1.25×。（占比取自 40 层 profile，4 层子图里 PLE 等阶段占比
会略有不同，结论不受影响。）

## 5. 破平点与门槛判定

现状 28.5 ms/token。一轮 `K` 个草稿、`N=K+1` 行的破平条件是：

```
28.5 × (1 + Σp)  >  22.48 × R_N + 2.62 + K×4.22 + 4.4
```

即 `R_N < (28.5×T − 2.62 − K×4.22 − 4.4) / 22.48`：

| 场景 | T (K=1) | 需要 R2 (K=1) | 实测 R2 | T (K=3) | 需要 R4 (K=3) | 实测 R4 |
|---|---:|---:|---:|---:|---:|---:|
| 中文长文 | 1.566 | < 1.49 | 2.35 | 1.783 | < 1.11 | 2.61 |
| 英文 | 1.634 | < 1.57 | 2.35 | 1.872 | < 1.20 | 2.61 |
| 代码 | 1.923 | < 1.94 | 2.35 | 2.629 | < 1.56 | 2.61 |
| 对话 | 1.862 | < 1.86 | 2.35 | 2.621 | < 1.49 | 2.61 |
| JSON | 1.815 | < 1.80 | 2.35 | 2.493 | < 1.43 | 2.61 |

**通用文本要过 1.25×，需要 R4 ≤ 1.11/1.20；实测 2.61，差 2.2–2.4 倍。**
代码/对话要过 1.25×，需要 R4 ≤ 1.56/1.49；实测 2.61，差 1.7 倍。
即使把 MTP block/head/host 全部置零，只留 verify+head，通用文本也需要
R4 ≤ 2.14/2.26；实测 2.61，仍然过不了。

任务门槛写的是“通用文本预期 ≥1.25× 才进阶段 B”。本轮通用文本最好 0.73×，
**不达标，停**。

## 6. 如果将来重启：状态回退设计（本轮未实现）

现有 host 已经有决策/回退骨架（`llama_mtp/ggml/src/ggml-axera/models/qwen4exp/qwen4exp_mtp.h`，
以及 `tests/test-mtp-round.cpp`），kernel 侧也有 4 行 verify 的雏形
（`qwen38_fn/verify.py` 的 `verify_chain_value`、`layered_decode_r12.py` 的
`r12_verify4_layers_value`）。真要实现时按下面的语义：

- **接受判定**：row 0 = 上一轮采样 token，row j = draft[j-1]；`accept =
  longest prefix(draft[j] == target[j])`；bonus = `target[accept]`。
- **GDN recurrent state**：每行导出 state/conv 快照（`state_rows_out` /
  `q_conv_rows_out`），accept 后把 `snapshot[accept]` 拷回 live；拒绝行的
  state 丢弃。这是逐行 DDR 写，不是权重读，成本必须进 verify 预算。
- **PLE state**：同样按行快照；PLE 在 layer 2 入口，只需在 4 行路径上多导
  一份 9×8192 BF16。
- **QSA KV/indexer**：append-only。接受 k 个后把 `tok_hist/pos_hist/kv_length`
  裁到 `commit_cell = c0 + accept + 1`；被拒绝的槽位不回拷，下一轮直接覆盖。
  pooled block 在下一轮按裁剪后的前缀重算。
- **HC**：纯逐行 activation，无跨 token 状态，不需要回退。
- **host 开关**：`GGML_AXERA_Q4E_MTP=1` 默认关；关闭时必须走现有发布版路径，
  逐比特一致。x86 先用真实 loader 跑通，再上板。
- **N 的取值**：现有 `parse_verify` 把 rows 硬编码成 4（`qwen4exp_layers.cpp:254`），
  `verify_moe` 也要求 4 的倍数。若要做 N=2，需要同时改 manifest、host plan
  和 MoE tile；在本轮实测里 N=2 对低 p2/p3 散文略好、对代码/对话更差，
  但两者都过不了门槛。

## 7. 复现与产物

```sh
# N=1 基线（r33 发布版，4 层子图）
/data/junda/work/npu-up/.venv/bin/python3 build/r33/tools/run_loop40_candidate.py \
  --blocks 1 --out build/r35/work/base1

# N=2 / N=4 真实 MoE 成本点（物理 RSS 监控，不用 RLIMIT_AS）
/data/junda/work/npu-up/.venv/bin/python3 build/r35/run_verify4_real.py \
  --rows 2 --blocks 1 --case build/r35/case_verify2 \
  --out build/r35/work/v2_run2 --rss-limit-gib 0
/data/junda/work/npu-up/.venv/bin/python3 build/r35/run_verify4_real.py \
  --rows 4 --blocks 1 --case build/r35/case_verify4 \
  --out build/r35/work/v4_run2 --rss-limit-gib 0

# 接受率（每个场景单独跑；脚本只起一个 server 进程）
/data/junda/work/npu-up/.venv/bin/python3 build/r35/accept_run.py zh --port 18100

# 汇总表（参数为实测 R2/R4）
/data/junda/work/npu-up/.venv/bin/python3 build/r35/gate_model.py \
  --r2 2.3548 --r4 2.6119
```

产物：

- `build/r35/work/base1/run.json`、`build/r35/work/v2_run2/run.json`、
  `build/r35/work/v4_run2/run.json`
- `build/r35/accept/*.json`、`*.txt`、`*.log`
- `build/r35/gate_report.txt`（本报告 §1/§5 的机器生成版本）
- `build/r35/verify4_real_probe.py`、`run_verify4_real.py`、`gate_model.py`、
  `accept_run.py`

## 8. 未做 / 边界

- 阶段 B 的 `dec_verifyN`、`dec_mtp`、`dec_head` 多行、`GGML_AXERA_Q4E_MTP`
  开关、x86 真实 loader、`BOARD_REQ.r35.md` **均未开始**；按门槛要求停。
- 接受率不是 BF16 target：原始 BF16 checkpoint 缺 8 个分片、无 CUDA torch，
  只能用完整 NVFP4 GGUF（target NVFP4 + MTP BF16）。这不影响结论的方向：
  接受率已经足够高，瓶颈是 verify 成本；即使接受率再高 20%，中文 K=3 也只有
  0.78× 左右。
- N=2/N=4 probe 只做周期，不做数值验收；真实 verify 还要加上每行状态快照和
  prior-state 读取（probe 走了 fresh-prefill 快路径），成本只会比 2.61× 更高。
- 未上板、未 ssh、未 reboot、未做任何驱动操作；kernel 未推 origin；host 未改代码。
