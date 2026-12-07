# ggml-axera 双后端第 1 步（a1）：运行时接口、AXCL 骨架与设备内存访问分类

## 结论

- **运行时接口已抽出。** `core/ax_rt.h` 是唯一的设备运行时边界：生命周期、`alloc/free`、`map`、`sync_to_device`、`sync_from_device`、`copy_d2d`、`fill`、engine 装载/IO/绑定/执行/亲和性都在这里。全仓库除 `core/ax_rt_native.cpp` 外不再包含或直接调用 `AX_SYS_*` / `AX_ENGINE_*`；AXCL 头只出现在 `core/ax_rt_axcl.cpp` 和 x86 链接桩里。原本在 `tools/cosy-tts/cosy-tts.cpp` 里独立调用 SDK 的 CosyVoice3 NPU 包装也已改走同一接口。
- **板端原生实现保持原语义。** `map()` 返回原 CMM 虚拟地址，`sync_to_device` / `sync_from_device` 仍分别对应 `AX_SYS_MflushCache` / `AX_SYS_MinvalidateCache`；engine 调用沿原来的 `CreateHandle -> SetAffinity -> CreateContext -> GetIOInfo -> RunSync` 顺序。异步 Task-ID 路径保留原 `RunAsync` 参数、`u64Reserved[0] = 1`、失败回退 `RunGroupIOAsync` 和 `RunSync` 的逻辑。
- **AXCL 骨架可编译。** shadow 缓冲 + 显式 H2D/D2H/D2D 的逻辑已写全，x86 用 `sdk090_inc` 头文件和链接桩编过；本轮没有真卡执行。`GGML_AXERA_RT=native|axcl` 已接入。
- **样板模型是 `qwen35_whole`。** 它的 host 访问已全部走 `map()/sync_*`；x86 主机门禁通过。
- **分类规模：874 条原始 `.vir` 引用 = 605 条真正的 host 数据访问 + 77 条只做绑定/指针计算 + 192 条 cache 维护。** 605 条中：A 172、B 23、C 168、D 169、E 73。E 类最贵，集中在 `qwen35_moe_sgl`（30）、`gdn_mtp`（28）、`gdn_state`（9，全部在 verify）、`qwen35_whole`（6）。
- **最咬人的三个量：** ① 稠密 GDN 每 token 的 attention mask H2D，在 256K 上下文下最大约 512 KiB/token；② 27B 递归状态一次 153.9 MB、35B 递归状态约 61 MB，若每页/每轮做 host 快照会直接吃掉几十毫秒；③ 35B/MTP 的 kernel 间状态交换和 MTP KV 尾部搬运是 E 类主成本，必须尽量留在卡上做 D2D。
- **建议先打通的顺序：** `qwen35_whole`（0.8B/2B）→ `llama_dense` / `qwen3` 这类单 prefill + 标准输出头的稠密模型 → `qwen35_whole` 4B/9B（长上下文 mask）→ 27B（4 个 decode group + MTP）→ 35B-A3B（MoE、分桶 decode、MTP chain、状态交换）→ ViT/ASR/TTS/Vox（按图像/帧/音频块，彼此独立，可最后并行）。
- **门禁：** x86 host tests 全过；AXCL x86 target 编译过；aarch64 原生交叉编译过，产物是 `build-aarch64-a1/bin/llama-completion`。本轮按规则不上板，所以 `tests/ci` 的板端 md5 基线未执行；涉及 `core/`、`ops/`、backend 和 CMake 的改动会选中全部板端用例，清单见门禁一节。

---

## 1. 本轮交付

### 1.1 运行时接口

新增：

- `ggml/src/ggml-axera/core/ax_rt.h`
- `ggml/src/ggml-axera/core/ax_rt_native.cpp`
- `ggml/src/ggml-axera/core/ax_rt_axcl.cpp`
- `ggml/src/ggml-axera/core/axcl_stubs.cpp`

接口要点：

| 能力 | 接口 |
|---|---|
| 进程生命周期 | `init()`、`shutdown()`、`backend_name()`、`copy_backend()` |
| 设备内存 | `alloc(memory*, bytes, alignment, cached, tag)`、`free()` |
| host 访问 | `map()`、`sync_to_device(range)`、`sync_from_device(range)`、`copy_d2d()`、`fill()` |
| engine | `load_from_mem()`、`destroy()`、`create_context()`、`get_io_info()`、`set_affinity()`、`get_affinity()`、`run_sync()` |
| 异步 | `async_enabled()`、`async_batch_*`；AXCL 返回 false，调用方走同步 |

`memory` 同时携带 `host`（native CMM VA / AXCL shadow）、`dev`（AXCL device token）、`phy`（native 物理地址）、`size`、`cached`、`owned`、`shadow`。`io_buffer` 携带 `phyAddr`、`pVirAddr`、`nSize`、`bytes`、`pDevAddr`、`owner`、`offset`，所以模型侧不再需要知道 SDK 的 `AX_ENGINE_IO_BUFFER_T`。

`ggml_backend_axera_buffer_context` 的 host 访问统一为：

```cpp
void * map(size_t off = 0) const;
void   sync_to_device(void * p, size_t n) const;
void   sync_from_device(void * p, size_t n) const;
```

native 下 `sync_*` 是原来的 flush/invalidate；非 cacheable CMM 的 `nc` 只在 copy backend 上真正拷贝。

### 1.2 AXCL 骨架

- 初始化顺序按实验程序：`axclInit("") -> axclrtSetDevice(0) -> axclrtCreateContext -> axclrtSetCurrentContext -> axclrtEngineInit(AXCL_VNPU_DISABLE) -> axclrtCreateStream`。
- 每个 `memory` 分配一个 device buffer 和一个 host shadow；`map()` 返回 shadow。
- `sync_to_device` / `sync_from_device` 用 `axclrtMemcpy` H2D / D2H。
- `copy_d2d` 用 stream 上的 `axclrtMemcpyAsync(D2D)`，失败回退 `axclrtMemcpy(D2D)`；完成后把 destination shadow 同步回来，避免之后一次大范围 H2D 用旧 shadow 覆盖 D2D 结果。
- `fill` 同时 memset shadow 和 `axclrtMemset` device。
- engine 装载、IO 查询、`CreateIO`、`SetInput/OutputBufferByIndex`、`Execute`、亲和性均已按 `axclrtEngine*` 写全。
- 本轮不启用 AXCL 异步；`async_enabled()` 返回 false，调用方退回同步。

### 1.3 CMake

`ggml/CMakeLists.txt` 和 `ggml/src/ggml-axera/CMakeLists.txt` 新增：

```cmake
set(GGML_AXERA_RT "native" CACHE STRING ...)
set(GGML_AXERA_AXCL_INCLUDE_DIR "" CACHE PATH ...)
set(GGML_AXERA_AXCL_LIB_DIR "" CACHE PATH ...)
option(GGML_AXERA_AXCL_STUBS "..." ON)
```

- `GGML_AXERA_RT=native`：链接 BSP 的 `ax_engine` / `ax_interpreter` / `ax_sys`。
- `GGML_AXERA_RT=axcl`：包含 AXCL SDK 头；`GGML_AXERA_AXCL_STUBS=ON` 时链接 x86 桩，否则按 `GGML_AXERA_AXCL_LIB_DIR` 找 `axcl_rt` / `axcl_engine`。

### 1.4 样板模型

`models/qwen35_whole/qwen35_whole.cpp` 的 `vir` 与 flush/invalidate 已全部改为 `map()/sync_*`。包括：

- prefill 页头 `mpr` 行号写入；
- 每个 prefill call 之间的 `head_on` / `topk` 标志；
- decode 最后一个 group 的 merged-head 标志；
- prefill 页尾 logits 的 D2H 与行拷贝。

`qwen35_whole` 是单 prefill kernel 的稠密模型，适合作为第一个 AXCL 样板；其余模型本轮只完成 SDK 调用替换，host 访问仍然通过 `map()` 保持 native 原样。

### 1.5 ggml-axera 之外的直接 SDK 用户

`tools/cosy-tts/cosy-tts.cpp`（CosyVoice3 的 `npu_model`，服务端和 `llama-tts` 都会链接）原先自行包含 `ax_engine_api.h` / `ax_sys_api.h` 并直接调用 15 个 SDK 函数。本轮把它也改成 `core/ax_rt.h`：

- 装载/上下文/IO 查询/执行/销毁 → `rt::load_from_mem` / `create_context` / `get_io_info` / `run_sync` / `destroy`；
- CMM 申请/释放 → `rt::alloc` / `free`；`set_input` 的 flush、`run()` 前后的输出 flush/invalidate → `sync_to_device` / `sync_from_device`；
- 初始化从手写 `AX_SYS_Init` + `AX_ENGINE_Init` 改为 `rt::init()`。

native 上调用序列与原来一致；AXCL 上同一份代码自动变成 shadow + H2D/D2H。`io_meta` 因此补了 `eLayout` 和可选的 `pStride`，只为保留该工具的 IO 诊断输出，不影响 ggml-axera。

---

## 2. 门禁与构建结果

### 2.1 x86 host 门禁

命令：

```sh
cd /data/junda/work/llama_axcl
sh ggml/src/ggml-axera/tests/run-host-tests.sh
```

结果：

| 测试 | 结果 |
|---|---|
| `test-seqstate`：200 seeds × 400 ops，含 rewind / pagination / replay / verify | `OK: 200 seeds x 400 ops` |
| `test-kv-state` | `PASS` |
| `test-patch-embed` | `OK`（各 H/CP/width/frames 组合的相对误差在既有范围） |
| `test-affinity` | `PASS` |

### 2.2 AXCL x86 编译

命令：

```sh
cmake --build build-x86-axcl-a1 --target ggml-axera -j16
```

结果：`Built target ggml-axera`。配置使用：

```text
GGML_AXERA_RT=axcl
GGML_AXERA_AXCL_INCLUDE_DIR=/data2/qsmall/q4a35/sdk090_inc
GGML_AXERA_AXCL_STUBS=ON
```

编译告警里仍有一些既有的 `-Wcast-qual` / `-Wunused-parameter` / `%u` 与 `size_t` 不匹配，都是原代码已有或本轮机械替换暴露的告警，未改变语义。

### 2.3 aarch64 原生交叉编译

工具链与 BSP：

```text
/data/junda/opt/arm-gnu-toolchain-13.2.Rel1-x86_64-aarch64-none-linux-gnu
/data/junda/work/ax8860_bsp/arm64_glibc
```

配置要点：

```text
CMAKE_SYSTEM_NAME=Linux
CMAKE_SYSTEM_PROCESSOR=aarch64
BUILD_SHARED_LIBS=OFF
GGML_NATIVE=OFF
GGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16
GGML_OPENMP=OFF
GGML_AXERA=ON
GGML_AXERA_RT=native
GGML_AXERA_BSP_DIR=/data/junda/work/ax8860_bsp/arm64_glibc
```

命令与结果：

```sh
cmake --build build-aarch64-a1 --target llama-completion -j16
```

产物：

```text
build-aarch64-a1/bin/llama-completion
ELF 64-bit LSB executable, ARM aarch64
NEEDED: libax_engine.so libax_interpreter.so libax_sys.so
```

可直接交给主会话上板做逐比特回归。

同一工具链下还验证了改走 `ax_rt` 的 CosyVoice3 包装：

```sh
cmake --build build-aarch64-a1 --target cosyvoice3-core -j16   # Built target cosyvoice3-core
cmake --build build-aarch64-a1 --target llama-tts -j16          # Built target llama-tts (传递链接 ggml-axera 的 rt 符号)
```

这说明 `tools/cosy-tts` 在 native 上没有残留的 SDK 符号依赖，`ggml` 的传递链接足以提供 `axera::rt`。

### 2.4 未执行的板端门禁

按任务硬规则，本轮不上板、不 ssh、不 reboot、无驱动操作，因此以下没有执行：

- `tests/ci/board.sh` 的板端用例；
- `golden.txt` 的 `det=1` md5 基线；
- 真卡 AXCL 运行。

由于本轮改了 `core/`、`ops/`、backend 文件和 CMake，`tests/ci/select.sh` 会选中：

- `pr`：`q08b q08bi npu1 ocr cpm5 hymt18 emb06 asr06 tts06 vox cosy cpmv47i q36 vl30i`
- `full`：再追加 `q9b q27 q27i hymt30`

上板回归时必须全部过；其中 `det=1` 用例必须逐字节/逐 md5 与 `golden.txt` 一致。

---

## 3. 分类口径

扫描对象是重构前的 `5fc4da3` 树，范围 `ggml/src/ggml-axera`。先抓所有 `.vir` / `->vir` 引用，再按所在函数和语句语义分类：

- **A 加载期一次性**：权重、bank、表、rope table、量化/转换、打包写入；加载完成后不再重复。
- **B 每请求一次**：状态清零、reset、slot/状态保存/恢复、上下文 checkpoint、MTP KV 尾部。
- **C 每个 prefill 页/批**：页输入、位置、嵌入 gather、动态索引、页尾 logits 取回。
- **D 每个 decode token**：token 输入、位置、mask、标量、hidden 回读、logits/topk 取回。
- **E 每次 kernel 调用之间**：host 在两个 NPU kernel 之间读/改设备数据；AXCL 上最贵。
- **N 只绑定/算指针**：`axera_io(...)`、地址区间判断、`lower_bound` 等，不产生数据搬运。
- **M cache 维护**：flush / invalidate 本身；它们不是数据访问点，但决定 AXCL 上变成 H2D/D2H 的次数。

统计结果：

```text
原始引用 874
  = 数据访问 A+B+C+D+E 605
  + 绑定/指针 N 77
  + cache 维护 M 192

A 172   B 23   C 168   D 169   E 73
```

说明：

- 这是静态代码分类，不是板端动态计数；一个宏/循环里的多处写入可能对应一次实际批量拷贝，反之一次 `memcpy` 也可能跨多个页。报告给出的是**改造工作量和 PCIe 量级**，不是最终性能计数器。
- 当前 `axera-dev` 树没有 `models/qwen4exp`。任务背景里“qwen4exp 106 处”来自旧分支/旧扫描；本表只统计当前树存在的文件。
- 逐文件表的 `raw = N+M+A+B+C+D+E`。共享文件（`ops/`、`core/`）会被多个模型复用，不能简单按模型相加。

---

## 4. 全局 A–E 分类与 AXCL 做法

| 类 | 处数 | 每次字节量级 | 频率 | AXCL 上做法 | 预估 PCIe 成本 |
|---|---:|---|---|---|---|
| A 加载期 | 172 | 4 B～1 GiB/bank；整模型 1.2～20.5 GB | 进程/模型一次 | 大块 H2D；按 bank/pack 合并，避免逐 tensor 小拷贝；必要时先 host 打包再一次性 H2D | 尽量 100～300 次 H2D；18.2 GB / 4.95 GB/s ≈ 3.7 s 下限，实际 60 s 主要是转换 |
| B 每请求/快照 | 23 | dense 状态 6.4～153.9 MB；MTP KV 0.5～1 GB；reset 1 KB～1 MB | 每请求、每页 checkpoint、每次 MTP 尾 | 能在卡上保留就保留；必须 host 可见时 D2H；同一卡内两份状态用 D2D | 154 MB D2H ≈ 38 ms；512 MB ≈ 128 ms；D2D 154 MB ≈ 25 ms |
| C 每页/每批 | 168 | x 页 0.5～2.6 MB H2D；positions 3～4 KB；输出行 4～10 KB/行 | 每 256 token 页 | x + positions 一次 H2D；KV/state 留卡；只 D2H 请求的 logits 行 | 2～4 次/page；2～3 MB/page，约 0.5 ms 大块 + 事件开销 |
| D 每 token | 169 | x 2～10 KB；positions 12 B；mask 8～512 KB；hidden 2～10 KB；topk 8 KB 或 logits 0.95 MB | 每 token | x/positions/mask H2D；hidden/topk D2H；mask 尽量改成卡上生成或只更新尾部 | 6～10 次/token；40 KiB～1.6 MiB/token；小拷贝主要受事件延迟限制 |
| E kernel 之间 | 73 | 标志 4 B；hidden 4～60 KB；状态 60～154 MB；MTP KV 0.5～1 GB | 每 verify、每 MTP 轮、每状态交换 | 中间量留卡；卡内状态交换用 D2D；只有 4 B 控制字走 H2D | 每轮 1～30 次事件；大状态 D2D 10～80 ms；4 B 标志约 0.02～0.07 ms/次 |

参考吞吐（旧 AXCL 实验的 pinned 测量，只作量级）：

```text
H2D  pinned ~4.95 GB/s
D2H  pinned ~4.02 GB/s
D2D  ~6.28 GB/s
单次 run/wrapper 额外开销 ~0.071 ms
```

真卡 PCIe 本轮没有测；上面的时间只用来说明哪一类会成为瓶颈。

---

## 5. 逐文件分类表

路径省略前缀 `ggml/src/ggml-axera/`。`N` 是绑定/指针，`M` 是 cache 维护，`A/B/C/D/E` 是数据访问。

| 文件 | raw | N | M | A | B | C | D | E |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `models/qwen35_moe_sgl/qwen35_moe_sgl.cpp` | 150 | 24 | 28 | 25 | 8 | 17 | 18 | 30 |
| `ops/ops.cpp` | 123 | 0 | 43 | 12 | 0 | 2 | 66 | 0 |
| `models/voxcpm2/vox_acoustic.cpp` | 91 | 0 | 39 | 9 | 6 | 9 | 28 | 0 |
| `ops/gdn_mtp.cpp` | 50 | 5 | 6 | 0 | 1 | 10 | 0 | 28 |
| `ops/gdn_state.cpp` | 45 | 8 | 6 | 1 | 3 | 12 | 6 | 9 |
| `models/lightnav/lightnav_vit_full.cpp` | 36 | 0 | 3 | 27 | 0 | 6 | 0 | 0 |
| `models/qwen3vl4b/qwen3vl4b_vit_full.cpp` | 36 | 0 | 3 | 27 | 0 | 6 | 0 | 0 |
| `models/qwen3vl4b/qwen3vl4b.cpp` | 32 | 3 | 6 | 1 | 0 | 18 | 4 | 0 |
| `models/lightnav/lightnav.cpp` | 30 | 2 | 5 | 1 | 0 | 18 | 4 | 0 |
| `models/moe_gqa/moe_gqa.cpp` | 30 | 2 | 5 | 1 | 0 | 18 | 4 | 0 |
| `models/qwen3_tts/qwen3_tts.cpp` | 30 | 7 | 6 | 8 | 0 | 0 | 9 | 0 |
| `models/llama_dense/llama_dense.cpp` | 26 | 0 | 9 | 3 | 0 | 9 | 5 | 0 |
| `models/qwen3/qwen3.cpp` | 25 | 1 | 4 | 5 | 0 | 7 | 8 | 0 |
| `models/phase_dense/phase_dense.cpp` | 22 | 0 | 6 | 3 | 3 | 5 | 5 | 0 |
| `models/qwen35_fused/qwen35_fused.cpp` | 18 | 3 | 3 | 4 | 0 | 0 | 8 | 0 |
| `models/minicpmv4_7/minicpmv4_7_vit.cpp` | 17 | 1 | 1 | 13 | 0 | 2 | 0 | 0 |
| `core/quant.cpp` | 14 | 0 | 5 | 9 | 0 | 0 | 0 | 0 |
| `models/qwen35_whole/qwen35_whole.cpp` | 13 | 1 | 6 | 0 | 0 | 0 | 0 | 6 |
| `models/q3vl30/q3vl30_vit_full.cpp` | 12 | 0 | 1 | 3 | 0 | 8 | 0 | 0 |
| `models/minicpm_ocr/minicpm_ocr_vit_full.cpp` | 10 | 1 | 1 | 3 | 0 | 5 | 0 | 0 |
| `models/qwen35_vit/qwen35_vit_full.cpp` | 10 | 0 | 1 | 7 | 0 | 2 | 0 | 0 |
| `core/runtime.cpp` | 8 | 4 | 1 | 3 | 0 | 0 | 0 | 0 |
| `models/qwen35_vit/qwen35_vit.cpp` | 8 | 0 | 0 | 1 | 0 | 6 | 1 | 0 |
| `core/params.cpp` | 7 | 4 | 0 | 3 | 0 | 0 | 0 | 0 |
| `models/qwen3_asr/qwen3_asr.cpp` | 7 | 2 | 2 | 0 | 0 | 3 | 0 | 0 |
| `models/qwen3_tts/codec.cpp` | 7 | 1 | 1 | 1 | 1 | 0 | 3 | 0 |
| `ggml-axera-buffer.cpp` | 5 | 3 | 1 | 0 | 1 | 0 | 0 | 0 |
| `ops/llm.cpp` | 5 | 0 | 0 | 0 | 0 | 5 | 0 | 0 |
| `core/runtime.h` | 2 | 2 | 0 | 0 | 0 | 0 | 0 | 0 |
| `ops/gdn_bank.cpp` | 2 | 0 | 0 | 2 | 0 | 0 | 0 | 0 |
| `models/qwen38_27b/qwen38_27b.cpp` | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| `ops/gdn_bank.h` | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| `ops/llm.h` | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| **合计** | **874** | **77** | **192** | **172** | **23** | **168** | **169** | **73** |

A 类的热点函数：ViT 权重转换（`lightnav_vit_full`、`qwen3vl4b_vit_full` 各 17 处）、35B MTP 初始化（14）、`minicpmv4_7` 权重（7）、`quant.cpp` 行量化（6）。

B 类的热点：35B `seq_state_load` / `seq_verify_peek`、`gdn_state::state_load`、VoxCPM2 的三种 reset、`phase_dense` 的状态保存/恢复、`buffer_clear`。

C 类的热点：`lightnav` / `moe_gqa` / `qwen3vl4b` 的 prefill 页打包（各 15）、`gdn_state::prefill_pages`（11）、`gdn_mtp` 的 prompt（10）、`llama_dense` prefill（8）、35B prefill（7）。

D 类的热点：`ops.cpp` 的 `output_head::run`（28）、35B verify（11）、VoxCPM2 `res_post_step`（11）、`qwen3` decode（8）、`qwen35_fused` decode（8）、`output_head::finish_merged_decode`（8）、`prepare_merged_topk`（7）、`gdn_state::decode`（6）。

---

## 6. E 类明细：kernel 之间的 host 触碰

E 类共 73 处：

| 文件/函数 | 处数 | 典型数据 | 能否留在卡上 |
|---|---:|---|---|
| `qwen35_moe_sgl::compute_mtp` | 29 | MTP 输入 `h`（4 KB）、embedding row、候选/验证结果、KV 页 | 大部分可以；只有最终 logits/topk 和跨请求状态需要 D2H |
| `gdn_mtp::compute` | 28 | `e/h` 行、CS/mask、prompt K/V 写入 MKV、MTP KV tail | row 级小数据可合并；prompt K/V 可改成卡内 D2D 或让 kernel 直接写 KV |
| `gdn_state::verify` | 9 | 4 行 hidden 40 KB、VCS/VPN 小量、VMASK（256K 上下文下 2 MB）、状态快照 | hidden 必须 D2H；mask/状态快照应留卡或 D2D |
| `qwen35_whole::prefill` | 4 | 页头行号 4 B/行、head 标志 4 B、页尾 logits 行 | 行号/标志可以做成卡上控制块；页尾 logits 必须 D2H |
| `qwen35_whole::seq_run_decode` | 2 | 每 token 两个 4 B merged-head 标志 | 应改成一次 H2D 一个小控制块，或干脆让 kernel 自己判断最后一个 group |
| `qwen35_moe_sgl::assign` | 1 | delta/状态绑定 | 可留卡 |

E 类里最贵的具体项：

1. **35B `states_swap` / 状态快照**：递归状态约 **61 MB**（30 层 × 2 MB），一次 host 往返就是 15 ms 量级（D2D）到 30 ms（D2H+D2D）。如果每次 verify 或每次状态切换都做，收益会被吃掉。
2. **27B 状态快照**：递归状态 **153,944,064 B**，一次 D2H 约 38 ms；27B 的解码本身才 73 ms/token。必须优先改成“卡上快照 + D2D”。
3. **MTP KV**：27B MTP KV 1 GB，35B MTP KV 512 MB；状态保存/恢复和 prompt KV 追赶如果走 host，代价是几十到几百毫秒。
4. **4 B 控制字**：qwen35_whole 的 merged-head 标志每 token 两次；AXCL 上单次 H2D 的固定开销约 0.02～0.07 ms，两次就接近 0.1～0.15 ms，相对 decode 仍可见。应合并为一个结构或让 kernel 读一个 `last_call` 标志。

---

## 7. 按模型汇总

下面的“每 token/每页字节”是 host↔device 的估算，不含 NPU 权重读取和卡内 D2D；假设输出头走 topk 路径（8 KB）而不是完整 logits（约 0.95 MiB）。实际值随上下文、是否 MTP、是否请求 logits 变化。

### 7.1 Qwen3.5-9B / 4B / 2B / 0.8B（`qwen35_whole`）

| 尺寸 | H | 上下文 | 加载 H2D（权重 + KV 零化 + 状态） | 每页 x/pos | 每 token 基础 | 每 token 完整 logits | 页状态快照 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 9B | 4096 | 262144 | ≈ 3.9 GiB | 2 MiB + 3 KB | ≈ 536 KiB | ≈ 1.48 MiB | 6.4 MB |
| 4B | 2560 | 16384 | ≈ 3.9 GiB | 1.25 MiB + 3 KB | ≈ 50 KiB | ≈ 1.01 MiB | 51.5 MB |
| 2B | 2048 | 16384 | ≈ 2.0 GiB | 1 MiB + 3 KB | ≈ 48 KiB | ≈ 1.00 MiB | 19.5 MB |
| 0.8B | 1024 | 16384 | ≈ 1.4 GiB | 0.5 MiB + 3 KB | ≈ 44 KiB | ≈ 0.99 MiB | 19.5 MB |

- 加载 H2D = prefill bank + lm_head + ViT 权重，再加 KV 零化（9B 1 GiB；4B 512 MiB；2B/0.8B 192 MiB）和递归状态（9B 6.4 MB；4B 51.5 MB；2B/0.8B 19.5 MB）。
- 每 token 的大头是 **mask**：256K 上下文下 9B 约 512 KiB/token；16K 上下文下约 32 KiB/token。
- 每页的 host 输入是 `x`（`2*PG*H`）+ positions（3 KB）+ 页元数据；输出只 D2H 请求的行。页边界若做 checkpoint，再加 B 类的状态快照。
- 9B 的 `b3_kv` 为 1 GiB（1 MiB/page）；4B 为 512 MiB（1 MiB/page）；2B/0.8B 为 192 MiB（512 KiB/page）。KV 应始终留卡。

### 7.2 Qwen3.8-27B（`qwen38_27b`）

- 加载：既有实测 **加载后 CMM 18.2 GB，加载约 60 s**；纯 H2D 下限约 3.7 s，其余是 GGUF 转换、打包和 host 处理。
- 每 token：4 个 `decode.group` + 1 个 `lm_head`，共 5 次 NPU 调用（既有文档）。
- 每 token host 量：
  - 4K 上下文：约 36.5 KiB（x 10 KB + mask 8 KB + hidden 10 KB + topk 8 KB）；
  - 16K 上下文：约 60.5 KiB；
  - 256K 上下文：约 540 KiB（mask 512 KiB 占绝大部分）。
  - 若取完整 logits，再加约 0.95 MiB/token。
- 每页：`x` 2.62 MB + positions 3 KB + indices 4 KB + 输出行约 10 KB/行；页 checkpoint 的状态快照 **153.9 MB**。
- MTP：一次 verify 4 行会写 VMASK（256K 上下文下约 2 MB H2D）并回读 4×10 KB hidden；3 次 draft 各自要回读 hidden/topk。MTP 一轮约 100 ms，其中 verify kernel 76.6 ms、lm_head 4.0 ms、3 次 draft 各 3.5 ms + 草稿头 1.1 ms（既有实测）。PCIe 本身不是主瓶颈，但 153.9 MB 状态快照和 MTP KV 1 GB 如果走 host 会显著破坏这个预算。

### 7.3 Qwen3.5-35B-A3B（`qwen35_moe_sgl`）

- 加载：NVFP4 GGUF 约 **20.5 GB**；manifest 的 `decode` 输入合计约 21.8 GB。纯 H2D 下限约 4.1 s。
- 每 token（普通 decode）：`x` 4 KB + positions 12 B + META 24 B + hidden 4 KB + topk 约 8 KB ≈ **16 KiB**；若取完整 logits 约 **1.0 MiB**。既有文档：18 ms/token（约 56 tok/s），正常 decode 链约 3 次 NPU 调用/token。
- 每页：`x` 1 MiB + positions 3 KB + indices 4 KB + 输出行 4 KB/行；页 checkpoint 的状态约 **61 MB**（30 层 2 MB + conv 约 1.1 MB）。
- KV：10 个 attention 层，每层每 256-token 页 256 KiB，合计约 **2.5 MiB/page**，必须留卡。
- E 类最重：`qwen35_moe_sgl` 30 处 + `gdn_mtp` 28 处，合计 58 处；其中 `compute_mtp` 29 处、`gdn_mtp::compute` 28 处。MTP 一轮含 3 个 draft + verify 4 行；prompt K/V 写 MKV 一次最多约 2.5 MiB/256 行；MTP KV pool 512 MB。
- 分桶 decode（`decode16k` / `decode64k` / `decode16` 等）会改变每 token 的 indices 大小（64/256/1024 页），但 host 量级不变。

### 7.4 其他适配器

| 适配器 | 本适配器文件内数据访问 | 加载量级 | 主要 host 流量 | 备注 |
|---|---:|---|---|---|
| `qwen35_fused` | 12 | 2B 级 | 类似 qwen35_whole，decode 后读 hidden | 18 条引用里 8 条 D、4 条 A；fused bank 转换是加载期大头 |
| `llama_dense`（MiniCPM5-2B / Hy-MT-1.8B） | 17 | 1.9～2.7 GB GGUF | 每页 x 1～2 MB；每 token x/hidden 5～10 KB；logits 0.95 MB | 适合作为第二个打通对象；有 `cpm5` / `hymt18` 的 `det=1` 基线 |
| `qwen3`（Embedding/ASR/TTS 主干） | 20 | 0.6B 约 1.2 GB 级 | 每请求 prefill 页；每 token x/hidden；ASR/TTS 另有编码器/解码器输入 | prefill-only 的 embedding 最容易验证 |
| `phase_dense` | 16 | 2B 级 | 每页/每 token 同 llama_dense；有 slot 状态保存/恢复 | B 类 3 处，适合验证 checkpoint |
| `moe_gqa` | 23 | 2B 级 | 每页 18 处，多数是页打包；每 token 4 处 | 页级 host 打包远多于 token 级 |
| `qwen3_tts` + `codec` | 22 | 0.6B 约 14 s、1.7B 约 25 s（实测） | 每帧 code predictor 多次小拷贝；声码器每 72 帧大块输入 | 单次小拷贝的固定延迟会直接打 RTF；需要合并 batch |
| `voxcpm2` | 52 | GGUF 约 5.1 GB（Acoustic 1.8 + BaseLM 3.25） | 每 residual/DiT step 写 2048 bf16、读 2048 bf16；28 条 D、39 条 M | 小拷贝次数多，适合用 `MemcpyBatch` 或常驻 shadow |
| ViT（`qwen35_vit`、`qwen3vl4b`、`lightnav`、`q3vl30`、`minicpm*`） | 163 | 0.24～0.99 GB/视觉塔 | 每图输入 0.34 MB（raw frames）或 2.75 MB（F32 pixel）；输出 feat 约 4.6 MB | 每张图一次性，不是每 token；可以单独一条路径先打通 |
| `qwen3_asr` | 3 | 1.2 GB 级 | 每段音频输入、编码器输出、文本 prefill/decode | 每请求一次，适合最后做 |

---

## 8. 改造顺序建议

### 第 1 步：`qwen35_whole` 0.8B / 2B（已完成样板）

理由：

- 单 prefill kernel，结构最简单；
- H=1024/2048，页输入 0.5～1 MB，mask 只有 32 KiB；
- 已有 `q08b` / `q08bi` 的 `det=1` md5 基线，最容易做逐比特回归；
- 先验证 `map/shadow + sync` 的基本语义，不碰 MTP/状态交换。

### 第 2 步：`llama_dense` / `qwen3` / `phase_dense`

理由：

- 标准 prefill + decode + lm_head，覆盖 A/B/C/D 四类；
- `cpm5`、`hymt18`、`emb06`、`asr06` 都有 `det=1` 基线；
- 可以验证完整 logits 路径（0.95 MB D2H）和 topk 路径。

### 第 3 步：`qwen35_whole` 4B / 9B

理由：

- 长上下文 9B 的 mask H2D 达到 512 KiB/token，是 D 类的极端；
- 页状态快照 6.4 MB（9B）/51.5 MB（4B），验证 B 类；
- 有 `q9b` full 基线。

### 第 4 步：27B

理由：

- 4 个 decode group + lm_head，验证多调用链；
- MTP verify 4 行、状态快照 153.9 MB、MTP KV 1 GB，是 B/E 类的主战场；
- 测试 5 次调用/token 下的 PCIe 事件延迟。
- 先把状态快照和 MTP KV 改成卡上 D2D，再上板。

### 第 5 步：35B-A3B

理由：

- E 类最多（`qwen35_moe_sgl` 30 + `gdn_mtp` 28 + `gdn_state` 9）；
- 分桶 decode、MTP chain、`states_swap`、MTP KV 池都揉在一起；
- 需要先设计卡上控制块/状态交换，再逐个子路径替换，不建议直接全量打开。

### 第 6 步：ViT / ASR / TTS / VoxCPM2

理由：

- ViT 是每图一次性，ASR 是每请求一次，和 token 循环解耦；
- TTS/Vox 的小拷贝次数最多，但都可以通过 batch/常驻 shadow 单独优化；
- 在主干 dense/MoE 打通后并行做，互不阻塞。

---

## 9. 会咬人的地方

### 9.1 “写完立刻被 NPU 看到”的隐式假设

native CMM 是 host 可见的，很多地方写完不 flush（尤其是 `axera_cmm_alloc_nc`）：

- 输出头的 penalty 状态 `tbias/tmulp/tmuln/ttemp`；
- 35B 的 `META` 控制字；
- TTS 的 conv input；
- gdn_mtp 的 `pn/nt/...`。

本轮已在 `ops.cpp` 的 penalty 状态和 35B 的 `META` 路径补了 `sync_to_device`（native 对 `nc` 是 no-op，AXCL 才真正 H2D）。但还需要系统检查所有 `alloc_nc` 写入点，不能靠“nc 所以不用 flush”的旧假设。

### 9.2 host 与 kernel 同时读写同一缓冲

- native 上 `get_tensor` 的“flush 再 invalidate”依赖 CMM 共享缓存；AXCL shadow 下不能照搬。H2D 用旧 shadow 覆盖 NPU 结果会静默错。
- 本轮对 `ggml_backend_axera_buffer_get_tensor` 的 copy backend 改成只 D2H；但 CPU fallback 写 shadow 再读的场景仍需要 dirty 标记或显式 `sync_to_device`，否则可能被 D2H 覆盖。
- 更完整的做法是给 `memory` 加 host dirty / device written 的范围或 epoch，`map()` 写入、`sync_to_device`、kernel run、`sync_from_device` 各自更新状态；本轮骨架先不做这套簿记。

### 9.3 cache flush / invalidate 语义

- native 的 `MflushCache` / `MinvalidateCache` 是物理地址 + 虚拟地址 + 32-bit size；AXCL 的 H2D/D2H 是显式拷贝，不再有“cache line 什么时候落盘”的语义。
- `sync_to_device` 在 AXCL 上不能被当成“只是保证可见”；它会真的把 shadow 覆盖到 device。凡是“只想让 NPU 看”的地方必须先保证 shadow 是最新 host 数据。
- `sync_from_device` 在 AXCL 上会覆盖 shadow；对 CPU 正在写/准备写的范围不能乱调。
- 对齐和粒度：mask 按 `nblk*PG*2` 同步，小于 cache line 的 4 B 控制字在 AXCL 上会变成一次独立 H2D；合并成 16/32 B 的控制块更划算。

### 9.4 零初始化假设

- 多处代码假设 fresh CMM 是零：35B 的 `b3_kv`、state/conv pool，`axera_cmm_alloc_raw` 的注释也写“caller zeroes it”。
- AXCL `axclrtMalloc` / `axclrtMallocCached` 不保证清零；本轮在 35B 的 KV/state pool 上对 copy backend 显式 `memset + sync`。其它 `alloc_raw` 调用点（phase_dense）会整体覆写，没问题；新增模型时要逐个确认。
- 如果零化 4 GB KV 也走 H2D，加载期会多几秒；可以评估 `axclrtMemset` device 侧零化，避免 host 带宽。

### 9.5 大状态与 MTP

- 27B 状态 153.9 MB、35B 状态 61 MB、27B MTP KV 1 GB、35B MTP KV 512 MB。任何“每页/每轮 D2H 再 H2D”都会把 decode 时间打穿。
- 应优先做：卡上双缓冲状态 + D2D；MTP KV 留在卡上；只在请求结束/保存 checkpoint 时 D2H。
- 35B `compute_mtp` 的 29 处 E 类访问里，有些是 row 级 hidden/embedding，可以合并成一次连续 H2D；有些是 KV 页搬运，应改成 D2D。

### 9.6 输出头与 logits

- 完整 logits 是 0.95 MiB/token；topk 路径只有约 8 KiB，但多一个 kernel 和 penalty 状态同步。
- AXCL 上如果采样器需要完整 logits，0.95 MiB/token 会成为主要 D2H；应优先走 topk，或让采样器在卡上完成。
- merged head 的 4 B 标志是反例：数据很小，但事件开销固定；需要合并或改成 device 侧逻辑。

### 9.7 小拷贝与批量

- `axclrtMemcpyBatch` 最多 256 段，不支持 D2D batch，小块很慢；页级/token 级小拷贝应先合并。
- `axclrtMemcpyAsync` 的大块 D2D 更快；大状态交换用 stream 上的 D2D。
- 主机 page cache 占满会让 AXCL 大拷贝 ENOMEM；读文件后 `fadvise DONTNEED` 并重试。
- `axclrtEngineInit(AXCL_VNPU_DISABLE)` 必须在 Engine API 之前调用；本轮骨架已按实验程序顺序写。

### 9.8 还没做的零拷贝路径

- 实验程序里有 `axclrtMemGetDevAddr` 拿 PA + `AX_SYS_Mmap` 把 RT 内存映射给 CPU 的零拷贝路径。本轮骨架没有用；它能消掉 shadow/H2D/D2H，但映射生命周期、cache 一致性和错误处理都要单独验证。
- 如果后续真卡测量发现 shadow 拷贝成为瓶颈，这条路径是下一阶段的首选。

---

## 10. 数据来源与假设

- manifest：`/data/junda/work/qsmall/samp2/dist/qwen35_{9b,4b,2b,0.8b}/manifest.json`、`/data/junda/work/qsmall/samp2/dist/qwen38_27b/manifest.json`、`/data/junda/work/qsmall/rel1109/hf/Qwen3.5-35B-A3B-AX8860-llama.cpp/kernels/manifest.json`。
- 既有性能文档：`ggml/src/ggml-axera/docs/performance.md`（27B 加载 18.2 GB / 60 s、73 ms/token、MTP 一轮约 100 ms；35B 17.8 ms/token；TTS 0.6B/1.7B 加载 14/25 s）。
- 既有 AXCL 实验：`/data/junda/work/qsmall/axcl1112/REPORT.md`（H2D/D2H/D2D 吞吐、单次 wrapper 开销），以及 `/data/junda/work/qsmall/q4a35/build/r25/axclrt_exp3/` 的初始化和内存/stream 写法。
- 分类基于重构前 `5fc4da3` 的静态扫描；`A–E` 归类按函数语义，允许少量边界误差，但不影响“加载一次性、每页、每 token、kernel 间”四类的工作量和瓶颈判断。
- 所有字节数按二进制单位（KiB/MiB/GiB）表示；18.2 GB、20.5 GB 等沿用既有文档的十进制口径，只用于量级估算。
