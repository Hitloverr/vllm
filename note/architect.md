# vLLM v1 Architecture

本文档描述 vLLM v1 的整体架构设计。

## 架构总览

```
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│                                    vLLM v1 整体架构                                          │
└─────────────────────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│                                      用户入口层 (User API Layer)                              │
├─────────────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                             │
│     离线推理 (Offline Inference)                          在线服务 (Online Serving)        │
│  ┌───────────────────┐                      ┌───────────────────┐                        │
│  │       LLM         │                      │     AsyncLLM      │                        │
│  │  entrypoints/llm.py│                    │ v1/engine/async_llm.py│                      │
│  │                   │                      │                   │                        │
│  │  - generate()     │                      │  - generate()     │                        │
│  │  - 同步接口        │                      │  - 异步流式输出    │                        │
│  │  - 批量处理       │                      │  - HTTP API 服务   │                        │
│  └─────────┬─────────┘                      └─────────┬─────────┘                        │
│            │                                          │                                    │
│            │ 包含 LLMEngine                           │ 自己实现类似功能                    │
│            ▼                                          ▼                                    │
│  ┌───────────────────┐                      ┌───────────────────────────────────────────┐  │
│  │    LLMEngine      │                      │                  AsyncLLM                  │  │
│  │v1/engine/llm_engine.py│                 │                                            │  │
│  │                   │                      │  - input_processor                         │  │
│  │ - input_processor │                      │  - output_processor                        │  │
│  │ - output_processor│                      │  - engine_core (AsyncMPClient)             │  │
│  │ - engine_core     │                      │                                            │  │
│  │   (InprocClient/  │                      └───────────────────────────────────────────┘  │
│  │    SyncMPClient)  │                                                                        │
│  └─────────┬─────────┘                                                                        │
│            │                                                                                  │
└────────────┼──────────────────────────────────────────────────────────────────────────────────┘
             │
             ▼
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│                               EngineCoreClient Layer (引擎客户端层)                           │
├─────────────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                             │
│  ┌───────────────────────────────────────────────────────────────────────────────────────┐ │
│  │                          EngineCoreClient (v1/engine/core_client.py)                     │ │
│  │                                                                                           │ │
│  │  选择逻辑：                                                                                 │ │
│  │  ┌─────────────────────────────────────────────────────────────────────────────────────┐ │ │
│  │  │ multiprocess_mode=False, asyncio_mode=False  →  InprocClient (进程内)               │ │ │
│  │  │ multiprocess_mode=True,  asyncio_mode=False  →  SyncMPClient  (同步多进程)          │ │ │
│  │  │ multiprocess_mode=True,  asyncio_mode=True   →  AsyncMPClient (异步多进程)          │ │ │
│  │  └─────────────────────────────────────────────────────────────────────────────────────┘ │ │
│  │                                                                                           │ │
│  │  三种实现对比：                                                                             │ │
│  │  ┌───────────────────────────────────────────────────────────────────────────────────────┐│ │
│  │  │ Client        │ EngineCore位置  │ 通信方式        │ 适用场景                        ││ │
│  │  ├───────────────┼────────────────┼─────────────────┼────────────────────────────────┤│ │
│  │  │ InprocClient  │ 同进程内        │ 直接调用        │ LLM 默认模式                   ││ │
│  │  │ SyncMPClient  │ 后台独立进程    │ ZMQ + Thread    │ LLM 多进程模式                 ││ │
│  │  │ AsyncMPClient │ 后台独立进程    │ ZMQ + asyncio   │ AsyncLLM (在线服务)            ││ │
│  │  └───────────────┴────────────────┴─────────────────┴────────────────────────────────┘│ │
│  │                                                                                           │ │
│  └───────────────────────────────────────────────────────────────────────────────────────┘ │
│                                                                                             │
│              │ ZMQ Socket (多进程模式)              │                                         │
│              ▼                                       ▼                                         │
└──────────────────────────────────────────────────────────────────────────────────────────────┘
             │
             ▼
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│                                 EngineCore Layer (核心引擎层)                                │
├─────────────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                             │
│  ┌───────────────────────────────────────────────────────────────────────────────────────┐ │
│  │                            EngineCore (v1/engine/core.py)                               │ │
│  │                                                                                         │ │
│  │   职责：                                                                                 │ │
│  │   - 初始化 KV Cache                                                                      │ │
│  │   - 管理 Scheduler 和 ModelExecutor                                                      │ │
│  │   - 执行推理循环 (schedule → execute_model → update_output)                             │ │
│  │                                                                                         │ │
│  └───────────────────────────────────────────────────────────────────────────────────────┘ │
│                                        │                                                    │
│                                        ▼                                                    │
│  ┌───────────────────────────────────────────────────────────────────────────────────────┐ │
│  │                            Scheduler (v1/core/sched/scheduler.py)                        │ │
│  │                                                                                         │ │
│  │   职责：                                                                                 │ │
│  │   - 管理请求队列 (WAITING / RUNNING)                                                      │ │
│  │   - 调度 KV Cache 分配                                                                   │ │
│  │   - 生成分批执行计划                                                                     │ │
│  │                                                                                         │ │
│  │   ┌─────────────────┐   ┌─────────────────┐   ┌──────────────────────────┐              │ │
│  │   │ RequestQueue    │   │ KVCacheManager  │   │ SchedulerOutput          │              │ │
│  │   │                 │   │                 │   │                          │              │ │
│  │   │ - WAITING队列    │   │ - BlockPool    │   │ - req_to_new_block_ids   │              │ │
│  │   │ - RUNNING队列    │   │ - Coordinator  │   │ - num_scheduled_tokens   │              │ │
│  │   │ - 优先级调度     │   │ - 前缀缓存     │   │ - total_num_scheduled    │              │ │
│  │   └─────────────────┘   └─────────────────┘   └──────────────────────────┘              │ │
│  │                                                                                         │ │
│  │   调度策略：混合批处理 (Prefill + Decode)                                                 │ │
│  │                                                                                         │ │
│  └───────────────────────────────────────────────────────────────────────────────────────┘ │
│                                        │                                                    │
│                                        │ SchedulerOutput                                    │
│                                        ▼                                                    │
│  ┌───────────────────────────────────────────────────────────────────────────────────────┐ │
│  │                        ModelExecutor (v1/executor/gpu_executor.py)                       │ │
│  │                                                                                         │ │
│  │   职责：                                                                                 │ │
│  │   - 执行模型 forward                                                                     │ │
│  │   - 管理 GPU Workers                                                                     │ │
│  │   - 支持分布式推理 (TP, PP, DP)                                                          │ │
│  │                                                                                         │ │
│  │   ┌────────────────────┐    ┌────────────────────┐    ┌───────────────────────┐         │ │
│  │   │   ModelRunner      │    │   Worker           │    │  KV Cache Tensor     │         │ │
│  │   │                    │    │                    │    │                       │         │ │
│  │   │ - execute_model()  │───▶│ - GPU 计算         │◀──▶│  [block_0]           │         │ │
│  │   │ - forward()       │    │ - Attention        │    │  [block_1]           │         │ │
│  │   │ - sample_tokens()  │    │ - 多模态处理       │    │  [block_2]           │         │ │
│  │   └────────────────────┘    └────────────────────┘    │  ...                 │         │ │
│  │                                                       └───────────────────────┘         │ │
│  │                                                                                         │ │
│  └───────────────────────────────────────────────────────────────────────────────────────┘ │
│                                                                                             │
└─────────────────────────────────────────────────────────────────────────────────────────────┘
             │
             ▼
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│                              KV Cache Management Layer (KV缓存管理层)                          │
├─────────────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                             │
│  ┌───────────────────────────────────────────────────────────────────────────────────────┐ │
│  │                          KVCacheManager (v1/core/kv_cache_manager.py)                    │ │
│  │                                                                                         │ │
│  │   主要方法：                                                                             │ │
│  │   - get_computed_blocks()  ← 前缀缓存命中检查                                            │ │
│  │   - allocate_slots()       ← 分配 KV cache 槽位                                         │ │
│  │   - cache_blocks()         ← 更新缓存哈希表                                             │ │
│  │   - free()                 ← 释放块                                                     │ │
│  │                                                                                         │ │
│  └───────────────────────────────────────────────────────────────────────────────────────┘ │
│                                        │                                                    │
│                                        ▼                                                    │
│  ┌───────────────────────────────────────────────────────────────────────────────────────┐ │
│  │                       KVCacheCoordinator (v1/core/kv_cache_coordinator.py)              │ │
│  │                                                                                         │ │
│  │   实现选择：                                                                             │ │
│  │   - KVCacheCoordinatorNoPrefixCache: 禁用前缀缓存                                        │ │
│  │   - UnitaryKVCacheCoordinator: 单一注意力类型                                            │ │
│  │   - HybridKVCacheCoordinator: 混合注意力类型（迭代协商缓存命中）                          │ │
│  │                                                                                         │ │
│  └───────────────────────────────────────────────────────────────────────────────────────┘ │
│                                        │                                                    │
│                                        ▼                                                    │
│  ┌───────────────────────────────────────────────────────────────────────────────────────┐ │
│  │                            BlockPool (v1/core/block_pool.py)                            │ │
│  │                                                                                         │ │
│  │   核心数据结构：                                                                          │ │
│  │   - blocks: list[KVCacheBlock]     # 所有物理块                                         │ │
│  │   - free_block_queue: 双向链表     # 空闲块（按LRU驱逐顺序）                              │ │
│  │   - cached_block_hash_to_block    # 前缀缓存哈希表                                       │ │
│  │                                                                                         │ │
│  │   块状态流转：                                                                           │ │
│  │   [空闲 ref_cnt=0] ──get_new_blocks()──▶ [使用中 ref_cnt>0] ──free()──▶ [空闲 ref_cnt=0] │ │
│  │                                                                                         │ │
│  └───────────────────────────────────────────────────────────────────────────────────────┘ │
│                                                                                             │
└─────────────────────────────────────────────────────────────────────────────────────────────┘
```

## 核心组件详解

### 1. Group 的概念

**Group 的本质：共享同一套 block table 的层**

一个 Group = 一组共享相同 KV cache 管理方式的层。

#### 纯 Transformer 模型 (如 LLaMA)

```
模型结构：
┌─────────────────────────────────────────────────────────┐
│  Layer 0  (Full Attention)                               │
│  Layer 1  (Full Attention)                               │
│  Layer 2  (Full Attention)                               │
│  ...                                                     │
│  Layer 31 (Full Attention)                               │
└─────────────────────────────────────────────────────────┘

所有 32 层都是 Full Attention → 只有 1 个 Group

block_table 结构：
┌────────────────────────────────┐
│  [block_0, block_1, block_2]  │  ← 所有层共用这一张表
└────────────────────────────────┘
```

#### 混合注意力模型 (如 Gemma3)

```
模型结构 (5:1 Sliding Window : Full Attention)：
┌─────────────────────────────────────────────────────────┐
│  Layer 0-4   (Sliding Window)   → Group 0               │
│  Layer 5    (Full Attention)    → Group 1               │
│  Layer 6-10  (Sliding Window)   → Group 0               │
│  Layer 11   (Full Attention)    → Group 1               │
│  ...                                                     │
└─────────────────────────────────────────────────────────┘

block_table 结构：
┌─────────────────────────────────────────────────────────┐
│ Group 0 (Sliding Window): [sw_block_0, sw_block_1, ...] │
│ Group 1 (Full Attention): [fa_block_0, fa_block_1, ...] │
└─────────────────────────────────────────────────────────┘

同一个 token 序列 "Hello World"：
- 在 Group 0：只存窗口内的 KV（如最近 4096 tokens）
- 在 Group 1：存完整 KV（所有历史 tokens）
```

#### 为什么需要分开？

1. **物理存储位置不同**：不同 attention 类型的 KV cache 存储在不同 GPU tensor 中
2. **相同 token 序列 → 不同 KV 内容**：Sliding Window 只存窗口内，Full Attention 存全部
3. **前缀缓存命中需要分别检查**：所有 Group 都命中才算真正命中

### 2. EngineCoreClient 三种实现

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          InprocClient (进程内)                               │
│                    (LLM 默认模式，单进程)                                      │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                        同一个进程                                     │   │
│  │                                                                     │   │
│  │   LLMEngine → InprocClient → EngineCore (直接调用，无通信开销)        │   │
│  │                                                                     │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│                          SyncMPClient (同步多进程)                            │
│                    (LLM 多进程模式)                                            │
│                                                                             │
│  ┌──────────────────────────┐    ZMQ Socket    ┌───────────────────────┐   │
│  │      主进程              │                  │   后台进程             │   │
│  │                          │   ──Request──▶   │   EngineCoreProc      │   │
│  │   SyncMPClient           │                  │       │               │   │
│  │       │                  │   ◀─Output───    │       ▼               │   │
│  │       ├── ZMQ Socket     │                  │   EngineCore          │   │
│  │       ├── queue.Queue    │                  │       │               │   │
│  │       └── Thread         │                  │       ├── Scheduler   │   │
│  │       (监听 output)       │                  │       └── ModelExec   │   │
│  └──────────────────────────┘                  └───────────────────────┘   │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│                          AsyncMPClient (异步多进程)                           │
│                    (AsyncLLM 在线服务)                                        │
│                                                                             │
│  ┌──────────────────────────┐    ZMQ Socket    ┌───────────────────────┐   │
│  │      主进程              │                  │   后台进程             │   │
│  │                          │   ──Request──▶   │   EngineCoreProc      │   │
│  │   AsyncMPClient          │                  │       │               │   │
│  │       │                  │   ◀─Output───    │       ▼               │   │
│  │       ├── ZMQ Socket     │                  │   EngineCore          │   │
│  │       ├── asyncio.Queue  │                  │       ├── Scheduler   │   │
│  │       └── asyncio Task   │                  │       └── ModelExec   │   │
│  │       (异步监听 output)   │                  │                       │   │
│  └──────────────────────────┘                  └───────────────────────┘   │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 3. LLM vs AsyncLLM 的区别

| 特性 | LLM + LLMEngine | AsyncLLM |
|------|-----------------|----------|
| **用途** | 离线推理 | 在线服务 |
| **调用方式** | 同步阻塞 `generate()` | 异步流式 `generate()` |
| **返回类型** | 完整结果列表 | 流式生成 |
| **进程模式** | 单进程 / 多进程 | 多进程 |
| **EngineCoreClient** | InprocClient / SyncMPClient | AsyncMPClient |

## 核心数据流

### 请求处理流程

```
用户请求
    │
    ▼
┌──────────────────────────────────────────────────────────────────────────────────────┐
│  请求提交:                                                                            │
│                                                                                      │
│  Request(prompt="Hello World")                                                       │
│      │                                                                               │
│      ├── tokenize → [token_0, token_1, ..., token_n]                                │
│      │                                                                               │
│      ├── compute_block_hashes → [hash_0, hash_1, ..., hash_n/block_size]            │
│      │                                                                               │
│      └── add_request → Scheduler.WAITING                                            │
│                                                                                      │
└──────────────────────────────────────────────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────────────────────────────────────────────────┐
│  调度 (schedule):                                                                     │
│                                                                                      │
│  schedule()                                                                          │
│      │                                                                               │
│      ├── 遍历 WAITING 队列                                                           │
│      │       ├── get_computed_blocks() ← 前缀缓存命中检查                            │
│      │       ├── allocate_slots() ← 分配 KV cache 块                               │
│      │       └── 移动到 RUNNING                                                      │
│      │                                                                               │
│      ├── 遍历 RUNNING 队列                                                           │
│      │       └── allocate_slots() ← 为新 token 分配空间                             │
│      │                                                                               │
│      └── 返回 SchedulerOutput                                                       │
│              ├── req_to_new_block_ids: {"req_0": [42, 43, 44]}                     │
│              └── num_scheduled_tokens: {"req_0": 48}                               │
│                                                                                      │
└──────────────────────────────────────────────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────────────────────────────────────────────────┐
│  模型执行 (execute_model):                                                            │
│                                                                                      │
│  execute_model(SchedulerOutput)                                                     │
│      │                                                                               │
│      ├── 构建 input_ids, positions, block_tables                                    │
│      │                                                                               │
│      └── forward()                                                                  │
│              ├── Embedding(tokens) → hidden_states                                 │
│              ├── Transformer Layers                                                  │
│              │       └── Self-Attention (Paged Attention)                          │
│              │               ├── 根据 block_table 找到 KV cache                     │
│              │               ├── 计算 Q × K^T attention scores                      │
│              │               └── attention × V → hidden_states                      │
│              └── lm_head → logits                                                   │
│                                                                                      │
└──────────────────────────────────────────────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────────────────────────────────────────────────┐
│  采样 & 更新 (update_from_output):                                                   │
│                                                                                      │
│  update_from_output(SchedulerOutput, ModelOutput)                                   │
│      │                                                                               │
│      ├── sample_tokens(logits) → new_token                                         │
│      │                                                                               │
│      ├── request.output_tokens.append(new_token)                                    │
│      │                                                                               │
│      ├── request.num_computed_tokens += 1                                           │
│      │                                                                               │
│      ├── cache_blocks(request, num_computed_tokens)                                 │
│      │       └── 将新 token 的 KV 写入对应 block                                   │
│      │                                                                               │
│      └── 检查是否完成 (max_tokens / stop_tokens)                                     │
│              ├── 完成 → 移动到 FINISHED                                             │
│              └── 未完成 → 保持在 RUNNING                                             │
│                                                                                      │
└──────────────────────────────────────────────────────────────────────────────────────┘
```

### KV Cache 块布局

```
GPU 显存布局：

┌─────────────────────────────────────────────────────────────┐
│ KV Cache Tensor                                               │
│ Shape: [num_blocks, block_size, num_layers, num_heads, head_dim] │
│                                                             │
│  ┌─────────┐  ┌─────────┐  ┌─────────┐  ┌─────────┐       │
│  │ block_0 │  │ block_1 │  │ block_2 │  │ block_3 │  ...  │
│  │ 16 tok  │  │ 16 tok  │  │ 16 tok  │  │ 16 tok  │       │
│  └─────────┘  └─────────┘  └─────────┘  └─────────┘       │
│                                                             │
│  每个 block 存储 block_size 个 token 的 KV cache           │
│  通过 block_table[token_id // block_size] 找到物理 block    │
└─────────────────────────────────────────────────────────────┘
```

## 关键文件索引

| 组件 | 文件路径 | 核心职责 |
|------|---------|---------|
| **LLM** | `vllm/entrypoints/llm.py` | 离线推理用户接口 |
| **AsyncLLM** | `vllm/v1/engine/async_llm.py` | 在线服务引擎 |
| **LLMEngine** | `vllm/v1/engine/llm_engine.py` | 同步引擎封装 |
| **EngineCore** | `vllm/v1/engine/core.py` | 核心执行循环 |
| **EngineCoreClient** | `vllm/v1/engine/core_client.py` | 引擎客户端抽象 |
| **Scheduler** | `vllm/v1/core/sched/scheduler.py` | 请求调度 |
| **KVCacheManager** | `vllm/v1/core/kv_cache_manager.py` | KV cache 管理 |
| **KVCacheCoordinator** | `vllm/v1/core/kv_cache_coordinator.py` | 多 Group 协调 |
| **BlockPool** | `vllm/v1/core/block_pool.py` | 物理块池 |
| **ModelExecutor** | `vllm/v1/executor/gpu_executor.py` | 模型执行 |
| **ModelRunner** | `vllm/v1/worker/gpu_model_runner.py` | 单次 forward |

## 初始化流程

```
LLM.__init__()
    │
    ▼
LLMEngine.from_engine_args()
    │
    ├── create_engine_config()     # 创建配置
    │
    ▼
EngineCore.__init__()
    │
    ├── executor_class(vllm_config) # 创建模型执行器
    │
    ▼
_initialize_kv_caches()            # ★ KV Cache 初始化
    │
    ├── model_executor.get_kv_cache_specs()     # 获取 KV cache 规格需求
    ├── model_executor.determine_available_memory()  # Profile 显存
    ├── get_kv_cache_configs()      # 计算 KV cache 配置
    │
    ▼
model_executor.initialize_from_config()  # 在 GPU 上分配 KV cache 张量
    │
    ▼
Scheduler.__init__()
    │
    └── KVCacheManager(kv_cache_config)
            │
            ├── BlockPool(num_blocks)    # 创建物理块池
            └── KVCacheCoordinator       # 创建协调器
```

## 推理循环

```
LLM.generate()
    │
    ├── _add_completion_requests()    # 添加请求
    │       └── LLMEngine.add_request()
    │               └── EngineCore.add_request()
    │
    ▼
_run_engine()                         # 主推理循环
    │
    └── while has_unfinished_requests():
            │
            └── LLMEngine.step()
                    │
                    ├── engine_core.get_output()
                    │       └── EngineCore.step_fn()
                    │               ├── scheduler.schedule()
                    │               │       ├── kv_cache_manager.get_computed_blocks()
                    │               │       └── kv_cache_manager.allocate_slots()
                    │               │
                    │               ├── model_executor.execute_model()
                    │               │
                    │               └── scheduler.update_from_output()
                    │
                    └── output_processor.process_outputs()
```
