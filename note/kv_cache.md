# KV Cache 管理架构详解

本文档详细描述 vLLM v1 中 KV Cache 管理的核心组件及其工作原理。

## 架构概览

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              Scheduler                                        │
│                                  │                                           │
│                                  ▼                                           │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                         KVCacheManager                               │   │
│  │                                                                      │   │
│  │  职责：提供简洁的 API 给调度器使用                                      │   │
│  │  - 隐藏多 group 协调的复杂性                                          │   │
│  │  - 维护统计信息（PrefixCacheStats）                                   │   │
│  │  - 封装 KVCacheBlocks 数据结构                                        │   │
│  │                                                                      │   │
│  │                           │                                          │   │
│  │                           ▼                                          │   │
│  │                KVCacheCoordinator（内部协调器）                        │   │
│  │                           │                                          │   │
│  │           ┌───────────────┼───────────────┐                         │   │
│  │           ▼               ▼               ▼                         │   │
│  │    NoPrefixCache    UnitaryCoord    HybridCoord                     │   │
│  │    (无缓存)          (单一类型)       (混合类型)                       │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                  │                                           │
│                                  ▼                                           │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                           BlockPool                                  │   │
│  │                                                                      │   │
│  │  核心数据结构：                                                        │   │
│  │  ┌─────────────────────────────────────────────────────────────┐    │   │
│  │  │  free_block_queue: 双向链表，存储空闲块（按驱逐顺序排列）       │    │   │
│  │  │                     队头 = 最老/最该被驱逐的块                  │    │   │
│  │  ├─────────────────────────────────────────────────────────────┤    │   │
│  │  │  cached_block_hash_to_block: 哈希表，用于前缀缓存命中查询       │    │   │
│  │  │                               {block_hash → KVCacheBlock}     │    │   │
│  │  └─────────────────────────────────────────────────────────────┘    │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 核心组件详解

### 1. BlockHashToBlockMap（前缀缓存哈希表）

位于 `vllm/v1/core/block_pool.py`，是用于前缀缓存的核心数据结构。

```python
class BlockHashToBlockMap:
    """
    用于前缀缓存（prefix caching）的块缓存映射表。

    核心数据结构：{block_hash: KVCacheBlock 或 {block_id: KVCacheBlock}}

    设计原理：
    - 大多数情况下，一个 block_hash 仅映射到单个 KVCacheBlock（直接存储，无额外开销）
    - 当出现哈希冲突（不同 block_id 但相同 block_hash）时，退化为 dict 存储

    为何使用联合类型（KVCacheBlock | dict）：
    - 避免在单块场景下创建内部字典，减少内存分配和 GC（垃圾回收）开销
    - 这是一种空间-时间权衡：单块存得快，多块查得慢（但冲突概率低）
    """
```

#### 键结构：BlockHashWithGroupId

```python
# 复合键：block_hash + group_id
BlockHashWithGroupId = tuple[BlockHash, int]
```

**为什么需要 group_id？**

同一个 token 序列 "hello world"：

| Group | Attention 类型 | Block 内容 | 物理位置 |
|-------|---------------|-----------|---------|
| group_id=0 | Full Attention | 完整 KV `[K₀, V₀, K₁, V₁, ...Kₙ, Vₙ]` | GPU tensor A, block 42 |
| group_id=1 | Sliding Window | 窗口内 KV `[Kₘ, Vₘ, ...Kₘ+w, Vₘ+w]` | GPU tensor B, block 17 |

如果只用 block_hash 做 key，group 0 和 group 1 会相互覆盖缓存条目，导致前缀缓存命中时拿到错误的物理 block。

**group_id 为每种注意力类型创建独立的缓存命名空间。**

#### 主要方法

```python
def get_one_block(self, key: BlockHashWithGroupId) -> KVCacheBlock | None:
    """
    根据块哈希键获取任意一个缓存块。

    返回：
    - 单块场景：直接返回该块
    - 多块场景：返回字典中的第一个块（任意选择，因为内容相同）
    - 未命中：返回 None
    """

def insert(self, key: BlockHashWithGroupId, block: KVCacheBlock) -> None:
    """
    插入逻辑：
    1. 键不存在 → 直接存储单个块（零额外开销）
    2. 键存在且为单块 → 升级为字典存储（第一次冲突）
    3. 键存在且为字典 → 直接追加到字典（后续冲突）
    """

def pop(self, key: BlockHashWithGroupId, block_id: int) -> KVCacheBlock | None:
    """
    弹出并返回指定 block_id 的缓存块。
    """
```

---

### 2. BlockPool（物理块池）

位于 `vllm/v1/core/block_pool.py`，管理所有 KV cache 块的生命周期。

```python
class BlockPool:
    """
    BlockPool 是 KV cache 块池管理器。

    核心职责：
    1. 块分配与释放：管理 GPU 上所有 KV cache 块的生命周期
    2. 前缀缓存：通过 hash → block 映射实现前缀缓存命中
    3. 驱逐策略：维护空闲块队列，支持按 LRU 顺序驱逐
    """
```

#### 初始化

```python
def __init__(
    self,
    num_gpu_blocks: int,           # GPU 上可用的 KV cache 块总数
    enable_caching: bool,          # 是否启用前缀缓存
    hash_block_size: int,          # 计算块哈希时的 token 数
    enable_kv_cache_events: bool,  # 是否启用 KV cache 事件（分布式同步）
    metrics_collector,             # 指标收集器
):
    # 所有 KV cache 块的列表，索引即 block_id
    self.blocks: list[KVCacheBlock] = [
        KVCacheBlock(idx) for idx in range(num_gpu_blocks)
    ]

    # 空闲块队列（双向链表），队头是最该被驱逐的块
    self.free_block_queue = FreeKVCacheBlockQueue(self.blocks)

    # 前缀缓存哈希表
    self.cached_block_hash_to_block: BlockHashToBlockMap = BlockHashToBlockMap()

    # 空块占位符（block_id=0），用于稀疏注意力等场景
    self.null_block = self.free_block_queue.popleft()
    self.null_block.is_null = True
```

#### 块的状态流转

```
[空闲] ──分配 get_new_blocks()──→ [使用中 ref_cnt>0]
[使用中] ──释放 free_blocks()──→ [空闲 ref_cnt=0]
[空闲且已缓存] ──驱逐 _maybe_evict_cached_block()──→ [空闲且未缓存]
```

#### 核心方法

```python
def get_cached_block(
    self, block_hash: BlockHash, kv_cache_group_ids: list[int]
) -> list[KVCacheBlock] | None:
    """
    根据块哈希查询所有 KV cache group 的缓存块。

    用途：前缀缓存命中检查
    - 输入：block_hash + 所有 group_id
    - 输出：每个 group 的缓存块列表，或 None（任意 group 未命中）

    为什么需要查询所有 group？
    - 混合注意力模型需要确保每个 group 都有缓存命中
    - 只有全部命中才算有效的前缀缓存命中
    """

def get_new_blocks(self, num_blocks: int) -> list[KVCacheBlock]:
    """
    从空闲块池分配新块。

    分配逻辑：
    1. 从 free_block_queue 队头取出块（最该被驱逐的）
    2. 如果块有缓存哈希，触发驱逐（清除缓存条目）
    3. 增加引用计数 ref_cnt

    与前缀缓存的关系：
    - 前缀缓存命中时使用 touch() 而非此函数
    - 此函数用于缓存未命中或新请求的块分配
    """

def touch(self, blocks: Sequence[KVCacheBlock]) -> None:
    """
    "触摸"块，增加引用计数。

    使用场景：前缀缓存命中时，复用已有块。

    触摸操作：
    1. 如果块在空闲队列中（ref_cnt=0），从队列移除
    2. 增加引用计数 ref_cnt += 1

    为什么叫 "touch"？
    - 类似操作系统的 page touch，表示"正在使用"
    - 防止被驱逐（从空闲队列移除）
    """

def free_blocks(self, ordered_blocks: Iterable[KVCacheBlock]) -> None:
    """
    释放块列表，归还到空闲队列。

    释放逻辑：
    1. 减少每个块的引用计数 ref_cnt -= 1
    2. ref_cnt 降为 0 的块加入空闲队列尾部

    驱逐顺序：
    - 块按驱逐优先级排序输入
    - 加入队列尾部，表示"最不该被驱逐"
    - 队头是最该被驱逐的块
    """

def cache_full_blocks(
    self,
    request: Request,
    blocks: list[KVCacheBlock],
    num_cached_blocks: int,
    num_full_blocks: int,
    block_size: int,
    kv_cache_group_id: int,
) -> None:
    """
    将已填满的块加入前缀缓存。

    触发时机：当请求的某个块被填满（达到 block_size 个 token）时调用。

    核心流程：
    1. 提取新填满的块 [num_cached_blocks, num_full_blocks)
    2. 为每个块设置 block_hash 并插入缓存哈希表
    3. （可选）生成 KV cache 事件用于分布式同步
    """
```

---

### 3. KVCacheCoordinator（协调器）

位于 `vllm/v1/core/kv_cache_coordinator.py`，协调不同 KV cache group 的缓存管理。

```python
class KVCacheCoordinator(ABC):
    """
    协调不同 KV cache group 的 KV cache 管理。

    核心职责：
    1. 管理统一的 BlockPool（所有 group 共享物理块池）
    2. 协调多个 SingleTypeKVCacheManager（每个 group 一个）
    3. 实现前缀缓存命中查找（find_longest_cache_hit）
    """
```

#### 三种实现

| 实现类 | 使用场景 | 特点 |
|-------|---------|------|
| `KVCacheCoordinatorNoPrefixCache` | 禁用缓存或不支持缓存 | `find_longest_cache_hit` 始终返回空 |
| `UnitaryKVCacheCoordinator` | 单一注意力类型 | 简单线性查找，块大小与哈希粒度一致 |
| `HybridKVCacheCoordinator` | 混合注意力类型 | 迭代协商算法，处理不同块大小的对齐 |

#### 选择逻辑

```python
def get_kv_cache_coordinator(...) -> KVCacheCoordinator:
    """
    选择逻辑：
    - enable_caching == False → KVCacheCoordinatorNoPrefixCache
    - enable_caching == True 且 kv_cache_groups 数量 == 1 → UnitaryKVCacheCoordinator
    - enable_caching == True 且 kv_cache_groups 数量 > 1 → HybridKVCacheCoordinator
    """
```

#### HybridKVCacheCoordinator 的迭代协商算法

混合注意力模型的核心挑战：不同注意力类型有不同的块大小，缓存命中需要协商。

```
┌──────────────────────────────────────────────────────────────┐
│  Full Attention (block_size=16):  [块0][块1][块2][块3]...     │
│  Sliding Window (block_size=8):   [块0][块1][块2][块3]...     │
│                                    ↑                          │
│                      必须找到两者都能对齐的命中长度             │
└──────────────────────────────────────────────────────────────┘
```

**算法原理：**

```python
def find_longest_cache_hit(...) -> tuple[tuple[list[KVCacheBlock], ...], int]:
    """
    使用迭代不动点算法查找最长缓存命中。

    算法流程：
    初始 hit_length = max_cache_hit_length

    while True:
        for each attention_type:
            查询该类型的缓存命中长度
            如果 < hit_length，缩小 hit_length

        if 所有类型都接受了当前长度:
            break  # 收敛到不动点

    收敛保证：hit_length 单调递减且有下界 0
    """

    # 优化：Full Attention 具有"向下封闭"性质
    # 如果长度 L 可命中，则 L' < L 也一定可命中
    # 因此只需计算一次，后续迭代直接截断即可
```

---

### 4. KVCacheManager（管理器/门面层）

位于 `vllm/v1/core/kv_cache_manager.py`，是调度器与底层 KV cache 系统的接口层。

```python
class KVCacheManager:
    """
    KVCacheManager - 调度器与底层 KV cache 系统的接口层。

    核心职责：
    1. 提供简洁 API 供调度器调用
    2. 维护前缀缓存统计信息
    3. 封装 KVCacheBlocks 数据结构
    4. 委托 Coordinator 处理复杂的多 group 协调

    与 Coordinator 的关系：
    - Manager 是门面（Facade），Coordinator 是实现
    - Manager 处理统计和结果包装，Coordinator 处理核心逻辑
    """
```

#### 核心方法

```python
def get_computed_blocks(self, request: Request) -> tuple[KVCacheBlocks, int]:
    """
    查询请求的前缀缓存命中。

    流程：
    1. 检查是否启用缓存、请求是否跳过缓存读取
    2. 调用 coordinator.find_longest_cache_hit() 查找最长命中
    3. 记录统计信息
    4. 返回 KVCacheBlocks 和命中 token 数

    特殊处理：
    - 最大命中长度设为 num_tokens - 1（保留最后一个 token 重计算以获取 logits）
    - 缓存块必须是"full"（已填满的块）
    """

def allocate_slots(
    self,
    request: Request,
    num_new_tokens: int,
    num_new_computed_tokens: int = 0,
    new_computed_blocks: KVCacheBlocks | None = None,
    ...
) -> KVCacheBlocks | None:
    """
    为请求分配新 token 的 KV cache 槽位。

    分配三阶段：

    阶段 1：释放不再需要的块（滑动窗口外的旧块）
    ──────────────────────────────────────────────────────────────

    阶段 2：处理前缀 token
    - 分配缓存命中块
    - 分配外部缓存块
    ──────────────────────────────────────────────────────────────

    阶段 3：分配新计算 token 的块（包括 lookahead）
    ──────────────────────────────────────────────────────────────

    块布局示意：
    ----------------------------------------------------------------------
    | < comp > | < new_comp > | < ext_comp >  | < new >  | < lookahead > |
    ----------------------------------------------------------------------
                                              |   < to be computed >     |
    ----------------------------------------------------------------------
                              |            < to be allocated >           |
    ----------------------------------------------------------------------
    """

def can_fit_full_sequence(self, request: Request, ...) -> bool:
    """
    检查是否有足够空间容纳完整序列。

    用途：Chunked prefill 场景下的准入控制。
    - 避免只检查第一个 chunk 就接收请求
    - 确保有足够空间处理完整 prompt + output
    """

def free(self, request: Request) -> None:
    """
    释放请求占用的所有块。

    驱逐顺序：倒序释放，尾部块优先被驱逐。
    原因：尾部块是最新的，缓存价值较低。
    """
```

---

## Group 概念详解

### 一句话定义

**一个 Group = 一组共享相同 KV cache 管理方式的层。**

### 最简单的例子：纯 Transformer（如 LLaMA）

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

请求 A 的 block_table:
┌────────────────────────────────┐
│  [block_0, block_1, block_2]  │  ← 所有 32 层共用这一张表
└────────────────────────────────┘

Layer 0 用 block_0 存 KV
Layer 1 用 block_0 存 KV
...
Layer 31 用 block_0 存 KV
```

### 混合模型例子：Gemma3（5:1 Sliding Window : Full Attention）

```
模型结构：
┌─────────────────────────────────────────────────────────┐
│  Layer 0  (Sliding Window)                               │
│  Layer 1  (Sliding Window)                               │
│  Layer 2  (Sliding Window)                               │
│  Layer 3  (Sliding Window)                               │
│  Layer 4  (Sliding Window)                               │
│  Layer 5  (Full Attention)      ← 每 6 层一个周期         │
│  Layer 6  (Sliding Window)                               │
│  ...                                                     │
└─────────────────────────────────────────────────────────┘

按注意力类型分组：
- Sliding Window 层 → Group 0
- Full Attention 层 → Group 1

请求 A 的 block_table:
┌─────────────────────────────────────────────────────────┐
│ Group 0 (Sliding Window): [sw_block_0, sw_block_1, ...] │
│ Group 1 (Full Attention): [fa_block_0, fa_block_1, ...] │
└─────────────────────────────────────────────────────────┘

同一个 token 序列 "Hello World"：
- 在 Group 0：只存窗口内的 KV（如最近 4096 tokens）
- 在 Group 1：存完整 KV（所有历史 tokens）
```

### 为什么需要分开？

#### 1. 物理存储位置不同

```
GPU 显存布局：

┌─────────────────────────────────────────────────────────────┐
│ KV Cache Tensor A (for Full Attention layers)               │
│ - 存储：所有历史 token 的 KV                                 │
│ - 大小：block_size × num_layers × 2 (K+V)                   │
├─────────────────────────────────────────────────────────────┤
│ KV Cache Tensor B (for Sliding Window layers)               │
│ - 存储：窗口内 token 的 KV                                   │
│ - 大小：window_size × num_layers × 2                        │
└─────────────────────────────────────────────────────────────┘

这是两个独立的张量，不能混用！
```

#### 2. 相同 token 序列 → 不同 KV 内容

```
输入序列：[A, B, C, D, E, F, G, H, I, J]（10个 token）
滑动窗口大小：5

Group 1 (Full Attention) 的 KV cache：
┌────────────────────────────────────────┐
│ Block 0: A, B, C, D, E                 │
│ Block 1: F, G, H, I, J                 │
│ → 存储了所有 10 个 token 的 KV          │
└────────────────────────────────────────┘

Group 0 (Sliding Window) 的 KV cache：
┌────────────────────────────────────────┐
│ Block 0: F, G, H, I, J                 │
│ → 只存窗口内的 5 个 token               │
│ → A, B, C, D, E 已被丢弃               │
└────────────────────────────────────────┘
```

#### 3. 前缀缓存命中需要分别检查

```
新请求："Hello World How Are You"
已缓存请求："Hello World"

检查缓存命中：
┌──────────────────────────────────────────────────────────┐
│ Group 0 (Sliding Window):                                │
│   "Hello World" 的 KV 还在窗口内吗？                      │
│   - 如果在 → 命中                                         │
│   - 如果不在 → 未命中                                      │
├──────────────────────────────────────────────────────────┤
│ Group 1 (Full Attention):                                │
│   "Hello World" 的 KV 肯定还在 → 命中                     │
└──────────────────────────────────────────────────────────┘

只有所有 Group 都命中，才算真正的前缀缓存命中！
```

---

## 前缀缓存工作原理

### 缓存命中流程

```
1. 请求到达
   ↓
2. 计算 token 序列的 block_hashes
   ↓
3. 调用 get_computed_blocks()
   ├── NoPrefixCache: 直接返回空
   ├── Unitary: 简单线性查找
   └── Hybrid: 迭代协商查找
   ↓
4. 返回命中的 KVCacheBlocks 和 token 数
   ↓
5. 调用 allocate_slots() 分配槽位
   ├── 复用命中块（touch 增加引用计数）
   └── 分配新块（get_new_blocks）
   ↓
6. 执行模型推理
   ↓
7. 调用 cache_blocks() 缓存新填满的块
```

### 块哈希计算

```python
# 块哈希基于 token 序列计算
block_hash = hash(token_ids[block_start:block_end])

# 实际使用的键包含 group_id
key = (block_hash, group_id)
```

### 驱逐策略

```
空闲块队列（双向链表）：
┌─────────────────────────────────────────────────────────────────┐
│  队头（最该被驱逐）                                    队尾     │
│    ↓                                                    ↓      │
│  [block_5] → [block_3] → [block_7] → [block_2] → [block_9]    │
│                                                                 │
│  驱逐顺序：block_5 最先，block_9 最后                           │
└─────────────────────────────────────────────────────────────────┘

驱逐条件：
1. 块在空闲队列中（ref_cnt == 0）
2. 块有缓存哈希（已在前缀缓存中）

驱逐操作：
1. 从 cached_block_hash_to_block 中移除
2. 重置块的 block_hash 为 None
3. 块仍留在空闲队列中，可被重新分配
```

---

## 完整调用链路

### 1. 引擎初始化阶段

```
LLM.__init__()
    │
    ▼
LLMEngine.from_engine_args()
    │
    ├── create_engine_config()          # 创建配置
    │
    ▼
EngineCore.__init__()
    │
    ├── executor_class(vllm_config)     # 创建模型执行器
    │
    ▼
_initialize_kv_caches()                 # ★ KV Cache 初始化
    │
    ├── model_executor.get_kv_cache_specs()   # 获取 KV cache 规格需求
    │
    ├── model_executor.determine_available_memory()  # Profile 显存
    │
    ├── get_kv_cache_configs()          # 计算 KV cache 配置
    │
    ▼
model_executor.initialize_from_config() # 在 GPU 上分配 KV cache 张量
    │
    ▼
Scheduler.__init__()
    │
    └── KVCacheManager(kv_cache_config) # 创建 KV cache 管理器
            │
            ├── BlockPool(num_blocks)   # 创建物理块池
            │
            └── KVCacheCoordinator      # 创建协调器
```

### 2. 请求提交阶段

```
LLM.generate(prompts)
    │
    ▼
_run_completion()
    │
    ├── _add_completion_requests()      # 添加请求到队列
    │         │
    │         └── llm_engine.add_request()
    │                    │
    │                    └── engine_core.add_request()
    │                                │
    │                                └── scheduler.add_request()
    │
    ▼
_run_engine()                          # ★ 主推理循环
    │
    └── while has_unfinished_requests():
                │
                └── llm_engine.step()
```

### 3. 单步推理循环

```
LLMEngine.step()
    │
    ▼
engine_core.get_output()               # 获取输出
    │
    └── engine_core.step_fn()           # 执行一步
            │
            ▼
      scheduler.schedule()             # ★ 调度：分配 KV cache
            │
            ├── kv_cache_manager.new_step_starts()
            │
            ├── 处理 RUNNING 请求:
            │       kv_cache_manager.allocate_slots(request, num_tokens)
            │           │
            │           ├── coordinator.get_num_blocks_to_allocate()
            │           ├── block_pool.get_new_blocks()
            │           └── coordinator.cache_blocks()
            │
            ├── 处理新请求 (WAITING → RUNNING):
            │       kv_cache_manager.get_computed_blocks(request)
            │           │  # 检查前缀缓存命中
            │           └── coordinator.find_longest_cache_hit()
            │
            │       kv_cache_manager.allocate_slots(...)
            │           │  # 分配 KV cache 槽位
            │           └── block_pool.allocate_new_blocks()
            │
            ▼
      model_executor.execute_model(scheduler_output)
            │                         # 执行模型推理
            │
            ▼
      scheduler.update_from_output()   # 更新请求状态
            │
            └── request.num_computed_tokens += num_scheduled_tokens
```

### 4. 自回归生成流程

```
初始状态 (prefill):
┌─────────────────────────────────────────────────────────────────────────┐
│  Request: [token_0, token_1, ..., token_n] (prompt)                      │
│  KV Cache: [block_0] ← 新分配的块                                         │
│  num_computed_tokens: 0 → n                                               │
└─────────────────────────────────────────────────────────────────────────┘

第一步 (prefill 完成):
┌─────────────────────────────────────────────────────────────────────────┐
│  输出: sample_token_0                                                     │
│  KV Cache: [block_0] ← 已存储 prompt 的 KV                                │
│  Request: [prompt..., sample_token_0]                                     │
└─────────────────────────────────────────────────────────────────────────┘

后续步骤 (decode):
┌─────────────────────────────────────────────────────────────────────────┐
│  每次 step:                                                               │
│  1. allocate_slots(request, 1)  ← 分配 1 个新 token 的槽位                │
│  2. execute_model()             ← 只计算最后 1 个 token                   │
│  3. sample_tokens()             ← 采样得到新 token                        │
│  4. cache_blocks()              ← 将 KV 写入缓存                          │
│  5. num_computed_tokens += 1                                             │
└─────────────────────────────────────────────────────────────────────────┘

重复直到:
- 生成了 max_tokens 个 token
- 或遇到 stop token
- 或请求被中止
```

---

## 关键代码位置

| 阶段 | 文件 | 关键函数/类 |
|------|------|------------|
| 入口 | `vllm/entrypoints/llm.py` | `LLM.__init__()`, `LLM.generate()` |
| 引擎创建 | `vllm/v1/engine/llm_engine.py` | `LLMEngine.from_engine_args()` |
| KV Cache 初始化 | `vllm/v1/engine/core.py` | `EngineCore._initialize_kv_caches()` |
| 哈希表 | `vllm/v1/core/block_pool.py` | `BlockHashToBlockMap` |
| 物理块池 | `vllm/v1/core/block_pool.py` | `BlockPool` |
| 协调器 | `vllm/v1/core/kv_cache_coordinator.py` | `KVCacheCoordinator` 及其子类 |
| 管理器 | `vllm/v1/core/kv_cache_manager.py` | `KVCacheManager.allocate_slots()` |
| 调度 | `vllm/v1/core/sched/scheduler.py` | `Scheduler.schedule()` |
| 模型执行 | `vllm/v1/executor/` | `Executor.execute_model()` |

---

## 核心数据流

```
Request (token_ids)
        │
        ▼
┌───────────────────┐
│ Scheduler.schedule │
└─────────┬─────────┘
          │
          ▼
┌───────────────────────────────┐
│ KVCacheManager.allocate_slots │
│   - get_computed_blocks()     │  ← 前缀缓存命中检查
│   - allocate_new_blocks()     │  ← 分配新物理块
│   - cache_blocks()            │  ← 更新缓存哈希表
└─────────┬─────────────────────┘
          │
          ▼
┌───────────────────────────────┐
│ SchedulerOutput                │
│   - req_to_new_block_ids      │  ← 每个请求的新块 ID
│   - num_scheduled_tokens      │  ← 每个 token 对应的块
└─────────┬─────────────────────┘
          │
          ▼
┌───────────────────────────────┐
│ ModelExecutor.execute_model   │
│   - 根据 block_ids 找到 KV cache│
│   - 执行 attention 计算        │
│   - 将新 KV 写入对应块         │
└───────────────────────────────┘
```

---

## KVCacheBlocks 数据结构

```python
@dataclass
class KVCacheBlocks:
    """
    KVCacheBlocks - KV cache 块分配结果的数据容器。

    数据结构：
    - 外层 tuple：每个 KV cache group 一个元素
    - 内层 list：该 group 的所有块

    示例：
    blocks = (
        [block_0_0, block_0_1, block_0_2],  # group 0 的块
        [block_1_0, block_1_1, block_1_2],  # group 1 的块
    )

    blocks[i][j] 表示第 i 个 kv_cache_group 的第 j 个块。
    """

    blocks: tuple[Sequence[KVCacheBlock], ...]

    def get_block_ids(self, allow_none: bool = False) -> tuple[list[int], ...] | None:
        """
        将 KVCacheBlocks 转换为 block_id 列表。
        用途：传递给 GPU kernel（只需要数字 ID，不需要完整对象）
        """
```

---

## 总结

| 组件 | 职责 | 关键特点 |
|------|------|---------|
| **BlockHashToBlockMap** | 前缀缓存哈希表 | 联合类型减少 GC 开销，group_id 隔离命名空间 |
| **BlockPool** | 物理块池管理 | LRU 驱逐策略，空闲块队列，缓存命中检查 |
| **KVCacheCoordinator** | 多 group 协调 | 三种实现：无缓存/单一类型/混合类型 |
| **KVCacheManager** | 调度器接口层 | 门面模式，封装复杂性，维护统计信息 |

**设计原则**：
- 分层抽象：Manager → Coordinator → BlockPool → KVCacheBlock
- 隔离复杂性：Scheduler 只需调用 Manager 的简洁 API
- 支持混合模型：Group 机制允许不同注意力类型独立管理
- 高效缓存：前缀缓存减少重复计算，LRU 驱逐保证内存效率
