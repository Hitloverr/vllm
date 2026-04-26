# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
KVCacheManager - KV cache 管理的门面层。

架构位置：
┌─────────────────────────────────────────────────────────────────────┐
│                          Scheduler                                   │
│                              │                                       │
│                              ▼                                       │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │                    KVCacheManager                             │   │
│  │                                                               │   │
│  │  职责：提供简洁的 API 给调度器使用                              │   │
│  │  - 隐藏多 group 协调的复杂性                                   │   │
│  │  - 维护统计信息（PrefixCacheStats）                           │   │
│  │  - 封装 KVCacheBlocks 数据结构                                 │   │
│  │                                                               │   │
│  │                       │                                       │   │
│  │                       ▼                                       │   │
│  │            KVCacheCoordinator（内部协调器）                    │   │
│  └─────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────┘

主要方法：
- get_computed_blocks(): 查询前缀缓存命中
- allocate_slots(): 为请求分配 KV cache 槽位
- free(): 释放请求的块
- can_fit_full_sequence(): 检查是否有足够空间
"""

import itertools
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, overload

from vllm.distributed.kv_events import KVCacheEvent
from vllm.logger import init_logger
from vllm.v1.core.kv_cache_coordinator import get_kv_cache_coordinator
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.metrics.stats import PrefixCacheStats
from vllm.v1.request import Request

logger = init_logger(__name__)
"""
Group 的本质：共享同一套 block table 的层
一句话定义：一个 Group = 一组共享相同 KV cache 管理方式的层。

最简单的例子：纯 Transformer（如 LLaMA）

模型结构：
┌─────────────────────────────────────────────────────────┐
│  Layer 0  (Full Attention)                               │
│  Layer 1  (Full Attention)                               │
│  Layer 2  (Full Attention)                               │
│  ...                                                     │
│  Layer 31 (Full Attention)                               │
└─────────────────────────────────────────────────────────┘

所有 32 层都是 Full Attention → 只有 1 个 Group
block table 结构：


请求 A 的 block_table:
┌────────────────────────────────┐
│  [block_0, block_1, block_2]  │  ← 所有 32 层共用这一张表
└────────────────────────────────┘

Layer 0 用 block_0 存 KV
Layer 1 用 block_0 存 KV
...
Layer 31 用 block_0 存 KV
混合模型例子：Gemma3（5:1 Sliding Window : Full Attention）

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
block table 结构：


请求 A 的 block_table:
┌─────────────────────────────────────────────────────────┐
│ Group 0 (Sliding Window): [sw_block_0, sw_block_1, ...] │
│ Group 1 (Full Attention): [fa_block_0, fa_block_1, ...] │
└─────────────────────────────────────────────────────────┘

同一个 token 序列 "Hello World"：
- 在 Group 0：只存窗口内的 KV（如最近 4096 tokens）
- 在 Group 1：存完整 KV（所有历史 tokens）
为什么需要分开？
1. 物理存储位置不同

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
2. 相同 token 序列 → 不同 KV 内容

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
3. 前缀缓存命中需要分别检查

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

"""

@dataclass
class KVCacheBlocks:
    """
    The allocation result of KVCacheManager, work as the interface between
    Scheduler and KVCacheManager, to hide KVCacheManager's internal data
    structure from the Scheduler.

    KVCacheBlocks - KV cache 块分配结果的数据容器。

    设计目的：
    - 作为 Scheduler 和 KVCacheManager 之间的接口
    - 隐藏 KVCacheManager 的内部数据结构（tuple of lists）
    - Scheduler 只需要知道"我有这些块"，不需要了解 group 细节

    数据结构：
    - 外层 tuple：每个 KV cache group 一个元素
    - 内层 list：该 group 的所有块
    """

    blocks: tuple[Sequence[KVCacheBlock], ...]
    """
    `blocks[i][j]` refers to the i-th kv_cache_group
    and the j-th block of tokens.We don't use block of
    tokens as the outer dimension because it assumes all
    kv_cache_groups have the same number of blocks, which is true for now but
    will be broken if we want to give different block_size to different
    kv_cache_groups in the future.

    Each single type KVCacheBlocks could be represented as:
    - list[KVCacheBlock] for more than one KVCacheBlock
    - an empty tuple for requests without KVCacheBlock
      (a precomputed KVCacheBlocks is in KVCacheManager to avoid GC overhead)

    blocks[i][j] 表示第 i 个 kv_cache_group 的第 j 个块。

    为什么用 (group, block) 而不是 (block, group)？
    - 当前假设所有 group 有相同数量的块
    - 未来可能支持不同 group 不同块数，此时当前结构更灵活

    示例：
    blocks = (
        [block_0_0, block_0_1, block_0_2],  # group 0 的块
        [block_1_0, block_1_1, block_1_2],  # group 1 的块
    )
    """

    def __add__(self, other: "KVCacheBlocks") -> "KVCacheBlocks":
        """Adds two KVCacheBlocks instances.

        合并两个 KVCacheBlocks（按 group 拼接）。
        用于增量分配场景：先分配部分，再追加更多。
        """
        return KVCacheBlocks(
            tuple(
                list(itertools.chain(blk1, blk2))
                for blk1, blk2 in zip(self.blocks, other.blocks)
            )
        )

    @overload
    def get_block_ids(
        self,
        allow_none: Literal[False] = False,
    ) -> tuple[list[int], ...]: ...

    @overload
    def get_block_ids(
        self,
        allow_none: Literal[True] = True,
    ) -> tuple[list[int], ...] | None: ...

    def get_block_ids(
        self,
        allow_none: bool = False,
    ) -> tuple[list[int], ...] | None:
        """
        Converts the KVCacheBlocks instance to block_ids.

        将 KVCacheBlocks 转换为 block_id 列表。

        返回值结构：
        - 外层 tuple：每个 group 一个列表
        - 内层 list：该 group 所有块的 block_id

        用途：传递给 GPU kernel（只需要数字 ID，不需要完整对象）
        """
        if allow_none and all(len(group) == 0 for group in self.blocks):
            return None
        return tuple([blk.block_id for blk in group] for group in self.blocks)

    def get_unhashed_block_ids(self) -> list[int]:
        """Get block_ids of unhashed blocks from KVCacheBlocks instance.

        获取所有未哈希块的 block_id（单 group 版本）。

        未哈希块：还没填满或刚分配的新块，尚未加入前缀缓存。
        用途：需要在 GPU 上清零的块。
        """
        assert len(self.blocks) == 1, "Only one group is supported"
        return [block.block_id for block in self.blocks[0] if block.block_hash is None]

    def get_unhashed_block_ids_all_groups(self) -> list[list[int]]:
        """Get block_ids of unhashed blocks from KVCacheBlocks instance.

        获取所有 group 的未哈希块 block_id。

        为什么跳过 null block？
        - null block 是占位符，没有实际 KV cache
        - 不应该被清零
        """
        # Skip padding blocks.
        return [
            [
                block.block_id
                for block in group
                if block.block_hash is None and not block.is_null
            ]
            for group in self.blocks
        ]

    def new_empty(self) -> "KVCacheBlocks":
        """
        Creates a new KVCacheBlocks instance with no blocks.

        创建一个相同结构的空 KVCacheBlocks。
        """
        return KVCacheBlocks(tuple(() for _ in range(len(self.blocks))))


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

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        hash_block_size: int,
        enable_caching: bool = True,
        use_eagle: bool = False,
        log_stats: bool = False,
        enable_kv_cache_events: bool = False,
        dcp_world_size: int = 1,
        pcp_world_size: int = 1,
        metrics_collector: KVCacheMetricsCollector | None = None,
    ) -> None:
        """
        初始化 KVCacheManager。

        参数说明：
        - kv_cache_config: KV cache 配置（块数、group 信息等）
        - max_model_len: 模型最大序列长度
        - hash_block_size: 块哈希计算的基本粒度
        - enable_caching: 是否启用前缀缓存
        - use_eagle: 是否使用 EAGLE 推测解码
        - log_stats: 是否记录前缀缓存统计
        - dcp_world_size/pcp_world_size: 分布式上下文并行配置
        """
        self.max_model_len = max_model_len

        self.enable_caching = enable_caching
        self.use_eagle = use_eagle
        self.log_stats = log_stats
        self.metrics_collector = metrics_collector
        # FIXME: make prefix cache stats conditional on log_stats. We still need
        # this comment because when the log stats is enabled there are still
        # potential configs we could expose in the future.
        # 前缀缓存统计信息（命中率、驱逐次数等）
        self.prefix_cache_stats = PrefixCacheStats() if log_stats else None

        # 创建内部协调器（根据配置自动选择合适实现）
        self.coordinator = get_kv_cache_coordinator(
            kv_cache_config=kv_cache_config,
            max_model_len=self.max_model_len,
            use_eagle=self.use_eagle,
            enable_caching=self.enable_caching,
            enable_kv_cache_events=enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            pcp_world_size=pcp_world_size,
            hash_block_size=hash_block_size,
            metrics_collector=self.metrics_collector,
        )
        self.num_kv_cache_groups = len(kv_cache_config.kv_cache_groups)
        # 方便直接访问 BlockPool（避免每次通过 coordinator）
        self.block_pool = self.coordinator.block_pool
        self.kv_cache_config = kv_cache_config

        # Pre-constructed KVCacheBlocks with no blocks, callers should use this
        # via create_kv_cache_blocks instead of creating new ones to avoid GC
        # overhead.
        #
        # We use nested tuples to ensure the empty KVCacheBlocks is immutable.
        # 预构造的空 KVCacheBlocks，避免重复创建（GC 开销）
        self.empty_kv_cache_blocks = KVCacheBlocks(
            tuple(() for _ in range(self.num_kv_cache_groups))
        )

    @property
    def usage(self) -> float:
        """Get the KV cache usage.

        Returns:
            The KV cache usage (between 0.0 and 1.0).

        获取 KV cache 使用率（0.0 ~ 1.0）。
        用于调度器判断是否有足够空间接受新请求。
        """
        return self.block_pool.get_usage()

    def make_prefix_cache_stats(self) -> PrefixCacheStats | None:
        """Get (and reset) the prefix cache stats.

        Returns:
            The current prefix caching stats, or None if logging is disabled.

        获取并重置前缀缓存统计信息。
        用于监控和日志输出。
        """
        if not self.log_stats:
            return None
        stats = self.prefix_cache_stats
        self.prefix_cache_stats = PrefixCacheStats()
        return stats

    def get_computed_blocks(self, request: Request) -> tuple[KVCacheBlocks, int]:
        """Get the computed (cached) blocks for the request.
        Note that the computed blocks must be full.

        Args:
            request: The request to get the computed blocks.

        Returns:
            A tuple containing:
                - A list of blocks that are computed for the request.
                - The number of computed tokens.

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
        # We skip finding the prefix cache hit when prefix caching is
        # disabled or the request is marked as skipping kv cache read
        # (which happens when the request requires prompt logprobs
        # or calls a pooling model with all pooling).
        # 跳过缓存命中的情况：
        # - 禁用前缀缓存
        # - 请求需要 prompt logprobs（需要完整计算）
        # - Pooling 模型（不需要 KV cache）
        if not self.enable_caching or request.skip_reading_prefix_cache:
            return self.empty_kv_cache_blocks, 0

        # NOTE: When all tokens hit the cache, we must recompute the last token
        # to obtain logits. Thus, set max_cache_hit_length to prompt_length - 1.
        # This can trigger recomputation of an entire block, rather than just
        # the single last token, because allocate_slots() requires
        # num_computed_tokens to be block-size aligned. Removing this limitation
        # could slightly improve performance in the future.
        # 必须重计算最后一个 token 以获取 logits
        # 最大命中长度 = prompt 长度 - 1
        max_cache_hit_length = request.num_tokens - 1
        computed_blocks, num_new_computed_tokens = (
            self.coordinator.find_longest_cache_hit(
                request.block_hashes, max_cache_hit_length
            )
        )

        # 记录缓存命中统计
        if self.log_stats:
            assert self.prefix_cache_stats is not None
            self.prefix_cache_stats.record(
                num_tokens=request.num_tokens,
                num_hits=num_new_computed_tokens,
                preempted=request.num_preemptions > 0,
            )

        return self.create_kv_cache_blocks(computed_blocks), num_new_computed_tokens

    def can_fit_full_sequence(
        self,
        request: Request,
        num_new_computed_tokens: int = 0,
        new_computed_blocks: KVCacheBlocks | None = None,
        num_external_computed_tokens: int = 0,
        num_encoder_tokens: int = 0,
    ) -> bool:
        """Check if the KV cache has enough free blocks to hold the full
        sequence, accounting for prefix cache hits and sliding window.

        This is used as an admission gate to prevent over-admitting requests
        when chunked prefill would otherwise only check the first chunk.

        检查是否有足够空间容纳完整序列。

        用途：Chunked prefill 场景下的准入控制。
        - 避免只检查第一个 chunk 就接收请求
        - 确保有足够空间处理完整 prompt + output

        考虑因素：
        - 前缀缓存命中（复用已有块）
        - 滑动窗口（某些旧块可以释放）
        - encoder tokens（跨注意力）
        """
        if new_computed_blocks is not None:
            new_computed_block_list = new_computed_blocks.blocks
        else:
            new_computed_block_list = self.empty_kv_cache_blocks.blocks

        num_local_computed_tokens = (
            request.num_computed_tokens + num_new_computed_tokens
        )
        total_computed_tokens = min(
            num_local_computed_tokens + num_external_computed_tokens,
            self.max_model_len,
        )
        full_num_tokens = min(request.num_tokens, self.max_model_len)

        # 计算需要分配的新块数量
        num_blocks_to_allocate = self.coordinator.get_num_blocks_to_allocate(
            request_id=request.request_id,
            num_tokens=full_num_tokens,
            new_computed_blocks=new_computed_block_list,
            num_encoder_tokens=num_encoder_tokens,
            total_computed_tokens=total_computed_tokens,
            num_tokens_main_model=full_num_tokens,
        )

        return num_blocks_to_allocate <= self.block_pool.get_num_free_blocks()

    def allocate_slots(
        self,
        request: Request,
        num_new_tokens: int,
        num_new_computed_tokens: int = 0,
        new_computed_blocks: KVCacheBlocks | None = None,
        num_lookahead_tokens: int = 0,
        num_external_computed_tokens: int = 0,
        delay_cache_blocks: bool = False,
        num_encoder_tokens: int = 0,
    ) -> KVCacheBlocks | None:
        """Add slots for a request with new tokens to append.

        Args:
            request: The request to allocate slots.
            num_new_tokens: The number of new tokens to be allocated and computed.
            num_new_computed_tokens: The number of new computed tokens just
                hitting the prefix caching, excluding external tokens.
            new_computed_blocks: The cached blocks for the above new computed
                tokens, grouped as a tuple by kv cache groups.
            num_lookahead_tokens: The number of speculative tokens to allocate.
                This is used by spec decode proposers with kv-cache such
                as eagle.
            num_external_computed_tokens: The number of tokens that their
                KV caches are not cached by vLLM but cached by the connector.
            delay_cache_blocks: Whether to skip caching the blocks. This is
                used by P/D when allocating blocks used in a KV transfer
                which will complete in a future step.
            num_encoder_tokens: The number of encoder tokens to allocate for
                cross-attention in encoder-decoder models(e.g., Whisper).
                For decoder-only models, this should be 0.

        为请求分配新 token 的 KV cache 槽位。

        块布局示意：
        ```
        ----------------------------------------------------------------------
        | < comp > | < new_comp > | < ext_comp >  | < new >  | < lookahead > |
        ----------------------------------------------------------------------
                                                  |   < to be computed >     |
        ----------------------------------------------------------------------
                                  |            < to be allocated >           |
        ----------------------------------------------------------------------
                                  | < to be cached (roughly) >               |
        ----------------------------------------------------------------------
        | Prefix-cached tokens from either vLLM   |
        | or connector. Can be safely removed if  |
        | they are outside sliding window.        |
        ----------------------------------------------------------------------
        |   < cached by vLLM >    | not cached by |
                                  | vLLM, but     |
        | ref_cnt  | ref_cnt not  | cached by     |
        | increased| increased yet| connector     |
        ----------------------------------------------------------------------
        ```

        缩写说明：

        ```
        comp      = request.num_computed_tokens（已计算的）
        new_comp  = num_new_computed_tokens（新命中的缓存）
                  = len(new_computed_blocks) * block_size
        ext_comp  = num_external_computed_tokens（外部缓存的）
        new       = num_new_tokens（新 token，包括未验证的 draft）
        lookahead = num_lookahead_tokens（推测解码的 lookahead）
        ```

        分配三阶段：
        1. 释放不再需要的块（如滑动窗口外的旧块）
        2. 处理前缀 token（分配缓存命中块、外部缓存块）
        3. 分配新计算 token 的块（包括 lookahead）

        Returns:
            A list of new allocated blocks.
        """
        # When loading KV data asynchronously, we may have zero new tokens to
        # compute while still allocating slots for externally computed tokens.
        # 异步加载 KV 数据时，可能没有新 token 但需要为外部缓存分配槽位
        if num_new_tokens == 0 and num_external_computed_tokens == 0:
            raise ValueError(
                "num_new_tokens must be greater than 0 when there are no "
                "external computed tokens"
            )

        if new_computed_blocks is not None:
            new_computed_block_list = new_computed_blocks.blocks
        else:
            new_computed_block_list = self.empty_kv_cache_blocks.blocks

        # The number of computed tokens is the number of computed tokens plus
        # the new prefix caching hits
        # 计算已完成的 token 数（本地 + 外部）
        num_local_computed_tokens = (
            request.num_computed_tokens + num_new_computed_tokens
        )
        total_computed_tokens = min(
            num_local_computed_tokens + num_external_computed_tokens,
            self.max_model_len,
        )
        num_tokens_main_model = total_computed_tokens + num_new_tokens
        num_tokens_need_slot = min(
            num_tokens_main_model + num_lookahead_tokens,
            self.max_model_len,
        )

        # Free the blocks that are skipped during the attention computation
        # (e.g., tokens outside the sliding window).
        # We can do this even if we cannot schedule this request due to
        # insufficient free blocks.
        # Should call this function before allocating new blocks to reduce
        # the number of evicted blocks.
        # 阶段 1：释放不再需要的块（滑动窗口外的旧块）
        # 即使后续分配失败也可以执行（释放的块可能给别人用）
        self.coordinator.remove_skipped_blocks(
            request.request_id, total_computed_tokens
        )

        # 阶段 1.5：计算需要分配的块数并检查空间
        num_blocks_to_allocate = self.coordinator.get_num_blocks_to_allocate(
            request_id=request.request_id,
            num_tokens=num_tokens_need_slot,
            new_computed_blocks=new_computed_block_list,
            num_encoder_tokens=num_encoder_tokens,
            total_computed_tokens=num_local_computed_tokens
            + num_external_computed_tokens,
            num_tokens_main_model=num_tokens_main_model,
        )

        if num_blocks_to_allocate > self.block_pool.get_num_free_blocks():
            # Cannot allocate new blocks
            # 空间不足，返回 None 表示分配失败
            return None

        # 阶段 2：处理前缀 token
        if (
            new_computed_block_list is not self.empty_kv_cache_blocks.blocks
            or num_external_computed_tokens > 0
        ):
            # Append the new computed blocks to the request blocks until now to
            # avoid the case where the new blocks cannot be allocated.
            # 将新命中的缓存块关联到请求
            self.coordinator.allocate_new_computed_blocks(
                request_id=request.request_id,
                new_computed_blocks=new_computed_block_list,
                num_local_computed_tokens=num_local_computed_tokens,
                num_external_computed_tokens=num_external_computed_tokens,
            )

        # 阶段 3：分配新计算 token 的块
        new_blocks = self.coordinator.allocate_new_blocks(
            request.request_id,
            num_tokens_need_slot,
            num_tokens_main_model,
            num_encoder_tokens,
        )

        # P/D: delay caching blocks if we have to recv from
        # remote. Update state for locally cached blocks.
        # P/D 场景：延迟缓存块（等待从远程接收）
        if not self.enable_caching or delay_cache_blocks:
            return self.create_kv_cache_blocks(new_blocks)

        # NOTE(woosuk): We want to commit (cache) up to num_local_computed_tokens
        # + num_external_computed_tokens + num_new_tokens, but must exclude
        # "non-committable" tokens (e.g., draft tokens that could be rejected).
        # Therefore, we cap the number at `request.num_tokens`, ensuring only
        # "finalized" tokens are cached.
        # 缓存已完成的块
        # 注意：只缓存"已确认"的 token（draft token 可能被拒绝）
        num_tokens_to_cache = min(
            total_computed_tokens + num_new_tokens,
            request.num_tokens,
        )
        self.coordinator.cache_blocks(request, num_tokens_to_cache)

        return self.create_kv_cache_blocks(new_blocks)

    def free(self, request: Request) -> None:
        """Free the blocks allocated for the request.
        We free the blocks in reverse order so that the tail blocks are evicted
        first when caching is enabled.

        Args:
            request: The request to free the blocks.

        释放请求占用的所有块。

        驱逐顺序：倒序释放，尾部块优先被驱逐。
        原因：尾部块是最新的，缓存价值较低。
        """
        self.coordinator.free(request.request_id)

    def remove_skipped_blocks(
        self, request_id: str, total_computed_tokens: int
    ) -> None:
        """Remove the blocks that are no longer needed from `blocks` and replace
        the removed blocks with null_block.

        Args:
            request_id: The request ID.
            total_computed_tokens: The total number of computed tokens, including
                local computed tokens and external computed tokens.

        移除不再需要的块（滑动窗口场景）。
        """
        self.coordinator.remove_skipped_blocks(request_id, total_computed_tokens)

    def evict_blocks(self, block_ids: set[int]) -> None:
        """evict blocks from the prefix cache by their block IDs.

        Args:
            block_ids: Set of block IDs to evict from cache.

        根据 block_id 集合驱逐缓存块。
        用于 KV connector 收到 worker 信号时清除指定缓存。
        """
        self.block_pool.evict_blocks(block_ids)

    def reset_prefix_cache(self) -> bool:
        """Reset prefix cache. This function may be used in RLHF
        flows to invalidate prefix caching after the weights are updated,
        or used for resetting prefix caching status for benchmarking.

        Returns:
            bool: True if the prefix cache is successfully reset,
            False otherwise.

        重置前缀缓存。

        使用场景：
        1. RLHF：权重更新后旧缓存失效
        2. 性能测试：清除缓存获得基准结果
        """
        if not self.block_pool.reset_prefix_cache():
            return False
        if self.log_stats:
            assert self.prefix_cache_stats is not None
            self.prefix_cache_stats.reset = True
        return True

    def get_num_common_prefix_blocks(self, running_request_id: str) -> list[int]:
        """Calculate the number of common prefix blocks for each kv cache group.

        The function selects a running request and iterates through its blocks.
        A block is considered a common prefix block if ALL requests with
        allocated KV cache share it (i.e., ref_cnt equals the number of entries
        in req_to_blocks).

        NOTE(woosuk): The number of requests with allocated KV cache is **greater
        than or equal to** the number of requests scheduled in the current step.
        This is because having allocated KV cache only indicates that:
        1. The request has not yet finished, and
        2. The request holds its blocks unfreed.

        While all scheduled requests must have allocated KV cache, the inverse
        is not necessarily true. There may be requests with allocated KV cache
        that are not scheduled in the current step.

        This can result in an edge case where the number of common prefix blocks
        is 0, even though all scheduled requests share a common prefix. This
        occurs because there may be unscheduled requests that do not share the
        common prefix. Currently, this case cannot be easily detected, so the
        function returns 0 in such cases.

        Args:
            running_request_id: The request ID of any running request, used to
                identify the common prefix blocks.

        Returns:
            list[int]: The number of common prefix blocks for each kv cache
            group.

        计算所有请求共享的公共前缀块数量。

        用途：调度器判断是否可以合并处理共享前缀的请求。

        边界情况：
        - 有 KV cache 的请求数 >= 当前调度的请求数
        - 可能出现：所有调度请求共享前缀，但未调度请求不共享
        - 此时返回 0（保守策略）
        """
        return self.coordinator.get_num_common_prefix_blocks(running_request_id)

    def take_events(self) -> list[KVCacheEvent]:
        """Take the KV cache events from the block pool.

        Returns:
            A list of KV cache events.

        取出所有 KV cache 事件（用于分布式同步）。
        """
        return self.block_pool.take_events()

    def get_blocks(self, request_id: str) -> KVCacheBlocks:
        """Get the blocks of a request.

        获取请求的所有块。
        """
        return self.create_kv_cache_blocks(self.coordinator.get_blocks(request_id))

    def get_block_ids(self, request_id: str) -> tuple[list[int], ...]:
        """Get the block ids of a request.

        获取请求的所有 block_id。
        """
        return self.get_blocks(request_id).get_block_ids()

    def cache_blocks(self, request: Request, num_computed_tokens: int) -> None:
        """Cache the blocks for the request, if enabled.

        Args:
            request: The request to cache the blocks.
            num_computed_tokens: The number of computed tokens, including tokens
                that are already cached and tokens to be cached.

        手动触发缓存块操作。
        用于 P/D 场景延迟缓存。
        """
        if self.enable_caching:
            self.coordinator.cache_blocks(request, num_computed_tokens)

    def create_kv_cache_blocks(
        self, blocks: tuple[list[KVCacheBlock], ...]
    ) -> KVCacheBlocks:
        """创建 KVCacheBlocks 对象。

        优化：如果所有 group 都为空，返回预构造的空对象（避免 GC）。
        """
        # Only create new KVCacheBlocks for non-empty blocks
        return KVCacheBlocks(blocks) if any(blocks) else self.empty_kv_cache_blocks

    def take_new_block_ids(self) -> list[int]:
        """Drain and return new attention block IDs for zeroing.

        取出并在新分配的块 ID（需要在 GPU 上清零）。
        """
        ids: list[int] = []
        for mgr in self.coordinator.single_type_managers:
            ids.extend(mgr.take_new_block_ids())
        return ids

    def new_step_starts(self) -> None:
        """Called when a new step is started.

        新调度步骤开始时的回调。
        用于清理 single_type_managers 的内部状态。
        """
        self.coordinator.new_step_starts()
