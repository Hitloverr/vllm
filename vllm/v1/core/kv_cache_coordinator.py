# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
KV Cache Coordinator - 协调不同 KV cache group 的缓存管理。

架构概述：
┌─────────────────────────────────────────────────────────────────────┐
│                     KVCacheCoordinator (抽象基类)                    │
│                             ↓                                       │
│  ┌──────────────────────┬──────────────────────┬─────────────────┐ │
│  │ KVCacheCoordinator   │ UnitaryKVCache       │ HybridKVCache   │ │
│  │ NoPrefixCache        │ Coordinator          │ Coordinator     │ │
│  │ (无前缀缓存)          │ (单一注意力类型)      │ (混合注意力类型) │ │
│  └──────────────────────┴──────────────────────┴─────────────────┘ │
│                                                                      │
│  每个 Coordinator 持有：                                             │
│  - block_pool: 所有 KV cache 块的统一池                              │
│  - single_type_managers: 每个 KV cache group 的独立管理器            │
└─────────────────────────────────────────────────────────────────────┘

设计思想：
- Coordinator 是"协调者"，负责统筹多个 group 的块分配/释放
- SingleTypeKVCacheManager 是"执行者"，处理具体 group 的细节
- BlockPool 是"资源池"，管理所有物理块
"""
from abc import ABC, abstractmethod
from collections.abc import Sequence
from math import lcm

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashList,
    BlockHashListWithBlockSize,
    KVCacheBlock,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    CrossAttentionManager,
    SingleTypeKVCacheManager,
    get_manager_for_kv_cache_spec,
)
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheSpec,
)
from vllm.v1.request import Request


class KVCacheCoordinator(ABC):
    """
    Coordinate the KV cache of different KV cache groups.

    协调不同 KV cache group 的 KV cache 管理。

    核心职责：
    1. 管理统一的 BlockPool（所有 group 共享物理块池）
    2. 协调多个 SingleTypeKVCacheManager（每个 group 一个）
    3. 实现前缀缓存命中查找（find_longest_cache_hit）

    子类分工：
    - NoPrefixCache: 禁用前缀缓存时的简化实现
    - Unitary: 单一注意力类型，查找逻辑简单
    - Hybrid: 混合注意力类型，需要迭代协商找到最长命中
    """

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        use_eagle: bool,
        enable_caching: bool,
        enable_kv_cache_events: bool,
        dcp_world_size: int,
        pcp_world_size: int,
        hash_block_size: int,
        metrics_collector: KVCacheMetricsCollector | None = None,
    ):
        """
        初始化 KV cache 协调器。

        参数说明：
        - kv_cache_config: KV cache 配置，包含所有 group 信息
        - max_model_len: 模型最大序列长度
        - use_eagle: 是否使用 EAGLE 推测解码（影响缓存命中查找）
        - enable_caching: 是否启用前缀缓存
        - dcp_world_size/pcp_world_size: 分布式上下文并行配置
        - hash_block_size: 块哈希计算的基本粒度
        """
        self.kv_cache_config = kv_cache_config
        self.max_model_len = max_model_len
        self.enable_caching = enable_caching

        # 所有 KV cache group 共享同一个物理块池
        self.block_pool = BlockPool(
            kv_cache_config.num_blocks,
            enable_caching,
            hash_block_size,
            enable_kv_cache_events,
            metrics_collector,
        )

        # Needs special handling for find_longest_cache_hit if eagle is enabled
        # EAGLE 推测解码需要特殊处理缓存命中查找
        self.use_eagle = use_eagle
        # 为每个 KV cache group 创建对应的管理器
        self.single_type_managers = tuple(
            get_manager_for_kv_cache_spec(
                kv_cache_spec=kv_cache_group.kv_cache_spec,
                block_pool=self.block_pool,
                enable_caching=enable_caching,
                kv_cache_group_id=i,
                dcp_world_size=dcp_world_size,
                pcp_world_size=pcp_world_size,
            )
            for i, kv_cache_group in enumerate(self.kv_cache_config.kv_cache_groups)
        )

    def get_num_blocks_to_allocate(
        self,
        request_id: str,
        num_tokens: int,
        new_computed_blocks: tuple[Sequence[KVCacheBlock], ...],
        num_encoder_tokens: int,
        total_computed_tokens: int,
        num_tokens_main_model: int,
    ) -> int:
        """
        Get the number of blocks needed to be allocated for the request.

        计算请求需要分配的新块数量。

        需要考虑的因素：
        - 已分配的块（不需要重复分配）
        - 缓存命中的块（直接复用）
        - 跨注意力（cross-attention）的特殊处理
        - 推测解码的 lookahead tokens

        Args:
            request_id: The request ID.
            num_tokens: The total number of tokens that need a slot (including
                tokens that are already allocated).
            new_computed_blocks: The new computed blocks just hitting the
                prefix caching.
            num_encoder_tokens: The number of encoder tokens for allocating
                blocks for cross-attention.
            total_computed_tokens: Include both local and external tokens.
            num_tokens_main_model: The number of tokens for the main model (aka target
                model in spec decode). w/o spec decode, it is num_tokens;
                with spec decode, it is num_tokens - num_lookahead_tokens.

        Returns:
            The number of blocks to allocate.
        """
        num_blocks_to_allocate = 0
        for i, manager in enumerate(self.single_type_managers):
            if isinstance(manager, CrossAttentionManager):
                # For cross-attention, we issue a single static allocation
                # of blocks based on the number of encoder input tokens.
                # 跨注意力：根据 encoder 输入长度静态分配块
                num_blocks_to_allocate += manager.get_num_blocks_to_allocate(
                    request_id, num_encoder_tokens, [], 0, num_encoder_tokens
                )
            else:
                # 自注意力：根据 token 数量和已命中的块计算
                num_blocks_to_allocate += manager.get_num_blocks_to_allocate(
                    request_id,
                    num_tokens,
                    new_computed_blocks[i],
                    total_computed_tokens,
                    num_tokens_main_model,
                )
        return num_blocks_to_allocate

    def allocate_new_computed_blocks(
        self,
        request_id: str,
        new_computed_blocks: tuple[Sequence[KVCacheBlock], ...],
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
    ) -> None:
        """
        Add the new computed blocks to the request. Optionally allocate new
            blocks for external computed tokens (if any).

        将缓存命中的块分配给请求，并为外部计算 token 分配新块（如有）。

        使用场景：
        - 前缀缓存命中后，将命中的块关联到请求
        - 分布式场景下处理外部计算的 token

        Args:
            request_id: The request ID.
            new_computed_blocks: The new computed blocks just hitting the
                prefix cache.
            num_local_computed_tokens: The number of local computed tokens.
            num_external_computed_tokens: The number of external computed tokens.
        """
        for i, manager in enumerate(self.single_type_managers):
            manager.allocate_new_computed_blocks(
                request_id,
                new_computed_blocks[i],
                num_local_computed_tokens,
                num_external_computed_tokens,
            )

    def allocate_new_blocks(
        self,
        request_id: str,
        num_tokens: int,
        num_tokens_main_model: int,
        num_encoder_tokens: int = 0,
    ) -> tuple[list[KVCacheBlock], ...]:
        """
        Allocate new blocks for the request to give it at least `num_tokens`
        token slots.

        为请求分配新的物理块，确保至少有 num_tokens 个 token 槽位。

        返回值：每个 group 新分配的块列表

        Args:
            request_id: The request ID.
            num_tokens: The total number of tokens that need a slot (including
                tokens that are already allocated).
            num_tokens_main_model: The number of tokens for the main model (aka target
                model in spec decode). w/o spec decode, it is num_tokens;
                with spec decode, it is num_tokens - num_lookahead_tokens.
            num_encoder_tokens: The number of encoder tokens for allocating
                blocks for cross-attention.

        Returns:
            The new allocated blocks.
        """
        return tuple(
            manager.allocate_new_blocks(
                request_id,
                num_encoder_tokens
                if isinstance(manager, CrossAttentionManager)
                else num_tokens,
                num_tokens_main_model,
            )
            for manager in self.single_type_managers
        )

    def cache_blocks(self, request: Request, num_computed_tokens: int) -> None:
        """
        Cache the blocks for the request.

        将请求的计算结果块加入前缀缓存。

        调用时机：请求完成一定数量 token 的计算后，
        将这些块的哈希信息记入缓存，供后续请求复用。

        Args:
            request: The request.
            num_computed_tokens: The total number of tokens
                that need to be cached
                (including tokens that are already cached).
        """
        for manager in self.single_type_managers:
            manager.cache_blocks(request, num_computed_tokens)

    def free(self, request_id: str) -> None:
        """
        Free the blocks for the request.

        释放请求占用的所有块。

        注意：只是释放使用权（引用计数减 1），
        块可能仍在前缀缓存中保留。

        Args:
            request_id: The request ID.
        """
        for manager in self.single_type_managers:
            manager.free(request_id)

    def get_num_common_prefix_blocks(self, running_request_id: str) -> list[int]:
        """
        Get the number of common prefix blocks for all requests with allocated
        KV cache for each kv cache group.

        获取所有请求共享的公共前缀块数量（每个 group 一个值）。

        用途：调度器用于判断是否有共享前缀可利用。

        Args:
            running_request_id: The request ID of any running request, used to
                identify the common prefix blocks.

        Returns:
            list[int]: The number of common prefix blocks for each kv cache group.
        """
        return [
            manager.get_num_common_prefix_blocks(running_request_id)
            for manager in self.single_type_managers
        ]

    def remove_skipped_blocks(
        self, request_id: str, total_computed_tokens: int
    ) -> None:
        """
        Remove the blocks that are no longer needed from `blocks` and replace
        the removed blocks with null_block.

        移除不再需要的块，用 null_block 替代。

        使用场景：滑动窗口注意力中，超出窗口的旧块不再需要。

        Args:
            request_id: The request ID.
            total_computed_tokens: The total number of computed tokens, including
                local computed tokens and external computed tokens.
        """
        for manager in self.single_type_managers:
            manager.remove_skipped_blocks(request_id, total_computed_tokens)

    def get_blocks(self, request_id: str) -> tuple[list[KVCacheBlock], ...]:
        """
        Get the blocks for the request.

        获取请求当前占用的所有块（每个 group 一个列表）。
        """
        return tuple(
            manager.req_to_blocks.get(request_id) or []
            for manager in self.single_type_managers
        )

    @abstractmethod
    def find_longest_cache_hit(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int]:
        """
        查找最长的前缀缓存命中。

        这是抽象方法，由子类根据注意力类型实现不同策略：
        - NoPrefixCache: 始终返回空
        - Unitary: 简单线性查找
        - Hybrid: 迭代协商查找（处理多类型注意力）
        """
        pass

    def new_step_starts(self) -> None:
        """Called when a new step is started.

        新调度步骤开始时的回调，用于清理状态。
        """
        for manager in self.single_type_managers:
            manager.new_step_starts()


class KVCacheCoordinatorNoPrefixCache(KVCacheCoordinator):
    """
    KV cache coordinator to use if prefix caching is disabled or unsupported.
    In contrast to UnitaryKVCacheCoordinator and HybridKVCacheCoordinator,
    supports arbitrary numbers of KV cache groups (including 0 groups).
    Does not implement any features related to prefix caching.

    无前缀缓存的 KV cache 协调器。

    使用场景：
    - 用户显式禁用前缀缓存
    - 模型不支持前缀缓存（如纯 Mamba 模型）

    特点：
    - find_longest_cache_hit 始终返回空（无缓存命中）
    - get_num_common_prefix_blocks 始终返回全 0
    - 简化的实现，适合不需要缓存复用的场景
    """

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        use_eagle: bool,
        enable_kv_cache_events: bool,
        dcp_world_size: int,
        pcp_world_size: int,
        hash_block_size: int,
        metrics_collector: KVCacheMetricsCollector | None = None,
    ):
        super().__init__(
            kv_cache_config,
            max_model_len,
            use_eagle,
            False,  # enable_caching = False
            enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            pcp_world_size=pcp_world_size,
            hash_block_size=hash_block_size,
            metrics_collector=metrics_collector,
        )
        self.num_single_type_manager = len(self.single_type_managers)

    def get_num_common_prefix_blocks(self, running_request_id: str) -> list[int]:
        # 无缓存，公共前缀块数量始终为 0
        return [0] * self.num_single_type_manager

    def find_longest_cache_hit(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int]:
        # 无缓存命中，返回空块列表和长度 0
        blocks: tuple[list[KVCacheBlock], ...] = tuple(
            [] for _ in range(self.num_single_type_manager)
        )
        return blocks, 0


class UnitaryKVCacheCoordinator(KVCacheCoordinator):
    """
    KV cache coordinator for models with only one KV cache group. This is the
    case for models with only one KV cache type, e.g., all attention layers use
    full attention or all attention layers use sliding window attention.

    单一注意力类型的 KV cache 协调器。

    使用场景：
    - 纯 Transformer 模型（所有层都是 Full Attention）
    - 纯滑动窗口注意力模型
    - 单一类型的注意力架构

    特点：
    - 只有一个 single_type_manager
    - 块大小与哈希计算粒度一致
    - 缓存命中查找简单直接（无跨类型协调）
    """

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        use_eagle: bool,
        enable_caching: bool,
        enable_kv_cache_events: bool,
        dcp_world_size: int,
        pcp_world_size: int,
        hash_block_size: int,
        metrics_collector: KVCacheMetricsCollector | None = None,
    ):
        super().__init__(
            kv_cache_config,
            max_model_len,
            use_eagle,
            enable_caching,
            enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            pcp_world_size=pcp_world_size,
            hash_block_size=hash_block_size,
            metrics_collector=metrics_collector,
        )
        self.kv_cache_spec = self.kv_cache_config.kv_cache_groups[0].kv_cache_spec
        self.block_size = self.kv_cache_spec.block_size
        self.dcp_world_size = dcp_world_size
        self.pcp_world_size = pcp_world_size
        # 分布式上下文并行时，块大小需要乘以并行度
        if dcp_world_size > 1:
            self.block_size *= dcp_world_size
        if pcp_world_size > 1:
            self.block_size *= pcp_world_size
        # For models using only Mamba, block_size is set to max_model_len when
        # prefix caching is disabled, and hash_block_size validation is skipped.
        # 纯 Mamba 模型禁用缓存时，块大小可能不等于哈希粒度
        assert not enable_caching or (hash_block_size == self.block_size), (
            "UnitaryKVCacheCoordinator assumes hash_block_size == block_size"
        )
        assert len(self.kv_cache_config.kv_cache_groups) == 1, (
            "UnitaryKVCacheCoordinator assumes only one kv cache group"
        )

    def find_longest_cache_hit(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int]:
        """
        查找最长缓存命中。

        简单场景：只有一个 group，直接委托给 manager 查找。
        返回值：(命中的块元组, 命中的 token 数)
        """
        hit_blocks = self.single_type_managers[0].find_longest_cache_hit(
            block_hashes=block_hashes,
            max_length=max_cache_hit_length,
            kv_cache_group_ids=[0],
            block_pool=self.block_pool,
            kv_cache_spec=self.kv_cache_spec,
            use_eagle=self.use_eagle,
            alignment_tokens=self.block_size,
            dcp_world_size=self.dcp_world_size,
            pcp_world_size=self.pcp_world_size,
        )
        # 命中 token 数 = 命中块数 × 块大小
        return hit_blocks, len(hit_blocks[0]) * self.block_size


class HybridKVCacheCoordinator(KVCacheCoordinator):
    """
    KV cache coordinator for hybrid models with multiple KV cache types, and
    thus multiple kv cache groups.

    混合注意力模型的 KV cache 协调器。

    使用场景：
    - Transformer + Sliding Window 混合（如 Gemma3）
    - Transformer + Local Attention 混合（如 LLaMA4）
    - 多种注意力类型共存的模型

    核心挑战：
    不同注意力类型有不同的块大小，缓存命中需要协商：
    ┌──────────────────────────────────────────────────────────────┐
    │  Full Attention (block_size=16):  [块0][块1][块2][块3]...     │
    │  Sliding Window (block_size=8):   [块0][块1][块2][块3]...     │
    │                                    ↑                          │
    │                      必须找到两者都能对齐的命中长度             │
    └──────────────────────────────────────────────────────────────┘

    解决方案：迭代协商算法
    1. 从最大可能长度开始
    2. 逐个类型检查缓存命中
    3. 如果某类型限制了命中长度，缩小候选长度
    4. 重复直到收敛（所有类型都接受当前长度）
    """

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        use_eagle: bool,
        enable_caching: bool,
        enable_kv_cache_events: bool,
        dcp_world_size: int,
        pcp_world_size: int,
        hash_block_size: int,
        metrics_collector: KVCacheMetricsCollector | None = None,
    ):
        super().__init__(
            kv_cache_config,
            max_model_len,
            use_eagle,
            enable_caching,
            enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            pcp_world_size=pcp_world_size,
            hash_block_size=hash_block_size,
            metrics_collector=metrics_collector,
        )
        # hash_block_size: the block size used to compute block hashes.
        # The actual block size usually equals hash_block_size, but in cases where
        # different KV cache groups have different block sizes, the actual block size
        # can be a multiple of hash_block_size.
        # hash_block_size: 块哈希计算的基本粒度
        # 实际块大小可能是 hash_block_size 的倍数（混合注意力场景）
        self.hash_block_size = hash_block_size
        assert all(
            g.kv_cache_spec.block_size % hash_block_size == 0
            for g in kv_cache_config.kv_cache_groups
        ), "block_size must be divisible by hash_block_size"
        assert dcp_world_size == 1, "DCP not support hybrid attn now."
        assert pcp_world_size == 1, "PCP not support hybrid attn now."
        self.verify_and_split_kv_cache_groups()

    def verify_and_split_kv_cache_groups(self) -> None:
        """
        Groups KV cache groups by their spec type for efficient batch processing
        during cache hit lookup.

        按 KV cache 规格类型对 group 分组，便于批量处理缓存命中查找。

        分组逻辑：
        - 相同 spec 的 group 放在一起
        - Full Attention 类型排在最前面（优化查找效率）
        """
        attention_groups: list[
            tuple[KVCacheSpec, list[int], type[SingleTypeKVCacheManager]]
        ] = []

        for i, g in enumerate(self.kv_cache_config.kv_cache_groups):
            manager_cls = self.single_type_managers[i].__class__
            spec = g.kv_cache_spec

            # Try to find an existing group with the same spec
            # 查找是否有相同 spec 的现有分组
            for existing_spec, group_ids, existing_cls in attention_groups:
                if existing_spec == spec:
                    assert manager_cls is existing_cls, (
                        "Expected same manager class for identical KV cache specs."
                    )
                    group_ids.append(i)
                    break
            else:
                # 新建分组
                attention_groups.append((spec, [i], manager_cls))

        assert len(attention_groups) > 1, (
            "HybridKVCacheCoordinator requires at least two attention groups."
        )

        # Put full attention first: its efficient left-to-right scan provides
        # a tighter initial bound, reducing work for subsequent groups.
        # Full Attention 排在最前面：其高效的从左到右扫描提供更紧的初始边界
        self.attention_groups = sorted(
            attention_groups,
            key=lambda x: not isinstance(x[0], FullAttentionSpec),
        )

        # The LCM of the block sizes of all attention types.
        # The cache hit length must be a multiple of the LCM of the block sizes
        # to make sure the cache hit length is a multiple of the block size of
        # each attention type. Requiring this because we don't support partial
        # block cache hit yet.
        # 所有注意力类型块大小的最小公倍数
        # 缓存命中长度必须是 LCM 的倍数，确保每种类型都对齐
        block_sizes = [spec.block_size for spec, _, _ in attention_groups]
        self.lcm_block_size = lcm(*block_sizes)

    def find_longest_cache_hit(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int]:
        """
        Find the longest cache hit using an iterative fixed-point algorithm.

        使用迭代不动点算法查找最长缓存命中。

        算法原理：
        ┌─────────────────────────────────────────────────────────────────┐
        │  初始 hit_length = max_cache_hit_length                         │
        │                                                                 │
        │  while True:                                                    │
        │      for each attention_type:                                   │
        │          查询该类型的缓存命中长度                                 │
        │          如果 < hit_length，缩小 hit_length                      │
        │                                                                 │
        │      if 所有类型都接受了当前长度:                                 │
        │          break  # 收敛到不动点                                   │
        │                                                                 │
        │  收敛保证：hit_length 单调递减且有下界 0                          │
        └─────────────────────────────────────────────────────────────────┘

        优化：Full Attention 具有"向下封闭"性质
        - 如果长度 L 可命中，则 L' < L 也一定可命中
        - 因此只需计算一次，后续迭代直接截断即可

        Args:
            block_hashes: The block hashes of the request.
            max_cache_hit_length: The maximum length of the cache hit.

        Returns:
            A tuple containing:
                - A tuple of the cache hit blocks for each single type manager.
                - The number of tokens of the longest cache hit.
        """

        def _get_block_hashes(kv_cache_spec: KVCacheSpec) -> BlockHashList:
            """根据块大小调整哈希列表粒度"""
            if kv_cache_spec.block_size == self.hash_block_size:
                return block_hashes
            return BlockHashListWithBlockSize(
                block_hashes, self.hash_block_size, kv_cache_spec.block_size
            )

        num_groups = len(self.kv_cache_config.kv_cache_groups)
        hit_length = max_cache_hit_length
        hit_blocks_by_group: list[list[KVCacheBlock] | None] = [None] * num_groups

        # Simple hybrid (1 full attn + 1 other): one iteration suffices.
        # Full attn is always first if it exists. This avoids EAGLE drops
        # being applied multiple times to non-full-attn groups.
        # 简单混合模型（1 个 full attn + 1 个其他类型）：一次迭代即可
        # Full attn 总是排在前面，避免 EAGLE 块丢弃问题
        # FIXME (yifan): However, for complex hybrid models with multiple attn
        # groups, we still have the EAGLE spiral block dropping problem. See
        # discussion in issue https://github.com/vllm-project/vllm/issues/32802.
        is_simple_hybrid = len(self.attention_groups) == 2 and isinstance(
            self.attention_groups[0][0], FullAttentionSpec
        )

        while True:
            curr_hit_length = hit_length

            for spec, group_ids, manager_cls in self.attention_groups:
                is_full_attn = isinstance(spec, FullAttentionSpec)

                # Full attention: reuse cached blocks (downward-closed property)
                # Full attention: 复用已计算的块（向下封闭性质）
                cached_blocks = hit_blocks_by_group[group_ids[0]]
                if is_full_attn and cached_blocks is not None:
                    # For full attention, we only need to compute the cache hit
                    # length once. Starting from the second iteration, if the
                    # curr_hit_length is reduced by other groups, we can simply
                    # keep the first (curr_hit_length // block_size) blocks from
                    # the last iteration.
                    # Full attention 只需计算一次：直接截断到当前长度
                    num_blocks = curr_hit_length // spec.block_size
                    curr_hit_length = num_blocks * spec.block_size
                else:
                    # 其他类型：需要重新查询
                    hit_blocks = manager_cls.find_longest_cache_hit(
                        block_hashes=_get_block_hashes(spec),
                        max_length=curr_hit_length,
                        kv_cache_group_ids=group_ids,
                        block_pool=self.block_pool,
                        kv_cache_spec=spec,
                        use_eagle=self.use_eagle,
                        alignment_tokens=self.lcm_block_size,
                    )
                    curr_hit_length = len(hit_blocks[0]) * spec.block_size
                    for group_id, blocks in zip(group_ids, hit_blocks):
                        hit_blocks_by_group[group_id] = blocks

            # 检查是否收敛
            if curr_hit_length >= hit_length:
                break
            hit_length = curr_hit_length
            # Simple hybrid: exit after one iteration
            # 简单混合模型：一次迭代后退出
            if is_simple_hybrid:
                break

        # Truncate full attention blocks to final hit_length (if present)
        # 将 Full attention 的块截断到最终命中长度
        spec, group_ids, _ = self.attention_groups[0]
        if isinstance(spec, FullAttentionSpec):
            num_blocks = hit_length // spec.block_size
            for group_id in group_ids:
                if (blks := hit_blocks_by_group[group_id]) is not None:
                    del blks[num_blocks:]

        return tuple(
            blocks if blocks is not None else [] for blocks in hit_blocks_by_group
        ), hit_length


def get_kv_cache_coordinator(
    kv_cache_config: KVCacheConfig,
    max_model_len: int,
    use_eagle: bool,
    enable_caching: bool,
    enable_kv_cache_events: bool,
    dcp_world_size: int,
    pcp_world_size: int,
    hash_block_size: int,
    metrics_collector: KVCacheMetricsCollector | None = None,
) -> KVCacheCoordinator:
    """
    工厂函数：根据配置选择合适的 KVCacheCoordinator 实现。

    选择逻辑：
    ┌─────────────────────────────────────────────────────────────────┐
    │  enable_caching == False                                        │
    │      → KVCacheCoordinatorNoPrefixCache（无缓存）                 │
    │                                                                 │
    │  enable_caching == True 且 kv_cache_groups 数量 == 1           │
    │      → UnitaryKVCacheCoordinator（单一类型）                     │
    │                                                                 │
    │  enable_caching == True 且 kv_cache_groups 数量 > 1            │
    │      → HybridKVCacheCoordinator（混合类型）                      │
    └─────────────────────────────────────────────────────────────────┘
    """
    if not enable_caching:
        return KVCacheCoordinatorNoPrefixCache(
            kv_cache_config,
            max_model_len,
            use_eagle,
            enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            pcp_world_size=pcp_world_size,
            hash_block_size=hash_block_size,
            metrics_collector=metrics_collector,
        )
    if len(kv_cache_config.kv_cache_groups) == 1:
        return UnitaryKVCacheCoordinator(
            kv_cache_config,
            max_model_len,
            use_eagle,
            enable_caching,
            enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            pcp_world_size=pcp_world_size,
            hash_block_size=hash_block_size,
            metrics_collector=metrics_collector,
        )
    return HybridKVCacheCoordinator(
        kv_cache_config,
        max_model_len,
        use_eagle,
        enable_caching,
        enable_kv_cache_events,
        dcp_world_size=dcp_world_size,
        pcp_world_size=pcp_world_size,
        hash_block_size=hash_block_size,
        metrics_collector=metrics_collector,
    )
