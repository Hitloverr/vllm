# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Iterable, Sequence
from typing import Any

from vllm.distributed.kv_events import (
    MEDIUM_GPU,
    AllBlocksCleared,
    BlockRemoved,
    BlockStored,
    KVCacheEvent,
)
from vllm.logger import init_logger
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashList,
    BlockHashListWithBlockSize,
    BlockHashWithGroupId,
    ExternalBlockHash,
    FreeKVCacheBlockQueue,
    KVCacheBlock,
    generate_block_hash_extra_keys,
    get_block_hash,
    get_group_id,
    make_block_hash_with_group_id,
    maybe_convert_block_hash,
)
from vllm.v1.request import Request

logger = init_logger(__name__)


class BlockHashToBlockMap:
    """
    Cache of blocks that are used for prefix caching. It caches blocks
    from hash directly to a block or multiple blocks
    (i.e. {block_hash: KVCacheBlocks})
    - Mostly block_hash maps to a single KVCacheBlock, and KVCacheBlocks
        would simply be a KVCacheBlock.
    - Otherwise, KVCacheBlocks is a dict from {block_id: KVCacheBlock}

    A cached block is a full block with a block hash that can be used
    for prefix caching.
    The cached block may be used by running requests or in the
    free_block_queue that could potentially be evicted.

    NOTE #1: We currently don't de-duplicate the blocks in the cache,
    meaning that if a block becomes full and is cached, we don't check
    if there is already an identical block in the cache. This is because
    we want to make sure the allocated block IDs won't change so that
    block tables are append-only.
    NOTE #2: The union type is introduced in order to reduce GC costs
    from the inner dict.

    【中文说明】
    用于前缀缓存（prefix caching）的块缓存映射表。

    核心数据结构：{block_hash: KVCacheBlock 或 {block_id: KVCacheBlock}}

    设计原理：
    - 大多数情况下，一个 block_hash 仅映射到单个 KVCacheBlock（直接存储，无额外开销）
    - 当出现哈希冲突（不同 block_id 但相同 block_hash）时，退化为 dict 存储

    为何使用联合类型（KVCacheBlock | dict）：
    - 避免在单块场景下创建内部字典，减少内存分配和 GC（垃圾回收）开销
    - 这是一种空间-时间权衡：单块存得快，多块查得慢（但冲突概率低）

    缓存块的用途：
    - 已填满（full）的块带有 block_hash，可用于前缀缓存命中
    - 块可能正在被活跃请求使用，也可能在 free_block_queue 中等待被驱逐
    """

    def __init__(self):
        """
        初始化缓存映射表。

        底层存储结构：
        - 键：BlockHashWithGroupId（块哈希 + 组ID的复合键）
            对于一般的attention，groupId有些冗余，但是对于一些注意力，必须要带这个groupId

            同一个 token 序列 "hello world"：
            BlockHash = hash("hello world") = 0xABCD

            group_id=0 (Full Attention 层):
            → 存完整 KV，block 内容是 [K₀, V₀, K₁, V₁, ...Kₙ, Vₙ]
            → 物理位置: GPU tensor A 的 block 42

            group_id=1 (Sliding Window 层):
            → 只存窗口内的 KV，block 内容是 [Kₘ, Vₘ, ...Kₘ+w, Vₘ+w]  
            → 物理位置: GPU tensor B 的 block 17
            如果只用 block_hash 做 key：

            group 0 和 group 1 会相互覆盖缓存条目
            前缀缓存命中时可能拿到错误的物理 block
            导致推理结果错误
            group_id 就是为每种注意力类型创建独立的缓存命名空间。
        - 值：KVCacheBlock（单块）或 dict[int, KVCacheBlock]（多块）
        """
        self._cache: dict[
            BlockHashWithGroupId, KVCacheBlock | dict[int, KVCacheBlock]
        ] = {}

    def get_one_block(self, key: BlockHashWithGroupId) -> KVCacheBlock | None:
        """
        Gets any block with the given block hash key.

        根据块哈希键获取任意一个缓存块。

        适用场景：前缀缓存命中检查，只需要任意一个具有相同哈希的块即可。
        返回：
        - 单块场景：直接返回该块
        - 多块场景：返回字典中的第一个块（任意选择）
        - 未命中：返回 None
        """
        blocks = self._cache.get(key)
        if blocks is not None:
            # 单块情况：直接返回
            if isinstance(blocks, KVCacheBlock):
                return blocks
            # 多块情况（字典）：返回任意一个（第一个）块的值

#             问题	答案
# 为什么可以任意选？	相同哈希的块内容完全相同，用哪个都行
# 为什么会有多块？	不去重，保证 block ID 稳定
# 返回第一个有特殊含义吗？	没有，只是 next(iter(...)) 实现最简单
            if isinstance(blocks, dict):
                return next(iter(blocks.values()))
            self._unexpected_blocks_type(blocks)
        return None

    def insert(self, key: BlockHashWithGroupId, block: KVCacheBlock) -> None:
        """
        Inserts the KVCacheBlock to the cache

        将 KVCacheBlock 插入到缓存中。

        插入逻辑：
        1. 键不存在 → 直接存储单个块（最优路径）
        2. 键存在且为单块 → 升级为字典存储（第一次冲突）
        3. 键存在且为字典 → 直接追加到字典（后续冲突）
        """
        blocks = self._cache.get(key)
        if blocks is None:
            # When key is not found, attach a single block to the key
            # 键不存在：直接关联单个块（零额外开销）
            self._cache[key] = block
        elif isinstance(blocks, KVCacheBlock):
            # If there's a block with the same key, merge the original block
            # and the new block into a dict
            # 键存在且为单块：升级为字典 {block_id: block}
            self._cache[key] = {blocks.block_id: blocks, block.block_id: block}
        elif isinstance(blocks, dict):
            # If it's already a dict, simply insert the block
            # 键存在且已为字典：直接追加
            blocks[block.block_id] = block
        else:
            self._unexpected_blocks_type(blocks)

    def pop(self, key: BlockHashWithGroupId, block_id: int) -> KVCacheBlock | None:
        """
        Checks if block_hash exists and pop block_id from the cache

        弹出并返回指定 block_id 的缓存块。

        弹出逻辑：
        1. 键不存在 → 返回 None
        2. 单块且 ID 匹配 → 返回该块
        3. 单块但 ID 不匹配 → 放回缓存，返回 None（罕见情况）
        4. 字典 → 从字典弹出，若字典非空则放回缓存
        """
        blocks = self._cache.pop(key, None)
        if blocks is None:
            # block_hash not found in the cache
            # 块哈希未在缓存中找到
            return None
        # TODO(Jialin): If key is found, block_id should always present
        # in blocks. We currently keep the original behaviour for safety.
        #
        # Will add block_id == blocks.block_id assertion and
        # use del blocks[block_id] instead as followup.
        #
        # 【TODO 中文注】键存在时，block_id 理应总能在 blocks 中找到。
        # 当前保留原有行为以确保安全，后续可添加断言优化。
        if isinstance(blocks, KVCacheBlock):
            # 单块情况：检查 ID 是否匹配
            if blocks.block_id == block_id:
                return blocks
            # If the single block ID doesn't match, we should put the
            # block back (it should happen rarely)
            # ID 不匹配（罕见）：放回缓存，返回 None
            self._cache[key] = blocks
            return None
        if isinstance(blocks, dict):
            # Try to pop block_id from the block dict, and if dict still
            # contain blocks, put back to the cache.
            # 多块情况：从字典弹出指定 block_id
            block = blocks.pop(block_id, None)
            # 若字典仍有剩余块，放回缓存
            if len(blocks) > 0:
                self._cache[key] = blocks
            return block
        self._unexpected_blocks_type(blocks)
        return None

    def __len__(self) -> int:
        """
        返回缓存中不同 block_hash 的数量（非块总数）。
        """
        return len(self._cache)

    def _unexpected_blocks_type(self, blocks: Any) -> None:
        """
        处理意外的块类型，抛出 AssertionError。

        这是一种防御性编程，理论上不应触发。
        """
        raise AssertionError(f"Invalid KV cache block type {type(blocks)}")


class BlockPool:
    """BlockPool that manages KVCacheBlocks.
    It provides methods to allocate, free and cache the kv cache blocks. The
    free_block_queue stores the free blocks in eviction order to enable
    allocation, free, and cache eviction. The cached_block_hash_to_block
    maps between block hash and cached block to support finding cached blocks
    by their block hash.

    Args:
        num_gpu_blocks: The number of blocks in the pool.
        enable_caching: Whether to enable prefix caching.
        hash_block_size: The block size of which the block hashes are computed.
            The actual block size usually equals hash_block_size, but in cases
            where different KV cache groups have different block sizes, the
            actual block size can be a multiple of hash_block_size.
        enable_kv_cache_events: Whether to enable kv cache events.
        metrics_collector: Optional metrics collector for tracking block residency.

    【中文说明】BlockPool 是 KV cache 块池管理器。

    核心职责：
    1. **块分配与释放**：管理 GPU 上所有 KV cache 块的生命周期
    2. **前缀缓存**：通过 hash → block 映射实现前缀缓存命中
    3. **驱逐策略**：维护空闲块队列，支持按 LRU 顺序驱逐

    两大核心数据结构：
    ┌───────────────────────────────────────────────────────────────┐
    │  free_block_queue: 双向链表，存储空闲块（按驱逐顺序排列）       │
    │                     队头 = 最老/最该被驱逐的块                  │
    ├───────────────────────────────────────────────────────────────┤
    │  cached_block_hash_to_block: 哈希表，用于前缀缓存命中查询       │
    │                               {block_hash → KVCacheBlock}     │
    └───────────────────────────────────────────────────────────────┘

    块的状态流转：
    [空闲] → 分配 get_new_blocks() → [使用中 ref_cnt>0]
    [使用中] → 释放 free_blocks() → [空闲 ref_cnt=0]
    [空闲且已缓存] → 驱逐 _maybe_evict_cached_block() → [空闲且未缓存]
    """

    def __init__(
        self,
        num_gpu_blocks: int,
        enable_caching: bool,
        hash_block_size: int,
        enable_kv_cache_events: bool = False,
        metrics_collector: KVCacheMetricsCollector | None = None,
    ):
        """
        初始化 BlockPool。

        参数说明：
        - num_gpu_blocks: GPU 上可用的 KV cache 块总数
        - enable_caching: 是否启用前缀缓存（影响驱逐逻辑）
        - hash_block_size: 计算块哈希时的 token 数（通常等于 block_size）
        """
        assert isinstance(num_gpu_blocks, int) and num_gpu_blocks > 0
        self.num_gpu_blocks = num_gpu_blocks
        self.enable_caching = enable_caching
        self.hash_block_size = hash_block_size
        # All kv-cache blocks.
        # 【中文】所有 KV cache 块的列表，索引即 block_id
        self.blocks: list[KVCacheBlock] = [
            KVCacheBlock(idx) for idx in range(num_gpu_blocks)
        ]
        # Free block queue that constructs and manipulates a doubly linked
        # list of free blocks (including eviction candidates when caching is
        # enabled).
        # 【中文】空闲块队列（双向链表），队头是最该被驱逐的块
        # 启用缓存时，空闲但已缓存的块也在队列中，可作为驱逐候选
        self.free_block_queue = FreeKVCacheBlockQueue(self.blocks)

        # Cache for block lookup
        # 【中文】前缀缓存哈希表：block_hash → KVCacheBlock
        self.cached_block_hash_to_block: BlockHashToBlockMap = BlockHashToBlockMap()

        # To represent a placeholder block with block_id=0.
        # The ref_cnt of null_block is not maintained, needs special care to
        # avoid freeing it.
        # 【中文】空块占位符（block_id=0），用于稀疏注意力等场景
        # 注意：null_block 的引用计数不维护，释放时需特殊处理
        self.null_block = self.free_block_queue.popleft()
        self.null_block.is_null = True

        self.enable_kv_cache_events = enable_kv_cache_events
        # 【中文】KV cache 事件队列，用于分布式 KV cache 同步
        self.kv_event_queue: list[KVCacheEvent] = []

        self.metrics_collector = metrics_collector

    def get_cached_block(
        self, block_hash: BlockHash, kv_cache_group_ids: list[int]
    ) -> list[KVCacheBlock] | None:
        """Get the cached block by the block hash for each group in
        `kv_cache_group_ids`, or None if cache miss for any group.
        If there are duplicated blocks, we return the first block in the cache.

        Args:
            block_hash: The hash value of the block.
            kv_cache_group_ids: The ids of the KV cache groups.

        Returns:
            The cached blocks if exists, or None.

        【中文说明】根据块哈希查询所有 KV cache group 的缓存块。

        用途：前缀缓存命中检查
        - 输入：block_hash（基于 token 序列计算） + 所有 group_id
        - 输出：每个 group 的缓存块列表，或 None（任意 group 未命中）

        为什么需要查询所有 group？
        - 混合注意力模型需要确保每个 group 都有缓存命中
        - 只有全部命中才算有效的前缀缓存命中
        """
        cached_blocks = []
        for group_id in kv_cache_group_ids:
            # 【中文】为每个 group 构造复合键并查询
            block_hash_with_group_id = make_block_hash_with_group_id(
                block_hash, group_id
            )
            block = self.cached_block_hash_to_block.get_one_block(
                block_hash_with_group_id
            )
            # 【中文】任意一个 group 未命中 → 整体返回 None
            if not block:
                return None
            cached_blocks.append(block)
        return cached_blocks

    def cache_full_blocks(
        self,
        request: Request,
        blocks: list[KVCacheBlock],
        num_cached_blocks: int,
        num_full_blocks: int,
        block_size: int,
        kv_cache_group_id: int,
    ) -> None:
        """Cache a list of full blocks for prefix caching.
        This function takes a list of blocks that will have their block hash
        metadata to be updated and cached. Given a request, it updates the
        metadata for each block and caching it in the
        `cached_block_hash_to_block`.
        The block hashes values are computed by the Request object immediately
        when it is created and when new tokens are appended.

        Args:
            request: The request to cache the blocks.
            blocks: All blocks in the request.
            num_cached_blocks: The number of blocks that are already cached.
            num_full_blocks: The number of blocks that are full and should
                be cached after this function.
            block_size: Number of tokens in each block.
            kv_cache_group_id: The id of the KV cache group.

        【中文说明】将已填满的块加入前缀缓存。

        触发时机：当请求的某个块被填满（达到 block_size 个 token）时调用。

        核心流程：
        1. 提取新填满的块 [num_cached_blocks, num_full_blocks)
        2. 为每个块设置 block_hash 并插入缓存哈希表
        3. （可选）生成 KV cache 事件用于分布式同步

        关键概念：
        - "full block": 已填满 block_size 个 token 的块，可被缓存复用
        - block_hash: 基于 token 序列计算的哈希，用于前缀匹配
        """
        if num_cached_blocks >= num_full_blocks:
            # 【中文】没有新填满的块，直接返回
            return
        new_full_blocks = blocks[num_cached_blocks:num_full_blocks]
        assert len(request.block_hashes) >= num_full_blocks
        if block_size == self.hash_block_size:
            # Common case.
            # 【中文】常见情况：block_size 与哈希计算粒度一致
            block_hashes: BlockHashList = request.block_hashes
        else:
            # block_size is a multiple of hash_block_size. This happens when
            # different KV cache groups have different block sizes.
            # 【中文】block_size 是 hash_block_size 的倍数（混合注意力场景）
            assert block_size % self.hash_block_size == 0
            # Recalculate block_hashes at the granularity of block_size, using
            # the original block_hashes (at the granularity of hash_block_size).
            # 【中文】按实际 block_size 重新计算哈希粒度
            block_hashes = BlockHashListWithBlockSize(
                request.block_hashes, self.hash_block_size, block_size
            )

        new_block_hashes = block_hashes[num_cached_blocks:]
        # 【中文】如果启用事件，收集新哈希用于事件通知
        new_hashes: list[ExternalBlockHash] | None = (
            [] if self.enable_kv_cache_events else None
        )
        for i, blk in enumerate(new_full_blocks):
            # Some blocks may be null blocks when enabling sparse attention like
            # sliding window attention, or Mamba models with prefix-caching in
            # align mode. We skip null blocks here.
            # 【中文】跳过空块（稀疏注意力/Mamba 模型的占位块）
            if blk.is_null:
                continue
            assert blk.block_hash is None
            block_hash = new_block_hashes[i]

            # Update and added the full block to the cache.
            # 【中文】设置块的哈希并插入缓存表
            block_hash_with_group_id = make_block_hash_with_group_id(
                block_hash, kv_cache_group_id
            )
            blk.block_hash = block_hash_with_group_id
            self.cached_block_hash_to_block.insert(block_hash_with_group_id, blk)
            if new_hashes is not None:
                new_hashes.append(maybe_convert_block_hash(block_hash))

        # 【中文】生成 KV cache 存储事件（用于分布式 KV cache 同步）
        if self.enable_kv_cache_events:
            if num_cached_blocks == 0:
                parent_block_hash: ExternalBlockHash | None = None
            else:
                parent_block_hash = maybe_convert_block_hash(
                    block_hashes[num_cached_blocks - 1]
                )

            # Calculate token range for the blocks being cached
            start_token_idx = num_cached_blocks * block_size
            end_token_idx = num_full_blocks * block_size

            # Generate extra keys for each block individually.
            # Each block may have different extra_keys (e.g., different MM
            # features, or cache_salt only for the first block).
            # Skip null blocks to match the length of new_hashes.
            # 【中文】为每个块生成额外键（如多模态特征、cache_salt 等）
            extra_keys_list: list[tuple[Any, ...] | None] = []
            curr_mm_idx = 0
            for i in range(num_cached_blocks, num_full_blocks):
                if blocks[i].is_null:
                    continue
                block_start = i * block_size
                block_end = block_start + block_size
                extra_keys, curr_mm_idx = generate_block_hash_extra_keys(
                    request, block_start, block_end, curr_mm_idx
                )
                extra_keys_list.append(extra_keys)

            self.kv_event_queue.append(
                BlockStored(
                    block_hashes=new_hashes,
                    parent_block_hash=parent_block_hash,
                    token_ids=request.all_token_ids[start_token_idx:end_token_idx],
                    block_size=block_size,
                    lora_id=request.lora_request.adapter_id
                    if request.lora_request
                    else None,
                    medium=MEDIUM_GPU,
                    lora_name=request.lora_request.name
                    if request.lora_request
                    else None,
                    extra_keys=extra_keys_list if extra_keys_list else None,
                    group_idx=kv_cache_group_id,
                )
            )

    def get_new_blocks(self, num_blocks: int) -> list[KVCacheBlock]:
        """Get new blocks from the free block pool.

        Note that we do not check block cache in this function.

        Args:
            num_blocks: The number of blocks to allocate.

        Returns:
            A list of new block.

        【中文说明】从空闲块池分配新块。

        注意：此函数不检查前缀缓存命中，直接分配新物理块。

        分配逻辑：
        1. 从 free_block_queue 队头取出块（最该被驱逐的）
        2. 如果块有缓存哈希，触发驱逐（清除缓存条目）
        3. 增加引用计数 ref_cnt

        与前缀缓存的关系：
        - 前缀缓存命中时使用 touch() 而非此函数
        - 此函数用于缓存未命中或新请求的块分配
        """
        if num_blocks > self.get_num_free_blocks():
            raise ValueError(f"Cannot get {num_blocks} free blocks from the pool")

        # 【中文】从空闲队列头部取出块（队头 = 最该被驱逐的块）
        ret: list[KVCacheBlock] = self.free_block_queue.popleft_n(num_blocks)

        # In order to only iterate the list once, we duplicated code a bit
        # 【中文】为避免多次遍历列表，代码略有重复
        if self.enable_caching:
            for block in ret:
                # 【中文】如果块在缓存中，驱逐它（释放缓存条目）
                self._maybe_evict_cached_block(block)
                assert block.ref_cnt == 0
                block.ref_cnt += 1
                if self.metrics_collector:
                    self.metrics_collector.on_block_allocated(block)
        else:
            for block in ret:
                assert block.ref_cnt == 0
                block.ref_cnt += 1
                if self.metrics_collector:
                    self.metrics_collector.on_block_allocated(block)
        return ret

    def _maybe_evict_cached_block(self, block: KVCacheBlock) -> bool:
        """
        If a block is cached in `cached_block_hash_to_block`, we reset its hash
        metadata and evict it from the cache.

        Args:
            block: The block to evict.

        Returns:
            True if the block is evicted, False otherwise.

        【中文说明】尝试驱逐已缓存的块。

        驱逐条件：块有 block_hash 且存在于缓存哈希表中

        驱逐操作：
        1. 从 cached_block_hash_to_block 中移除
        2. 重置块的 block_hash 为 None
        3. （可选）生成 BlockRemoved 事件

        注意：只清除缓存条目，块本身仍可被使用
        """
        # Clean up metrics tracking first to prevent leaks
        # 【中文】先清理指标追踪，防止内存泄漏
        if self.metrics_collector:
            self.metrics_collector.on_block_evicted(block)

        block_hash = block.block_hash
        if block_hash is None:
            # The block doesn't have hash, eviction is not needed
            # 【中文】块没有哈希，无需驱逐
            return False

        if self.cached_block_hash_to_block.pop(block_hash, block.block_id) is None:
            # block not found in cached_block_hash_to_block,
            # eviction is not needed
            # 【中文】块不在缓存哈希表中，无需驱逐
            return False

        # 【中文】重置块的哈希元数据
        block.reset_hash()

        # 【中文】生成块移除事件
        if self.enable_kv_cache_events:
            self.kv_event_queue.append(
                BlockRemoved(
                    block_hashes=[maybe_convert_block_hash(get_block_hash(block_hash))],
                    medium=MEDIUM_GPU,
                    group_idx=get_group_id(block_hash),
                )
            )
        return True

    def touch(self, blocks: Sequence[KVCacheBlock]) -> None:
        """Touch a block increases its reference count by 1, and may remove
        the block from the free queue. This is used when a block is hit by
        another request with the same prefix.

        Args:
            blocks: A list of blocks to touch.

        【中文说明】"触摸"块，增加引用计数。

        使用场景：前缀缓存命中时，复用已有块。

        触摸操作：
        1. 如果块在空闲队列中（ref_cnt=0），从队列移除
        2. 增加引用计数 ref_cnt += 1

        为什么叫 "touch"？
        - 类似操作系统的 page touch，表示"正在使用"
        - 防止被驱逐（从空闲队列移除）
        """
        for block in blocks:
            # ref_cnt=0 means this block is in the free list (i.e. eviction
            # candidate), so remove it.
            # 【中文】ref_cnt=0 表示块在空闲队列中，需要移除以防止被驱逐
            if block.ref_cnt == 0 and not block.is_null:
                self.free_block_queue.remove(block)
            block.ref_cnt += 1
            if self.metrics_collector:
                self.metrics_collector.on_block_accessed(block)

    def free_blocks(self, ordered_blocks: Iterable[KVCacheBlock]) -> None:
        """Free a list of blocks. The blocks should be ordered by their
        eviction priority, where the first block will be evicted first.

        Args:
            ordered_blocks: A list of blocks to free ordered by their eviction
                priority.

        【中文说明】释放块列表，归还到空闲队列。

        释放逻辑：
        1. 减少每个块的引用计数 ref_cnt -= 1
        2. ref_cnt 降为 0 的块加入空闲队列尾部

        驱逐顺序：
        - 块按驱逐优先级排序输入
        - 加入队列尾部，表示"最不该被驱逐"
        - 队头是最该被驱逐的块

        注意：释放后块仍可能保留在缓存哈希表中（用于前缀缓存）
        """
        # Materialize the iterable to allow multiple passes.
        # 【中文】物化迭代器以便多次遍历
        blocks_list = list(ordered_blocks)
        for block in blocks_list:
            block.ref_cnt -= 1
        # 【中文】只有 ref_cnt=0 且非 null 的块才加入空闲队列
        self.free_block_queue.append_n(
            [block for block in blocks_list if block.ref_cnt == 0 and not block.is_null]
        )

    def evict_blocks(self, block_ids: set[int]) -> None:
        """evict blocks from the prefix cache by their block IDs.

        only evicts blocks that are currently cached (have a hash). blocks
        with ref_cnt > 0 are not freed from the block pool, only evicted
        from the prefix cache hash table.

        Args:
            block_ids: Set of block IDs to evict from cache.

        【中文说明】根据 block_id 集合批量驱逐缓存块。

        与 free_blocks 的区别：
        - free_blocks: 释放块的使用权（减少引用计数）
        - evict_blocks: 清除块的缓存条目（从哈希表移除）

        应用场景：
        - KV connector（分布式 KV cache）接收到 worker 的驱逐信号
        - 块仍在使用（ref_cnt > 0）但需要清除缓存条目

        注意：ref_cnt > 0 的块不会被释放，只从缓存哈希表中移除
        """
        for block_id in block_ids:
            assert block_id < len(self.blocks), (
                f"Invalid block_id {block_id} >= {len(self.blocks)}. "
                f"This indicates a bug in the KV connector - workers should "
                f"only report block IDs that were allocated by the scheduler."
            )
            block = self.blocks[block_id]
            self._maybe_evict_cached_block(block)

    def reset_prefix_cache(self) -> bool:
        """Reset prefix cache. This function may be used in RLHF
        flows to invalid prefix caching after the weights are updated,
        or used for resetting prefix caching status for benchmarking.

        Returns:
            bool: True if the prefix cache is successfully reset,
            False otherwise.

        【中文说明】重置前缀缓存。

        使用场景：
        1. RLHF 训练流程：模型权重更新后，旧缓存失效
        2. 性能测试：清除缓存状态以获得准确的基准测试结果

        重置条件：
        - 所有块必须已释放（除了 null_block）
        - 否则返回 False 表示重置失败

        重置操作：
        1. 清空缓存哈希表
        2. 重置所有块的 block_hash 为 None
        """
        num_used_blocks = self.num_gpu_blocks - self.get_num_free_blocks()
        if num_used_blocks != 1:  # The null block is always marked as used
            # 【中文】只有 null_block 应该在使用中
            logger.warning(
                "Failed to reset prefix cache because some "
                "blocks (%d) are not freed yet",
                num_used_blocks - 1,
            )
            return False

        # Remove all hashes so that no new blocks will hit.
        # 【中文】清空缓存哈希表，新的请求将无法命中旧缓存
        self.cached_block_hash_to_block = BlockHashToBlockMap()

        # Remove all hashes from all blocks.
        # 【中文】重置所有块的哈希元数据
        for block in self.blocks:
            block.reset_hash()

        if self.metrics_collector:
            self.metrics_collector.reset()

        logger.info("Successfully reset prefix cache")

        if self.enable_kv_cache_events:
            self.kv_event_queue.append(AllBlocksCleared())

        return True

    def get_num_free_blocks(self) -> int:
        """Get the number of free blocks in the pool.

        Returns:
            The number of free blocks.

        【中文说明】获取空闲块数量。
        """
        return self.free_block_queue.num_free_blocks

    def get_usage(self) -> float:
        """Get the KV cache usage.

        Returns:
            The KV cache usage (between 0.0 and 1.0).

        【中文说明】获取 KV cache 使用率（0.0 ~ 1.0）。

        计算方式：1.0 - (空闲块数 / 总可用块数)
        注意：总可用块数 = num_gpu_blocks - 1（排除 null_block）
        """

        # Subtract 1 to account for null block.
        # 【中文】减去 null_block 占用的一个块
        total_gpu_blocks = self.num_gpu_blocks - 1
        if not total_gpu_blocks:
            return 0
        return 1.0 - (self.get_num_free_blocks() / total_gpu_blocks)

    def take_events(self) -> list[KVCacheEvent]:
        """Atomically takes all events and clears the queue.

        Returns:
            A list of KV cache events.

        【中文说明】原子地取出所有 KV cache 事件并清空队列。

        用途：分布式 KV cache 同步
        - BlockStored: 块被缓存时生成
        - BlockRemoved: 块被驱逐时生成
        - AllBlocksCleared: 缓存重置时生成
        """
        if not self.enable_kv_cache_events:
            return []
        events = self.kv_event_queue
        self.kv_event_queue = []
        return events
