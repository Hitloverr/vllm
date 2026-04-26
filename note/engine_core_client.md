# EngineCoreClient 架构详解

本文档详细描述 vLLM v1 中 `EngineCoreClient` 的三种实现及其架构设计。

## 概述

`EngineCoreClient` 是连接上层引擎（LLMEngine / AsyncLLM）与底层核心引擎（EngineCore）的桥梁。根据使用场景不同，提供三种实现：

- **InprocClient**：进程内客户端，EngineCore 在同一进程运行
- **SyncMPClient**：同步多进程客户端，通过 ZMQ 与后台进程通信
- **AsyncMPClient**：异步多进程客户端，支持 asyncio 异步接口

## 选择逻辑

```python
# v1/engine/core_client.py

@staticmethod
def make_client(
    multiprocess_mode: bool,
    asyncio_mode: bool,
    vllm_config: VllmConfig,
    executor_class: type[Executor],
    log_stats: bool,
) -> "EngineCoreClient":
    
    if multiprocess_mode and asyncio_mode:
        return AsyncMPClient(...)      # AsyncLLM 使用
    
    if multiprocess_mode and not asyncio_mode:
        return SyncMPClient(...)       # LLM 多进程模式
    
    return InprocClient(...)           # LLM 默认（单进程）
```

选择矩阵：

| multiprocess_mode | asyncio_mode | Client 类型 | 使用场景 |
|-------------------|--------------|-------------|----------|
| False | False | InprocClient | LLM 默认模式 |
| True | False | SyncMPClient | LLM 多进程模式 |
| True | True | AsyncMPClient | AsyncLLM |

## 三种实现对比

| 特性 | InprocClient | SyncMPClient | AsyncMPClient |
|------|-------------|--------------|---------------|
| **EngineCore 位置** | 同进程内 | 后台独立进程 | 后台独立进程 |
| **通信方式** | 直接调用 | ZMQ socket + Thread | ZMQ socket + asyncio |
| **调用方式** | 同步阻塞 | 同步阻塞 | 异步 (async/await) |
| **输出队列** | 无需队列 | `queue.Queue` | `asyncio.Queue` |
| **进程隔离** | 无 | 有 | 有 |
| **适用场景** | LLM (默认) | LLM (多进程模式) | AsyncLLM |

## 架构图

### InprocClient（进程内）

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          InprocClient                                        │
│                    (LLM 默认模式，单进程)                                      │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                        同一个进程                                     │   │
│  │                                                                     │   │
│  │   LLMEngine                                                         │   │
│  │       │                                                             │   │
│  │       ▼                                                             │   │
│  │   InprocClient                                                      │   │
│  │       │                                                             │   │
│  │       │  直接调用 engine_core.step_fn()                              │   │
│  │       │  无通信开销，无进程间同步                                      │   │
│  │       ▼                                                             │   │
│  │   EngineCore                                                        │   │
│  │       │                                                             │   │
│  │       ├── Scheduler                                                 │   │
│  │       ├── KVCacheManager                                            │   │
│  │       └── ModelExecutor                                             │   │
│  │                                                                     │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
│  特点：                                                                      │
│  - 最简单、最直接的实现                                                       │
│  - EngineCore 直接在主进程中运行                                              │
│  - 调用 step_fn() 同步执行                                                   │
│  - 适合离线批量处理场景                                                       │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### SyncMPClient（同步多进程）

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          SyncMPClient                                        │
│                    (LLM 多进程模式)                                            │
│                                                                             │
│  ┌──────────────────────────┐                  ┌───────────────────────┐   │
│  │      主进程              │                  │   后台进程             │   │
│  │                          │                  │                       │   │
│  │   LLMEngine              │                  │   EngineCoreProc      │   │
│  │       │                  │                  │       │               │   │
│  │       ▼                  │                  │       ▼               │   │
│  │   SyncMPClient           │                  │   EngineCore          │   │
│  │       │                  │   ZMQ Socket     │       │               │   │
│  │       │                  │                  │       ├── Scheduler   │   │
│  │       ├── input_socket   │   ──Request──▶   │       ├── KVCacheMgr  │   │
│  │       │    (发送请求)    │                  │       └── ModelExec   │   │
│  │       │                  │                  │                       │   │
│  │       ├── output_socket  │   ◀─Output───    │                       │   │
│  │       │    (接收输出)    │                  │                       │   │
│  │       │                  │                  │                       │   │
│  │       ├── outputs_queue  │                  │                       │   │
│  │       │  (queue.Queue)   │                  │                       │   │
│  │       │                  │                  │                       │   │
│  │       └── Thread         │                  │                       │   │
│  │         (process_outputs │                  │                       │   │
│  │          _socket)        │                  │                       │   │
│  │                          │                  │                       │   │
│  └──────────────────────────┘                  └───────────────────────┘   │
│                                                                             │
│  特点：                                                                      │
│  - EngineCore 在独立后台进程运行                                              │
│  - 通过 ZMQ socket 进行进程间通信                                             │
│  - 后台线程监听 output_socket，放入 queue                                     │
│  - 主线程通过 queue.get() 同步获取输出                                        │
│  - 进程隔离，崩溃不影响主进程                                                  │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### AsyncMPClient（异步多进程）

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          AsyncMPClient                                       │
│                    (AsyncLLM 在线服务)                                        │
│                                                                             │
│  ┌──────────────────────────┐                  ┌───────────────────────┐   │
│  │      主进程              │                  │   后台进程             │   │
│  │                          │                  │                       │   │
│  │   AsyncLLM               │                  │   EngineCoreProc      │   │
│  │       │                  │                  │       │               │   │
│  │       ▼                  │                  │       ▼               │   │
│  │   AsyncMPClient          │                  │   EngineCore          │   │
│  │       │                  │   ZMQ Socket     │       │               │   │
│  │       │                  │                  │       ├── Scheduler   │   │
│  │       ├── input_socket   │   ──Request──▶   │       ├── KVCacheMgr  │   │
│  │       │    (asyncio)     │                  │       └── ModelExec   │   │
│  │       │                  │                  │                       │   │
│  │       ├── output_socket  │   ◀─Output───    │                       │   │
│  │       │    (asyncio)     │                  │                       │   │
│  │       │                  │                  │                       │   │
│  │       ├── outputs_queue  │                  │                       │   │
│  │       │  (asyncio.Queue) │                  │                       │   │
│  │       │                  │                  │                       │   │
│  │       └── asyncio Task   │                  │                       │   │
│  │         (_ensure_output  │                  │                       │   │
│  │          _queue_task)    │                  │                       │   │
│  │                          │                  │                       │   │
│  └──────────────────────────┘                  └───────────────────────┘   │
│                                                                             │
│  特点：                                                                      │
│  - EngineCore 在独立后台进程运行                                              │
│  - 使用 asyncio.ZMQ socket 进行异步通信                                       │
│  - asyncio Task 监听 output_socket                                           │
│  - 通过 await outputs_queue.get() 异步获取输出                                │
│  - 支持多请求并发处理                                                         │
│  - 主进程可同时处理 HTTP 请求和引擎输出                                        │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

## 代码详解

### InprocClient

```python
# v1/engine/core_client.py

class InprocClient(EngineCoreClient):
    """
    InprocClient: client for in-process EngineCore. 
    EngineCore setup in this process (no busy loop).
    """
    
    def __init__(self, *args, **kwargs):
        # 直接在当前进程创建 EngineCore
        self.engine_core = EngineCore(*args, **kwargs)

    def get_output(self) -> EngineCoreOutputs:
        # 直接调用 step_fn()，无需任何通信
        outputs, model_executed = self.engine_core.step_fn()
        self.engine_core.post_step(model_executed=model_executed)
        return outputs and outputs.get(0) or EngineCoreOutputs()

    def add_request(self, request: EngineCoreRequest) -> None:
        # 直接调用 add_request()
        req, request_wave = self.engine_core.preprocess_add_request(request)
        self.engine_core.add_request(req, request_wave)

    def abort_requests(self, request_ids: list[str]) -> None:
        if len(request_ids) > 0:
            self.engine_core.abort_requests(request_ids)

    def shutdown(self, timeout: float | None = None) -> None:
        self.engine_core.shutdown()
```

**关键特点**：
- 无 IPC（进程间通信）开销
- 调用直接、响应最快
- EngineCore 与主进程共享内存空间

### SyncMPClient

```python
# v1/engine/core_client.py

class SyncMPClient(MPClient):
    """Synchronous client for multi-proc EngineCore."""
    
    def __init__(self, vllm_config, executor_class, log_stats):
        super().__init__(
            asyncio_mode=False,
            vllm_config=vllm_config,
            executor_class=executor_class,
            log_stats=log_stats,
        )
        
        # 使用 Python 标准库的 queue.Queue
        self.outputs_queue = queue.Queue[EngineCoreOutputs | Exception]()
        
        # 启动后台线程监听 ZMQ output socket
        def process_outputs_socket():
            assert isinstance(out_socket, zmq.Socket)
            while True:
                # 从 socket 接收数据
                msg = out_socket.recv_multipart()
                outputs = decoder.decode(msg[1])
                # 放入 queue
                outputs_queue.put(outputs)
        
        Thread(target=process_outputs_socket, daemon=True).start()

    def get_output(self) -> EngineCoreOutputs:
        # 从 queue 取结果（阻塞等待）
        outputs = self.outputs_queue.get()
        if isinstance(outputs, Exception):
            raise outputs
        return outputs

    def add_request(self, request: EngineCoreRequest) -> None:
        # 通过 ZMQ socket 发送请求
        self._send_input(EngineCoreRequestType.ADD_REQUEST, request)

    def abort_requests(self, request_ids: list[str]) -> None:
        if len(request_ids) > 0:
            self._send_input(EngineCoreRequestType.ABORT_REQUESTS, request_ids)
```

**关键特点**：
- ZMQ socket 进行 IPC
- 后台线程处理 socket → queue 的转换
- 主线程通过 `queue.get()` 同步等待

### AsyncMPClient

```python
# v1/engine/core_client.py

class AsyncMPClient(MPClient):
    """Asyncio-compatible client for multi-proc EngineCore."""
    
    def __init__(self, vllm_config, executor_class, log_stats, ...):
        super().__init__(
            asyncio_mode=True,
            vllm_config=vllm_config,
            executor_class=executor_class,
            log_stats=log_stats,
            client_addresses=client_addresses,
        )
        
        # 使用 asyncio.Queue
        self.outputs_queue = asyncio.Queue[EngineCoreOutputs | Exception]()
        
        # 启动 asyncio Task 监听 output socket
        self._ensure_output_queue_task()

    def _ensure_output_queue_task(self):
        """启动后台 asyncio Task 处理 output socket"""
        if self._output_task is None:
            self._output_task = asyncio.create_task(
                self._process_outputs_socket()
            )

    async def _process_outputs_socket(self):
        """后台 Task：从 socket 接收数据，放入 asyncio.Queue"""
        while True:
            msg = await self.output_socket.recv_multipart()
            outputs = self.decoder.decode(msg[1])
            await self.outputs_queue.put(outputs)

    async def get_output_async(self) -> EngineCoreOutputs:
        # 异步从 queue 取结果
        outputs = await self.outputs_queue.get()
        if isinstance(outputs, Exception):
            raise outputs
        return outputs

    async def add_request_async(self, request: EngineCoreRequest) -> None:
        # 异步发送请求
        await self._send_input_async(EngineCoreRequestType.ADD_REQUEST, request)

    async def abort_requests_async(self, request_ids: list[str]) -> None:
        if len(request_ids) > 0:
            await self._send_input_async(
                EngineCoreRequestType.ABORT_REQUESTS, request_ids
            )
```

**关键特点**：
- 使用 `asyncio.ZMQ` 进行异步 IPC
- asyncio Task 代替 Thread
- `await queue.get()` 异步等待
- 支持多请求并发处理

## MPClient 公共基类

`SyncMPClient` 和 `AsyncMPClient` 都继承自 `MPClient`，共享多进程相关逻辑：

```python
# v1/engine/core_client.py

class MPClient(EngineCoreClient):
    """Multi-process client base class."""
    
    def __init__(
        self,
        asyncio_mode: bool,
        vllm_config: VllmConfig,
        executor_class: type[Executor],
        log_stats: bool,
        client_addresses: dict[str, str] | None = None,
    ):
        # 创建 ZMQ context
        self.ctx = zmq.Context() if not asyncio_mode else zmq.asyncio.Context()
        
        # 获取 ZMQ socket 地址
        addresses = get_engine_zmq_addresses(vllm_config)
        
        # 创建 input/output sockets
        self.input_socket = make_zmq_socket(self.ctx, addresses.input, 'send')
        self.output_socket = make_zmq_socket(self.ctx, addresses.output, 'recv')
        
        # 启动 EngineCoreProc 后台进程
        self.proc_manager = launch_core_engines(
            vllm_config,
            executor_class,
            log_stats,
            addresses,
        )
        
        # 编码器/解码器（用于序列化请求和输出）
        self.encoder = MsgpackEncoder()
        self.decoder = MsgpackDecoder()
        
        # 等待 EngineCoreProc 启动完成
        self._wait_for_engine_ready()
```

## 通信协议

### 请求发送格式

```
发送格式：(Identity, RequestType, SerializedRequest)

Identity: 用于区分不同请求（可选）
RequestType: EngineCoreRequestType 枚举值
  - ADD_REQUEST: 添加请求
  - ABORT_REQUESTS: 中止请求
  - UTILITY: 工具方法调用
SerializedRequest: msgpack 序列化的请求数据
```

### 输出接收格式

```
接收格式：(Identity, SerializedOutput)

SerializedOutput: EngineCoreOutputs 的 msgpack 序列化数据

EngineCoreOutputs:
  - outputs: list[EngineCoreOutput]  # 每个请求的输出
  - scheduler_stats: SchedulerStats  # 调度统计
  - timestamp: float                  # 时间戳
```

## 为什么 AsyncLLM 必须使用多进程？

```python
# v1/engine/core_client.py

if asyncio_mode and not multiprocess_mode:
    raise NotImplementedError(
        "Running EngineCore in asyncio without multiprocessing "
        "is not currently supported."
    )
```

**原因**：

1. **主进程不能被阻塞**：AsyncLLM 需要同时处理：
   - HTTP 请求接收
   - 流式输出发送
   - 多用户并发连接

2. **EngineCore 计算耗时**：每次 forward 可能需要几十毫秒到几秒，如果同步运行会阻塞整个事件循环

3. **进程隔离**：EngineCore 崩溃不影响主进程（HTTP 服务可以继续运行）

## 使用场景对比

### LLM (离线推理) 使用 InprocClient

```python
# 批量处理，等待完成，无并发需求
from vllm import LLM

llm = LLM(model="meta-llama/Llama-2-7b-hf")
outputs = llm.generate(prompts)  # 阻塞等待所有结果
```

**特点**：
- 单进程，简单直接
- 无 IPC 开销，性能最优
- 批量处理完成后才返回

### LLM (多进程模式) 使用 SyncMPClient

```python
# 进程隔离，崩溃不影响主进程
import vllm.envs as envs
envs.VLLM_ENABLE_V1_MULTIPROCESSING = True

llm = LLM(model="...")
outputs = llm.generate(prompts)
```

**特点**：
- EngineCore 在独立进程
- 进程隔离，更安全
- 同步阻塞，但引擎崩溃不会影响主进程

### AsyncLLM 使用 AsyncMPClient

```python
# HTTP 服务，流式输出，多用户并发
async_llm = AsyncLLM.from_vllm_config(vllm_config)

async def stream_generate(prompt):
    async for output in async_llm.generate(prompt):
        yield output  # 流式返回每个 token

# HTTP SSE 响应
@app.post("/generate")
async def generate(request):
    return StreamingResponse(
        stream_generate(request.prompt),
        media_type="text/event-stream"
    )
```

**特点**：
- 异步非阻塞
- 支持多请求并发
- 流式输出
- EngineCore 进程隔离

## 总结

| Client | 进程模型 | 通信方式 | 接口类型 | 典型场景 |
|--------|---------|---------|---------|---------|
| **InprocClient** | 单进程 | 直接调用 | 同步 | LLM 默认（批量离线推理） |
| **SyncMPClient** | 多进程 | ZMQ + Thread | 同步 | LLM 多进程模式 |
| **AsyncMPClient** | 多进程 | ZMQ + asyncio | 异步 | AsyncLLM（HTTP 服务） |

**设计原则**：
- 离线推理 → 简单优先 → InprocClient
- 在线服务 → 并发优先 → AsyncMPClient（必须多进程）
- 进程隔离需求 → SyncMPClient / AsyncMPClient