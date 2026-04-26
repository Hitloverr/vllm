# LLM 与 AsyncLLM 接口详解

本文档详细对比 vLLM v1 中两个核心入口类：`LLM`（离线推理）和 `AsyncLLM`（在线服务）。

## 对比总结

| 特性 | LLM (entrypoints/llm.py) | AsyncLLM (v1/engine/async_llm.py) |
|------|--------------------------|-----------------------------------|
| **用途** | 离线推理 | 在线服务 |
| **调用方式** | 同步阻塞 `generate()` | 异步流式 `generate()` |
| **返回类型** | 完整结果列表 | `AsyncGenerator` 流式生成 |
| **进程模式** | 单进程（默认）或多进程 | 必须多进程 |
| **EngineCore 位置** | 同进程（InprocClient） | 后台独立进程（AsyncMPClient） |
| **典型场景** | 批量处理脚本 | HTTP API 服务器 |
| **底层引擎** | LLMEngine | EngineCoreClient |

## 架构关系图

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           用户使用场景                                        │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   离线推理                          在线服务                              │
│   ┌─────────────────────┐          ┌─────────────────────┐               │
│   │                     │          │                     │               │
│   │  python script.py   │          │  vllm serve ...     │               │
│   │                     │          │                     │               │
│   │  llm = LLM(...)     │          │  或 HTTP API 调用    │               │
│   │  output = generate()│          │                     │               │
│   │                     │          │                     │               │
│   └─────────────────────┘          └─────────────────────┘               │
│           │                                    │                           │
│           ▼                                    ▼                           │
│   ┌─────────────────────┐          ┌─────────────────────┐               │
│   │        LLM          │          │      AsyncLLM       │               │
│   │ (entrypoints/llm.py)│          │ (v1/engine/async_llm.py)│            │
│   │                     │          │                     │               │
│   │  - 同步接口          │          │  - 异步接口          │               │
│   │  - 批量处理          │          │  - 流式输出          │               │
│   │  - 多种任务支持       │          │  - 多进程模式        │               │
│   └─────────────────────┘          └─────────────────────┘               │
│           │                                    │                           │
│           ▼                                    ▼                           │
│   ┌─────────────────────┐          ┌─────────────────────────────────┐   │
│   │     LLMEngine       │          │       EngineCoreClient          │   │
│   │ (v1/engine/llm_engine.py)│      │     (AsyncMPClient)             │   │
│   │                     │          │                                 │   │
│   │  - InputProcessor   │          │  ┌───────────────────────────┐ │   │
│   │  - OutputProcessor  │          │  │  EngineCoreProc (后台进程) │ │   │
│   │  - InprocClient     │          │  │  - 独立进程运行             │ │   │
│   │  - step() 同步循环   │          │  │  - ZMQ socket 通信         │ │   │
│   │                     │          │  │  - EngineCore 实例         │ │   │
│   └─────────────────────┘          │  └───────────────────────────┘ │   │
│                                    └─────────────────────────────────┘   │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
                        ┌─────────────────────────┐
                        │       EngineCore        │
                        │   (v1/engine/core.py)   │
                        │                         │
                        │  - Scheduler            │
                        │  - KVCacheManager       │
                        │  - ModelExecutor        │
                        └─────────────────────────┘
```

---

## LLM 类详解

### 类定义

位于 `vllm/entrypoints/llm.py`，是离线推理的主要入口。

```python
class LLM:
    """An LLM for generating texts from given prompts and sampling parameters.

    This class includes a tokenizer, a language model (possibly distributed
    across multiple GPUs), and GPU memory space allocated for intermediate
    states (aka KV cache).
    """
```

### 初始化参数

```python
def __init__(
    self,
    model: str,                           # 模型名称或路径
    *,
    runner: RunnerOption = "auto",        # 运行器类型：generate/pooling
    convert: ConvertOption = "auto",     # 模型转换选项
    tokenizer: str | None = None,         # tokenizer 路径
    tokenizer_mode: TokenizerMode = "auto",
    skip_tokenizer_init: bool = False,
    trust_remote_code: bool = False,
    tensor_parallel_size: int = 1,        # TP 并行数
    dtype: ModelDType = "auto",           # 数据类型
    quantization: QuantizationMethods | None = None,
    revision: str | None = None,
    seed: int = 0,
    gpu_memory_utilization: float = 0.92, # GPU 显存利用率
    kv_cache_memory_bytes: int | None = None,  # KV cache 大小
    cpu_offload_gb: float = 0,            # CPU offload 大小
    enforce_eager: bool = False,          # 强制 eager 模式
    compilation_config: ...,              # 编译配置
    attention_config: ...,                # 注意力配置
    **kwargs,
) -> None:
```

### 核心方法

#### generate - 文本生成

```python
def generate(
    self,
    prompts: PromptType | Sequence[PromptType],
    sampling_params: SamplingParams | Sequence[SamplingParams] | None = None,
    *,
    use_tqdm: bool = True,                # 显示进度条
    lora_request: LoRARequest | None = None,
    priority: list[int] | None = None,
    tokenization_kwargs: dict[str, Any] | None = None,
    mm_processor_kwargs: dict[str, Any] | None = None,
) -> list[RequestOutput]:
    """生成文本补全。

    自动批处理所有 prompts，考虑内存约束。
    一次性返回所有结果。
    """
```

#### chat - 聊天接口

```python
def chat(
    self,
    messages: list[ChatCompletionMessageParam] | Sequence[list[ChatCompletionMessageParam]],
    sampling_params: SamplingParams | None = None,
    *,
    use_tqdm: bool = True,
    lora_request: LoRARequest | None = None,
    chat_template: str | None = None,     # 自定义 chat template
    chat_template_content_format: str = "auto",
    add_generation_prompt: bool = True,
    continue_final_message: bool = False,
    tools: list[dict] | None = None,      # 工具调用
    chat_template_kwargs: dict | None = None,
) -> list[RequestOutput]:
    """聊天接口，将对话转换为 prompt 后调用 generate()。"""
```

#### encode / embed / classify - Embedding 相关

```python
def encode(
    self,
    prompts: PromptType | Sequence[PromptType],
    pooling_params: PoolingParams | None = None,
    *,
    use_tqdm: bool = True,
    lora_request: LoRARequest | None = None,
    pooling_task: PoolingTask | None = None,  # embed/classify/token_classify...
) -> list[PoolingRequestOutput]:
    """对输入进行 pooling，获取隐藏状态。"""

def embed(prompts, ...) -> list[EmbeddingRequestOutput]:
    """便捷方法：获取 embedding 向量。"""

def classify(prompts, ...) -> list[ClassificationRequestOutput]:
    """便捷方法：获取分类 logits。"""

def score(data_1, data_2, ...) -> list[ScoringRequestOutput]:
    """计算相似度分数（cross-encoder 模型）。"""
```

#### beam_search - 束搜索

```python
def beam_search(
    self,
    prompts: list[TokensPrompt | TextPrompt],
    params: BeamSearchParams,
    lora_request: LoRARequest | None = None,
    use_tqdm: bool = False,
    concurrency_limit: int | None = None,
) -> list[BeamSearchOutput]:
    """使用束搜索生成序列。"""
```

#### enqueue / wait_for_completion - 异步模式

```python
def enqueue(
    self,
    prompts: PromptType | Sequence[PromptType],
    sampling_params: SamplingParams | None = None,
    ...
) -> list[str]:
    """将请求加入队列，不等待完成。返回 request_id 列表。"""

def wait_for_completion(
    self,
    output_type: type | None = None,
    *,
    use_tqdm: bool = True,
) -> list[RequestOutput | PoolingRequestOutput]:
    """等待所有入队请求完成，返回结果。"""
```

#### sleep / wake_up - 睡眠模式

```python
def sleep(
    self,
    level: int = 1,           # 0: 暂停调度; 1: offload 权重; 2: 释放所有 GPU 内存
    mode: PauseMode = "abort"
):
    """
    让引擎进入睡眠状态，释放 GPU 资源。
    - Level 0: 暂停调度，继续接收请求
    - Level 1: offload 权重到 CPU，丢弃 KV cache
    - Level 2: 释放所有 GPU 内存（权重 + KV cache）
    """

def wake_up(self, tags: list[str] | None = None):
    """从睡眠模式唤醒。"""
```

#### 其他工具方法

```python
def get_tokenizer(self) -> TokenizerLike:
    """获取 tokenizer。"""

def get_world_size(self, include_dp: bool = True) -> int:
    """获取 world size。"""

def collective_rpc(self, method: str, ...) -> list:
    """在所有 worker 上执行 RPC 调用。"""

def apply_model(self, func: Callable[[nn.Module], Any]) -> list:
    """直接在 worker 的模型上执行函数。"""

def reset_prefix_cache(self, ...) -> bool:
    """重置 prefix cache。"""

def get_metrics(self) -> list[Metric]:
    """获取 Prometheus 指标快照。"""

def start_profile(self, profile_prefix: str | None = None):
    """开始性能分析。"""

def update_weights(self, request: WeightTransferUpdateRequest):
    """更新模型权重（RL 训练场景）。"""
```

### 使用示例

#### 批量文本生成

```python
from vllm import LLM, SamplingParams

llm = LLM(model="meta-llama/Llama-2-7b-hf", tensor_parallel_size=2)

prompts = ["Hello, world!", "The meaning of life is"]
params = SamplingParams(max_tokens=100, temperature=0.8)

outputs = llm.generate(prompts, params)
for output in outputs:
    print(output.outputs[0].text)
```

#### 聊天

```python
messages = [
    [{"role": "user", "content": "Hello!"}],
    [{"role": "user", "content": "How are you?"}],
]
outputs = llm.chat(messages, SamplingParams(max_tokens=50))
```

#### Embedding

```python
from vllm import PoolingParams

llm = LLM(model="BAAI/bge-base-en-v1.5", runner="pooling")
outputs = llm.embed(["Hello world", "Goodbye world"])
```

#### 异步入队模式

```python
# 入队多个请求
request_ids = llm.enqueue(prompts, sampling_params)

# 执行其他操作...

# 等待完成
outputs = llm.wait_for_completion()
```

---

## AsyncLLM 类详解

### 类定义

位于 `vllm/v1/engine/async_llm.py`，是在线服务的主要入口。

```python
class AsyncLLM(EngineClient):
    """An asynchronous wrapper for the vLLM engine.

    为在线服务设计，支持异步流式输出。
    EngineCore 在独立后台进程中运行。
    """
```

### 初始化参数

```python
def __init__(
    self,
    vllm_config: VllmConfig,
    executor_class: type[Executor],
    log_stats: bool,
    usage_context: UsageContext = UsageContext.ENGINE_CONTEXT,
    mm_registry: MultiModalRegistry = MULTIMODAL_REGISTRY,
    log_requests: bool = True,
    start_engine_loop: bool = True,
    stat_loggers: list[StatLoggerFactory] | None = None,
    client_addresses: dict[str, str] | None = None,
    client_count: int = 1,
    client_index: int = 0,
) -> None:

@classmethod
def from_vllm_config(cls, vllm_config, ...) -> "AsyncLLM":
    """从 VllmConfig 创建 AsyncLLM。"""

@classmethod
def from_engine_args(cls, engine_args: AsyncEngineArgs, ...) -> "AsyncLLM":
    """从 EngineArgs 创建 AsyncLLM。"""
```

### 核心方法

#### generate - 异步流式生成

```python
async def generate(
    self,
    prompt: EngineCoreRequest | PromptType | EngineInput | AsyncGenerator[StreamingInput, None],
    sampling_params: SamplingParams,
    request_id: str,
    *,
    prompt_text: str | None = None,
    lora_request: LoRARequest | None = None,
    trace_headers: Mapping[str, str] | None = None,
    priority: int = 0,
    data_parallel_rank: int | None = None,
) -> AsyncGenerator[RequestOutput, None]:
    """
    异步流式生成。

    这是一个 AsyncGenerator，每次 yield 一个 RequestOutput。
    - output_handler 后台任务从 EngineCore 拉取输出
    - generate() 从队列中取出结果并 yield 给调用者
    """
```

#### encode - 异步编码

```python
async def encode(
    self,
    prompt: PromptType | EngineInput,
    pooling_params: PoolingParams,
    request_id: str,
    lora_request: LoRARequest | None = None,
    ...
) -> AsyncGenerator[PoolingRequestOutput, None]:
    """异步执行 pooling/encoding。"""
```

#### add_request / abort - 请求管理

```python
async def add_request(
    self,
    request_id: str,
    prompt: ...,
    params: SamplingParams | PoolingParams,
    ...
) -> RequestOutputCollector:
    """添加请求到引擎。"""

async def abort(self, request_id: str | Iterable[str], internal: bool = False) -> None:
    """中止请求。"""
```

#### pause / resume - 暂停恢复

```python
async def pause_generation(
    self,
    *,
    mode: PauseMode = "abort",  # "abort" / "wait" / "keep"
    clear_cache: bool = True,
):
    """
    暂停生成以允许模型权重更新。
    - mode="abort": 立即中止所有进行中的请求
    - mode="wait": 等待进行中的请求完成
    - mode="keep": 冻结请求，resume 后继续
    """

async def resume_generation(self):
    """恢复生成。"""

async def is_paused(self) -> bool:
    """检查是否暂停。"""
```

#### LoRA 管理

```python
async def add_lora(self, lora_request: LoRARequest) -> bool:
    """加载新的 LoRA adapter。"""

async def remove_lora(self, lora_id: int) -> bool:
    """移除已加载的 LoRA adapter。"""

async def list_loras(self) -> set[int]:
    """列出所有已注册的 adapter。"""

async def pin_lora(self, lora_id: int) -> bool:
    """固定 adapter，防止被驱逐。"""
```

#### 缓存管理

```python
async def reset_prefix_cache(self, reset_running_requests: bool = False, ...) -> bool:
    """重置 prefix cache。"""

async def reset_encoder_cache(self):
    """重置 encoder cache。"""

async def reset_mm_cache(self):
    """重置多模态 cache。"""
```

#### 弹性伸缩

```python
async def scale_elastic_ep(self, new_data_parallel_size: int, drain_timeout: int = 300):
    """
    弹性伸缩：增加或减少 data parallel workers。
    等待现有请求完成后再伸缩。
    """
```

#### 健康检查与统计

```python
async def check_health(self):
    """健康检查。如果引擎已死则抛出异常。"""

async def do_log_stats(self):
    """记录统计信息。"""

async def is_tracing_enabled(self) -> bool:
    """检查是否启用 tracing。"""
```

### 使用示例

#### 流式生成（HTTP SSE）

```python
from vllm.v1.engine.async_llm import AsyncLLM
from vllm import SamplingParams

async_llm = AsyncLLM.from_vllm_config(vllm_config)

async def stream_generate(prompt: str):
    params = SamplingParams(max_tokens=100, temperature=0.8)
    request_id = str(uuid.uuid4())

    async for output in async_llm.generate(prompt, params, request_id):
        # 流式返回每个 token
        if output.outputs:
            yield output.outputs[0].text

# FastAPI 集成
@app.post("/generate")
async def generate(request: GenerateRequest):
    return StreamingResponse(
        stream_generate(request.prompt),
        media_type="text/event-stream"
    )
```

#### 暂停/恢复（权重更新）

```python
# 暂停生成
await async_llm.pause_generation(mode="wait", clear_cache=True)

# 更新权重（RL 训练场景）
await async_llm.update_weights(weight_update_request)

# 恢复生成
await async_llm.resume_generation()
```

#### LoRA 动态加载

```python
from vllm.lora.request import LoRARequest

# 添加 LoRA
lora_request = LoRARequest("my-lora", 1, "/path/to/lora")
await async_llm.add_lora(lora_request)

# 生成时指定 LoRA
async for output in async_llm.generate(prompt, params, request_id, lora_request=lora_request):
    ...

# 移除 LoRA
await async_llm.remove_lora(1)
```

---

## 关键区别详解

### 1. 进程模型

| 方面 | LLM | AsyncLLM |
|------|-----|----------|
| EngineCore 进程 | 同进程（InprocClient） | 独立后台进程（AsyncMPClient） |
| 进程隔离 | 无 | 有 |
| IPC 开销 | 无 | ZMQ socket |
| 崩溃影响 | 引擎崩溃导致程序退出 | 引擎崩溃不影响主进程 |

### 2. 执行模式

**LLM 同步模式：**
```
用户调用 generate()
    ↓
LLM.generate()
    ↓
LLMEngine.step()  ← 循环直到所有请求完成
    ↓
InprocClient.get_output()  ← 直接调用 EngineCore.step_fn()
    ↓
返回完整结果列表
```

**AsyncLLM 异步模式：**
```
用户调用 generate()
    ↓
AsyncLLM.generate() ← 创建 AsyncGenerator
    ↓ (不等待)
add_request() → 发送到 EngineCore 进程
    ↓
output_handler task ← 后台运行，从 EngineCore 拉取输出
    ↓
async for output in generate():
    yield output  ← 流式返回每个增量
```

### 3. 并发能力

| 特性 | LLM | AsyncLLM |
|------|-----|----------|
| 同时代理请求数 | 1（阻塞） | 多个并发 |
| 输出方式 | 批量返回 | 流式增量 |
| 适合场景 | 批量离线处理 | HTTP 服务器 |

### 4. 接口差异对照表

| 功能 | LLM 方法 | AsyncLLM 方法 |
|------|---------|--------------|
| 文本生成 | `generate() -> list[RequestOutput]` | `generate() -> AsyncGenerator` |
| 编码 | `encode() -> list[PoolingRequestOutput]` | `encode() -> AsyncGenerator` |
| 聊天 | `chat()` | 无（需要自己构建 prompt） |
| 添加请求 | 内部调用 `_add_request()` | `add_request() -> RequestOutputCollector` |
| 中止请求 | `llm_engine.abort_request()` | `abort()` |
| 暂停生成 | `sleep()` | `pause_generation()` |
| 恢复生成 | `wake_up()` | `resume_generation()` |
| LoRA 管理 | 通过 `lora_request` 参数 | `add_lora()`, `remove_lora()`, `list_loras()` |
| 健康检查 | 无直接方法 | `check_health()` |
| 指标获取 | `get_metrics()` | `do_log_stats()` |
| 弹性伸缩 | 无 | `scale_elastic_ep()` |

---

## 设计原则总结

1. **离线推理 → LLM**
   - 简单优先
   - 无 IPC 开销，性能最优
   - 批量处理完成后返回
   - 适合脚本和批量任务

2. **在线服务 → AsyncLLM**
   - 并发优先
   - EngineCore 进程隔离
   - 流式输出，响应更快
   - 支持 HTTP 服务场景

3. **注意：AsyncLLM 必须使用多进程**
   ```python
   # v1/engine/core_client.py
   if asyncio_mode and not multiprocess_mode:
       raise NotImplementedError(
           "Running EngineCore in asyncio without multiprocessing "
           "is not currently supported."
       )
   ```
   原因：AsyncLLM 需要同时处理 HTTP 请求和引擎输出，EngineCore 计算耗时可能阻塞整个事件循环。

---

## 代码层面的联系

两者共享相同的核心组件：

```python
# LLM (entrypoints/llm.py)
class LLM:
    def __init__(self, ...):
        # 创建 LLMEngine（同步引擎）
        self.llm_engine = LLMEngine.from_engine_args(engine_args)

    def generate(self, prompts, ...):
        # 同步调用：等待所有请求完成
        while self.llm_engine.has_unfinished_requests():
            step_outputs = self.llm_engine.step()
        return outputs

# AsyncLLM (v1/engine/async_llm.py)
class AsyncLLM:
    def __init__(self, ...):
        # 创建 EngineCoreClient（异步客户端，连接后台进程）
        self.engine_core = EngineCoreClient.make_async_mp_client(...)
        # InputProcessor 和 OutputProcessor
        self.input_processor = InputProcessor(vllm_config, renderer)
        self.output_processor = OutputProcessor(tokenizer, ...)

    async def generate(self, prompt, ...):
        # 异步流式：逐步返回结果
        async for request_output in self._process_request(...):
            yield request_output
```

**一句话总结**：LLM 是"批处理工具"，AsyncLLM 是"服务端引擎"。底层都使用相同的 EngineCore，只是接口层和进程模型不同。
