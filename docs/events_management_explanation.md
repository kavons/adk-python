# ADK Events 管理机制详解

## 概述

在 Google ADK (Agent Development Kit) 中，**Event（事件）**是对话历史和 Agent 执行轨迹的核心数据结构。每个 Event 代表一次交互中的一个单元，包括用户输入、模型响应、工具调用、工具执行结果等。

本文档详细解读 ADK 中 Events 的管理方式，包括其数据结构、生命周期、存储机制以及在多 Agent 协作场景中的处理。

---

## 1. Event 数据结构

### 1.1 核心定义

Event 类定义在 `src/google/adk/events/event.py` 中，继承自 `LlmResponse`：

```python
class Event(LlmResponse):
    """表示 Agent 和用户之间对话中的一个事件"""
    
    # 唯一标识符
    id: str = ''
    
    # 所属的调用 ID
    invocation_id: str = ''
    
    # 事件作者（'user' 或 Agent 名称）
    author: str
    
    # 事件时间戳
    timestamp: float
    
    # 事件携带的操作/动作
    actions: EventActions
    
    # 长时间运行的工具 ID 集合
    long_running_tool_ids: Optional[set[str]] = None
    
    # 分支标识（用于多 Agent 场景）
    branch: Optional[str] = None
```

### 1.2 Event 的内容（继承自 LlmResponse）

Event 继承 `LlmResponse`，包含以下内容：

- **content**: `Content` 对象，包含多个 `Part`（文本、函数调用、函数响应、代码执行结果等）
- **partial**: 布尔值，标识是否为流式响应的部分事件
- **usage**: 使用统计（token 数量等）

### 1.3 EventActions - 事件携带的动作

`EventActions` 定义在 `src/google/adk/events/event_actions.py`，包含事件的元数据和控制信息：

```python
class EventActions(BaseModel):
    # 跳过总结（用于函数响应）
    skip_summarization: Optional[bool] = None
    
    # 状态更新
    state_delta: dict[str, object] = {}
    
    # Artifact 更新（文件名 -> 版本号）
    artifact_delta: dict[str, int] = {}
    
    # 转移到其他 Agent
    transfer_to_agent: Optional[str] = None
    
    # 升级到更高级别的 Agent
    escalate: Optional[bool] = None
    
    # 请求的认证配置
    requested_auth_configs: dict[str, AuthConfig] = {}
    
    # 请求工具确认
    requested_tool_confirmations: dict[str, ToolConfirmation] = {}
    
    # 事件压缩信息
    compaction: Optional[EventCompaction] = None
    
    # Agent 结束标识
    end_of_agent: Optional[bool] = None
    
    # Agent 状态快照
    agent_state: Optional[dict[str, Any]] = None
    
    # 回退目标调用 ID
    rewind_before_invocation_id: Optional[str] = None
```

---

## 2. Event 的生命周期

### 2.1 Event 创建

Event 在以下场景中创建：

1. **用户输入时**：
   - Runner 收到用户消息，创建 `author='user'` 的 Event
   - 包含用户的文本或多模态输入

2. **模型响应时**：
   - LLM 生成响应，创建 `author=<agent_name>` 的 Event
   - 可能包含文本、函数调用或代码执行请求

3. **工具执行后**：
   - 工具执行完成，创建包含 `FunctionResponse` 的 Event
   - author 为执行工具的 Agent 名称

4. **流式响应中**：
   - 每个 token 流产生 `partial=True` 的临时 Event
   - 最终合并为完整 Event

### 2.2 Event ID 生成

```python
def model_post_init(self, __context):
    """初始化后自动生成唯一 ID"""
    if not self.id:
        self.id = Event.new_id()  # 生成 UUID

@staticmethod
def new_id():
    return str(uuid.uuid4())
```

每个 Event 在创建时自动获得全局唯一的 UUID 标识符。

### 2.3 Event 追加到 Session

Event 通过 `SessionService.append_event()` 方法追加到 Session：

```python
async def append_event(self, session: Session, event: Event) -> Event:
    """将事件追加到会话"""
    
    # 1. 跳过部分事件（流式响应中间状态）
    if event.partial:
        return event
    
    # 2. 清理临时状态
    event = self._trim_temp_delta_state(event)
    
    # 3. 更新会话状态
    self._update_session_state(session, event)
    
    # 4. 追加到事件列表
    session.events.append(event)
    
    return event
```

**关键步骤**：

1. **过滤临时事件**：`partial=True` 的事件不持久化
2. **状态同步**：从 `event.actions.state_delta` 更新 `session.state`
3. **持久化存储**：追加到 `session.events` 列表

---

## 3. Event 存储机制

### 3.1 存储架构

ADK 支持多种 SessionService 实现：

| 实现类 | 适用场景 | 存储位置 |
|--------|----------|----------|
| **InMemorySessionService** | 开发测试 | 内存（字典） |
| **VertexAISessionService** | 生产环境 | Vertex AI Session API |
| **DatabaseSessionService** | 自定义持久化 | Spanner/其他数据库 |

### 3.2 InMemorySessionService 实现

```python
class InMemorySessionService(BaseSessionService):
    def __init__(self):
        # 多层嵌套字典结构
        self.sessions: dict[str, dict[str, dict[str, Session]]] = {}
        #                    ^app    ^user    ^session_id
        
    async def append_event(self, session: Session, event: Event) -> Event:
        # 1. 更新内存中的 session 对象
        await super().append_event(session=session, event=event)
        
        # 2. 同步到存储字典
        storage_session = self.sessions[app_name][user_id][session_id]
        storage_session.events.append(event)
        storage_session.last_update_time = event.timestamp
        
        # 3. 处理状态更新（app/user/session 三级）
        if event.actions and event.actions.state_delta:
            state_deltas = extract_state_delta(event.actions.state_delta)
            self.app_state[app_name].update(state_deltas['app'])
            self.user_state[app_name][user_id].update(state_deltas['user'])
            storage_session.state.update(state_deltas['session'])
        
        return event
```

**存储层次结构**：

```
InMemorySessionService
├── sessions[app_name][user_id][session_id] -> Session
│   └── events: list[Event]  # 事件列表
├── app_state[app_name] -> dict  # 应用级状态
└── user_state[app_name][user_id] -> dict  # 用户级状态
```

### 3.3 Session 查询与过滤

支持按时间戳和数量过滤事件：

```python
class GetSessionConfig(BaseModel):
    num_recent_events: Optional[int] = None  # 只返回最近 N 个事件
    after_timestamp: Optional[float] = None  # 只返回指定时间后的事件

# 使用示例
session = await session_service.get_session(
    app_name="my_app",
    user_id="user123",
    session_id="session456",
    config=GetSessionConfig(num_recent_events=10)
)
```

**查询优化**：
- 避免加载完整历史（特别是长对话）
- 支持增量同步（after_timestamp）
- 减少内存占用

---

## 4. 状态管理与 Event 的关系

### 4.1 三级状态系统

ADK 实现了三级状态隔离：

```
App State (app:*)      ← 所有用户共享
    ↓
User State (user:*)    ← 用户级别，跨会话
    ↓
Session State          ← 单次会话独享
```

### 4.2 状态更新流程

```python
# 1. 创建带状态变更的 Event
event = Event(
    author="agent",
    actions=EventActions(
        state_delta={
            "session_key": "value1",           # 会话状态
            "user:preferences": "dark_mode",   # 用户状态
            "app:version": "2.0"               # 应用状态
        }
    )
)

# 2. 追加事件时自动分发状态
await session_service.append_event(session, event)

# 3. 查询时自动合并状态
session = await session_service.get_session(...)
# session.state 包含所有三级状态的合并结果
```

**状态前缀约定**：
- `app:*` → App State
- `user:*` → User State
- 无前缀 → Session State

### 4.3 临时状态

支持使用 `_temp:*` 前缀的临时状态：

```python
event.actions.state_delta = {
    "_temp:calculation": 42  # 临时状态，不会持久化
}
```

临时状态在 `append_event` 时被 `_trim_temp_delta_state()` 清除。

---

## 5. Event 在 Runner 中的处理

### 5.1 Runner 的执行流程

```python
class Runner:
    async def run(
        self,
        user_message: str,
        session: Session,
        ...
    ) -> AsyncGenerator[Event, None]:
        """执行 Agent 并生成事件流"""
        
        # 1. 创建用户输入事件
        user_event = Event(author='user', content=user_message)
        await self.session_service.append_event(session, user_event)
        yield user_event
        
        # 2. 执行 Reason-Act 循环
        while not done:
            # 2.1 调用 LLM 生成响应
            llm_response = await agent.call_llm(session.events)
            
            # 2.2 创建响应事件
            response_event = Event(author=agent.name, content=llm_response)
            await self.session_service.append_event(session, response_event)
            yield response_event
            
            # 2.3 执行工具调用
            if response_event.get_function_calls():
                tool_results = await execute_tools(response_event)
                tool_event = Event(author=agent.name, content=tool_results)
                await self.session_service.append_event(session, tool_event)
                yield tool_event
            else:
                done = True
```

### 5.2 Event 流式处理

对于流式响应，Runner 生成多个 `partial=True` 的临时事件：

```python
async for partial_event in agent.stream_response():
    # 流式事件：partial=True，不持久化
    partial_event.partial = True
    yield partial_event

# 最终完整事件
final_event.partial = False
await self.session_service.append_event(session, final_event)
yield final_event
```

**用户体验**：
- 前端实时显示流式内容
- 只有完整事件保存到 Session
- 减少存储开销

---

## 6. 多 Agent 场景下的 Event 管理

### 6.1 Branch 机制

在多 Agent 协作中，使用 `branch` 字段隔离不同 Agent 的上下文：

```python
event.branch = "parent_agent.sub_agent_1"
```

**Branch 格式**：`agent_1.agent_2.agent_3`（层级结构）

**作用**：
- **并行 Agent**：避免看到其他并行分支的事件
- **顺序 Agent**：保持清晰的执行路径
- **上下文隔离**：每个 Agent 只看到自己分支的历史

### 6.2 Invocation ID

```python
event.invocation_id = "inv_12345"
```

**用途**：
- 标识一次完整的用户请求处理
- 跨多个 Agent 的事件分组
- 支持执行回溯（rewind）

### 6.3 多 Agent 事件过滤示例

```python
def get_agent_events(session: Session, agent_name: str, branch: str) -> list[Event]:
    """获取特定 Agent 在特定分支的事件"""
    return [
        event for event in session.events
        if event.branch == branch or event.branch is None  # 共享的根事件
    ]
```

---

## 7. Event 压缩与优化

### 7.1 Event Compaction

对于长对话，ADK 支持事件压缩：

```python
class EventCompaction(BaseModel):
    start_timestamp: float      # 压缩起始时间
    end_timestamp: float        # 压缩结束时间
    compacted_content: Content  # 压缩后的内容

# 在 EventActions 中标识压缩
event.actions.compaction = EventCompaction(...)
```

**压缩策略**（通过 Plugin 实现）：

1. **滑动窗口**：只保留最近 N 个事件，旧事件压缩
2. **LLM 总结**：使用 LLM 生成历史对话摘要
3. **工具轨迹保留**：保留关键工具调用，删除中间细节

### 7.2 Compaction 执行

```python
from google.adk.apps.compaction import _run_compaction_for_sliding_window

# 压缩前
session.events = [event1, event2, ..., event100]

# 执行压缩（保留最近 20 个）
await _run_compaction_for_sliding_window(
    session=session,
    num_invocations_to_keep=20
)

# 压缩后
session.events = [compacted_event, event81, ..., event100]
```

---

## 8. Event 的特殊类型

### 8.1 最终响应 (Final Response)

```python
def is_final_response(self) -> bool:
    """判断是否为最终响应"""
    if self.actions.skip_summarization or self.long_running_tool_ids:
        return True
    return (
        not self.get_function_calls() and       # 无待执行的工具调用
        not self.get_function_responses() and   # 无工具执行结果
        not self.partial and                    # 非流式部分
        not self.has_trailing_code_execution_result()
    )
```

**用途**：
- 判断 Agent 是否完成当前任务
- 决定是否需要继续 Reason-Act 循环
- 用于多 Agent 协调

### 8.2 长时间运行工具

```python
event.long_running_tool_ids = {"tool_call_123"}
```

**特点**：
- 工具异步执行，不阻塞响应
- 客户端可轮询结果
- 用于耗时操作（如大文件处理）

### 8.3 认证请求事件

```python
event.actions.requested_auth_configs = {
    "call_id_456": AuthConfig(
        auth_type="oauth2",
        scopes=["https://www.googleapis.com/auth/calendar"]
    )
}
```

**流程**：
1. 工具检测到需要认证
2. 生成带 `requested_auth_configs` 的事件
3. 前端拦截并引导用户授权
4. 授权后重新执行工具

### 8.4 工具确认事件

```python
event.actions.requested_tool_confirmations = {
    "call_id_789": ToolConfirmation(
        tool_name="delete_file",
        confirmation_message="确定要删除文件 'important.doc' 吗？"
    )
}
```

**用于人机协同**：
- 高风险操作（删除、支付等）
- 用户必须明确确认
- 支持拒绝操作

---

## 9. Event 调试与检查

### 9.1 使用 ADK Web UI

启动 Web UI：

```bash
adk web path/to/agents
```

在 **Events 标签页** 查看：
- 完整事件序列
- 每个事件的详细内容
- 工具调用和响应
- 状态变化

### 9.2 编程方式访问

```python
# 1. 获取会话
session = await session_service.get_session(
    app_name="my_app",
    user_id="user123",
    session_id="session456"
)

# 2. 遍历事件
for event in session.events:
    print(f"[{event.author}] {event.id}")
    print(f"  Timestamp: {event.timestamp}")
    print(f"  Content: {event.content}")
    print(f"  Actions: {event.actions}")
    
    # 3. 检查工具调用
    for func_call in event.get_function_calls():
        print(f"  Tool Call: {func_call.name}({func_call.args})")
    
    # 4. 检查状态变化
    if event.actions.state_delta:
        print(f"  State Delta: {event.actions.state_delta}")
```

### 9.3 日志输出

启用调试日志：

```python
import logging
logging.basicConfig(level=logging.DEBUG)

# Runner 会输出详细的事件处理日志
runner = Runner(...)
async for event in runner.run(message, session):
    # 自动打印事件详情
    pass
```

---

## 10. 最佳实践

### 10.1 Event 创建

✅ **推荐**：
```python
# 使用 Runner/Agent 自动创建事件
async for event in runner.run(message, session):
    handle_event(event)
```

❌ **不推荐**：
```python
# 手动创建事件容易遗漏字段
event = Event(author="agent", content=...)
session.events.append(event)  # 跳过了状态同步！
```

### 10.2 状态管理

✅ **推荐**：
```python
# 通过 EventActions 更新状态
event.actions.state_delta = {"user_name": "Alice"}
await session_service.append_event(session, event)
```

❌ **不推荐**：
```python
# 直接修改 session.state（不会持久化）
session.state["user_name"] = "Alice"
```

### 10.3 Event 过滤

✅ **推荐**：
```python
# 使用 GetSessionConfig 在数据库层过滤
config = GetSessionConfig(num_recent_events=20)
session = await session_service.get_session(..., config=config)
```

❌ **不推荐**：
```python
# 加载全部后再过滤（浪费资源）
session = await session_service.get_session(...)
recent = session.events[-20:]
```

### 10.4 长对话处理

✅ **推荐**：
```python
# 配置 Event Compaction Plugin
from google.adk.plugins import ContextFilterPlugin

app = App(
    root_agent=agent,
    plugins=[
        ContextFilterPlugin(num_invocations_to_keep=10)
    ]
)
```

❌ **不推荐**：
```python
# 让 session.events 无限增长
# → 导致内存溢出和 LLM 上下文超限
```

---

## 11. 总结

ADK 的 Event 管理系统是一个**结构化、可扩展、多层次**的对话历史管理机制：

| 维度 | 特点 |
|------|------|
| **数据结构** | Event = Content + Actions + Metadata |
| **存储** | 支持内存/Vertex AI/数据库多种后端 |
| **状态管理** | 三级状态（App/User/Session）自动同步 |
| **多 Agent** | Branch 和 Invocation ID 支持复杂协作 |
| **优化** | Event Compaction 处理长对话 |
| **扩展性** | Plugin 机制自定义事件处理逻辑 |

**核心流程**：

```
用户输入 → 创建 Event → 追加到 Session → 更新状态 → LLM 读取历史
   ↑                                                            ↓
   └─────────────────── 工具执行 ← 创建 Event ←─────────────────┘
```

通过理解 Events 的管理机制，开发者可以：
- **构建可追溯的 Agent 系统**（完整执行日志）
- **实现多 Agent 协作**（Branch 和 Invocation 管理）
- **优化长对话性能**（Compaction 和过滤策略）
- **调试 Agent 行为**（Events 检查和日志）

---

## 参考资源

- **源码路径**：
  - `src/google/adk/events/event.py`
  - `src/google/adk/events/event_actions.py`
  - `src/google/adk/sessions/base_session_service.py`
  - `src/google/adk/sessions/in_memory_session_service.py`
  
- **相关文档**：
  - `contributing/adk_project_overview_and_architecture.md`
  - `AGENTS.md`

- **测试示例**：
  - `tests/unittests/sessions/test_session_service.py`
  - `tests/unittests/runners/test_runner.py`
