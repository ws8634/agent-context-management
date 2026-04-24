# Agent 对话上下文管理：滑动窗口 + 摘要压缩的对话上下文工程

实现滑动窗口与摘要压缩结合的上下文管理策略，在有限上下文长度内保留关键信息，缓解长对话带来的注意力弥散与性能下降问题。

## 核心特性

- **滑动窗口**: 固定长度最近对话保留
- **摘要压缩**: 历史对话自动摘要提取
- **关键信息**: 实体、意图等关键信息持久化
- **Token优化**: 动态上下文长度预算分配

## 适用场景

- 长对话记忆管理
- 客服机器人上下文
- 多轮交互场景
- 上下文长度受限模型适配

---

## 快速开始

### 安装依赖

```bash
pip install -r requirements.txt
```

### 运行演示

```bash
python context_manager.py
```

演示包含 4 个场景：
1. **基本用法**: 在预算内添加多轮对话
2. **预算压缩**: 超出预算时自动触发摘要
3. **关键信息持久化**: 验证关键信息不被误删
4. **不同预算对比**: 展示预算收紧后的变化

### 运行测试

```bash
# 运行所有测试
python -m pytest test_context_manager.py -v

# 或使用标准库断言（不依赖 pytest）
python test_context_manager.py
```

---

## 主要 API 说明

### ContextManager 核心类

```python
from context_manager import ContextManager, Role

# 初始化
manager = ContextManager(
    max_tokens=4000,           # Token 预算上限（硬上限）
    system_prompt="...",        # 系统提示词
    summary_token_ratio=0.2,     # 摘要块预算占比
)
)
```

**主要方法：

| 方法 | 说明 |
|------|------|
| `add_message(role, content)` | 追加一轮对话消息 |
| `add_user_message(content)` | 便捷方法：添加用户消息 |
| `add_assistant_message(content)` | 便捷方法：添加助手消息 |
| `set_key_info(entities, intent, constraints, preferences)` | 设置结构化关键信息（持久化） |
| `get_context()` | 获取最终传给模型的消息列表（OpenAI API 格式） |
| `get_statistics()` | 获取上下文统计信息 |
| `clear()` | 清空所有上下文状态 |

### 使用示例

```python
from context_manager import ContextManager

# 创建上下文管理器
manager = ContextManager(
    max_tokens=2000,
    system_prompt="你是一个友好的助手。"
)

# 设置关键信息（持久化，不被压缩）
manager.set_key_info(
    intent="查询订单状态",
    entities={"订单号": "12345", "用户": "张三"},
    constraints=["只看近30天"]
)

# 添加对话
manager.add_user_message("我的订单状态是什么？")
manager.add_assistant_message("您的订单 12345 正在处理中...")

# 获取最终上下文（传给模型）
context = manager.get_context()
# 格式: [{"role": "system", "content": "..."}, ...]

# 获取统计信息
stats = manager.get_statistics()
print(stats)
```

---

## max_tokens 硬上限策略

### 策略说明

`max_tokens` 表示上下文的**硬上限（hard cap）**，即 `get_context()` 返回的内容估算 token 数应尽可能 ≤ `max_tokens`。

### 压缩流程：

```
1. 计算不可降开销 = 系统提示 + 关键信息
2. 如果不可降开销 > max_tokens：
   - 设置 `is_overbudget=True`
   - 发出警告
   - 返回（无法进一步压缩）
3. 否则，计算剩余预算 = max_tokens - 不可降开销
4. 循环压缩：
   a. 如果窗口消息 > 1：移出最早的消息到摘要队列
   b. 如果只剩 1 条消息：截断这条消息
```

### 边界行为

#### 场景 1：不可降开销超过预算

当 **系统提示 + 关键信息** 本身已超过 `max_tokens` 时：

- 这部分**无法被压缩**
- `is_overbudget` 被设置为 `True`
- `get_statistics() 中 `unreducible_overhead_tokens` 会显示具体数值

```python
manager = ContextManager(max_tokens=50)
manager.set_key_info(intent="这是一个非常长的意图描述" * 10)

stats = manager.get_statistics()
# stats["is_overbudget"] == True
# stats["unreducible_overhead_tokens"] > 50
```

#### 场景 2：单条消息超过预算

当单条消息（即使是最后一条）超过预算时：

- 会被**截断**到预算内
- 截断后的内容会添加 "..." 标记
- `truncation_count` 统计截断次数

```python
manager = ContextManager(max_tokens=100)
manager.add_user_message("这是一条非常长的消息" * 50)

stats = manager.get_statistics()
# stats["truncation_count"] > 0

context = manager.get_context()
# context[-1]["content"] 会包含 "..."
```

#### 场景 3：多条消息触发压缩

当多条消息累计超过预算时：

- 最早的消息被**移出滑动窗口**
- 移出的消息被**摘要压缩**
- 最近的消息优先保留

```python
manager = ContextManager(max_tokens=200)

# 添加 20 条消息
for i in range(20):
    manager.add_user_message(f"消息 {i}")
    manager.add_assistant_message(f"回复 {i}")

stats = manager.get_statistics()
# stats["compression_count"] > 0
# stats["summarized_count"] > 0
```

---

## 统计指标说明

`get_statistics()` 返回的字典包含以下字段：

| 字段 | 说明 |
|------|------|
| `max_tokens` | 请求的预算上限（硬上限） |
| `current_total_tokens` | 当前上下文的总 token 估算值 |
| `unreducible_overhead_tokens` | 不可降开销（系统提示 + 关键信息） |
| `is_overbudget` | 是否因不可降开销而超出预算 |
| `window_size` | 滑动窗口内的消息数 |
| `window_tokens` | 滑动窗口占用的 token 数 |
| `summarized_count` | 已被摘要的消息数 |
| `summary_tokens` | 摘要块占用的 token 数 |
| `key_info_tokens` | 关键信息占用的 token 数 |
| `compression_count` | 压缩触发次数 |
| `truncation_count` | 截断触发次数 |
| `total_messages_count` | 总消息数 |

---

## 上下文结构

```
┌─────────────────────────────────────────────────────────┐
│                    总上下文结构                          │
├─────────────────────────────────────────────────────────┤
│  [系统提示] (可选)  → 不可降开销                          │
│  [关键信息块]       → 不可降开销                          │
│  [摘要块]           → 可压缩                              │
│  [滑动窗口]         → 可移出/可截断                        │
└─────────────────────────────────────────────────────────┘
```

**预算分配优先级（从高到低）：
1. 不可降开销（系统提示 + 关键信息）→ 必须保留
2. 滑动窗口（尽可能多保留最近对话）→ 可移出旧消息
3. 摘要块（剩余预算分配给摘要）→ 可二次压缩/截断

---

## 依赖

- `pytest` - 测试框架（可选，标准库断言也可运行）
- `tiktoken` - 精确 token 估算（可选，默认使用简单估算）

---

## 许可证

MIT License
