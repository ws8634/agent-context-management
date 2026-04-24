"""
Agent 对话上下文管理模块

核心功能：
1. 滑动窗口机制：在固定预算内保留最近若干轮对话
2. 摘要压缩：对窗口外内容进行压缩摘要
3. 关键信息持久化：实体、用户意图、约束等结构化信息
4. Token 预算管理：支持按总 token 预算动态切分

设计原则：
- 不依赖联网的付费 API 完成核心逻辑
- 摘要后端可注入，默认使用简单启发式
- 滑动窗口与摘要的边界行为清晰可核对
"""

import json
from typing import List, Dict, Any, Optional, Callable
from dataclasses import dataclass, field
from enum import Enum


class Role(Enum):
    """对话角色枚举"""
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"
    SUMMARY = "summary"


@dataclass
class KeyInfo:
    """
    结构化关键信息，用于持久化不应该被压缩的重要内容
    
    这些信息会在上下文中优先保留，不会被滑动窗口丢弃或摘要压缩。
    """
    entities: Dict[str, str] = field(default_factory=dict)
    intent: Optional[str] = None
    constraints: List[str] = field(default_factory=list)
    preferences: Dict[str, Any] = field(default_factory=dict)
    custom: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "entities": self.entities,
            "intent": self.intent,
            "constraints": self.constraints,
            "preferences": self.preferences,
            "custom": self.custom,
        }
    
    def estimate_tokens(self, token_estimator: Callable[[str], int]) -> int:
        """估算关键信息占用的 token 数"""
        content = json.dumps(self.to_dict(), ensure_ascii=False)
        return token_estimator(content)


@dataclass
class Message:
    """单条对话消息"""
    role: Role
    content: str
    timestamp: float = 0.0
    
    def to_dict(self) -> Dict[str, str]:
        return {"role": self.role.value, "content": self.content}
    
    def estimate_tokens(self, token_estimator: Callable[[str], int]) -> int:
        """估算消息占用的 token 数"""
        return token_estimator(self.content)


class BaseSummarizer:
    """
    摘要器基类，可注入的摘要后端接口
    
    子类可以实现：
    1. 简单启发式摘要（默认）
    2. 基于规则的摘要
    3. 本地小模型摘要
    4. 远程 API 摘要（需注入）
    """
    
    def summarize(self, messages: List[Message], max_tokens: int) -> str:
        """
        将一批消息摘要为指定 token 预算内的文本
        
        Args:
            messages: 需要摘要的消息列表
            max_tokens: 摘要的最大 token 预算
        
        Returns:
            摘要后的文本
        """
        raise NotImplementedError("子类必须实现此方法")


class SimpleSummarizer(BaseSummarizer):
    """
    简单启发式摘要器（默认实现）
    
    策略：
    1. 提取所有消息的关键信息
    2. 保留每轮对话的核心内容
    3. 按预算截断，不依赖外部 API
    
    边界行为：
    - 当预算足够时，保留所有内容的关键部分
    - 当预算不足时，优先保留用户问题和关键约束
    """
    
    def __init__(self, token_estimator: Optional[Callable[[str], int]] = None):
        self.token_estimator = token_estimator or self._default_estimator
    
    @staticmethod
    def _default_estimator(text: str) -> int:
        """默认 token 估算器：中文字符约 2 token/字，英文约 4 字符/token"""
        chinese_chars = sum(1 for c in text if '\u4e00' <= c <= '\u9fff')
        other_chars = len(text) - chinese_chars
        return chinese_chars * 2 + other_chars // 4
    
    def summarize(self, messages: List[Message], max_tokens: int) -> str:
        """
        简单摘要实现：
        1. 按轮次聚合对话
        2. 提取关键信息
        3. 按预算截断
        
        边界行为：
        - 单条消息：保留前 N 个字符 + "..."
        - 多条消息：保留每轮的开头，标注角色
        """
        if not messages:
            return "暂无历史对话摘要"
        
        # 构建摘要骨架
        summary_parts = ["【历史对话摘要】"]
        
        for msg in messages:
            role_label = "用户" if msg.role == Role.USER else "助手"
            # 每条消息只保留前 50 个字符
            truncated = msg.content[:50]
            if len(msg.content) > 50:
                truncated += "..."
            summary_parts.append(f"{role_label}: {truncated}")
        
        raw_summary = "\n".join(summary_parts)
        
        # 按预算截断
        estimated = self.token_estimator(raw_summary)
        if estimated <= max_tokens:
            return raw_summary
        
        # 预算不足，进一步截断
        char_budget = max_tokens * 2  # 粗略估算：2 字符 ≈ 1 token
        # 从后往前截断，保留摘要头部
        while self.token_estimator(raw_summary) > max_tokens and len(raw_summary) > 20:
            raw_summary = raw_summary[:int(len(raw_summary) * 0.8)] + "..."
        
        return raw_summary


class TokenEstimator:
    """
    Token 估算器
    
    支持多种估算策略：
    1. 简单字符估算（默认，离线可用）
    2. tiktoken 精确估算（需要安装 tiktoken）
    
    估算策略说明：
    - 简单估算：中文字符约 2 token/字，英文约 4 字符/token
    - tiktoken：使用 OpenAI 的官方 token 计算器（如果可用）
    """
    
    def __init__(self, use_tiktoken: bool = False, model_name: str = "gpt-3.5-turbo"):
        """
        初始化 token 估算器
        
        Args:
            use_tiktoken: 是否使用 tiktoken 进行精确估算
            model_name: 使用 tiktoken 时的模型名称
        """
        self.use_tiktoken = use_tiktoken
        self.model_name = model_name
        self._encoding = None
        
        if use_tiktoken:
            try:
                import tiktoken
                self._encoding = tiktoken.encoding_for_model(model_name)
            except ImportError:
                print("警告: tiktoken 未安装，将使用简单估算策略")
                self.use_tiktoken = False
    
    def estimate(self, text: str) -> int:
        """估算文本的 token 数"""
        if self.use_tiktoken and self._encoding is not None:
            return len(self._encoding.encode(text))
        
        # 简单估算策略
        chinese_chars = sum(1 for c in text if '\u4e00' <= c <= '\u9fff')
        other_chars = len(text) - chinese_chars
        return chinese_chars * 2 + other_chars // 4


class ContextManager:
    """
    Agent 对话上下文管理器
    
    核心功能：
    1. 滑动窗口：保留最近 K 轮对话在预算内
    2. 自动摘要：预算不足时自动触发摘要压缩
    3. 关键信息持久化：实体、意图、约束等结构化信息
    4. 动态预算切分：按总 token 预算自动调整
    
    === max_tokens 硬上限策略 ===
    max_tokens 表示上下文的硬上限（hard cap），即 get_context() 返回的内容
    估算 token 数应尽可能 ≤ max_tokens。
    
    边界情况处理：
    1. 不可降开销超过预算：
       - 不可降开销 = 系统提示 + 关键信息
       - 如果这部分已超过 max_tokens，无法进一步压缩
       - 此时会设置 is_overbudget=True，并在统计中区分
       
    2. 单条消息超过预算：
       - 如果滑动窗口只剩 1 条消息但仍超预算
       - 会对这条消息进行截断
       
    3. 避免无限循环：
       - 压缩迭代有最大次数限制
       - 最后手段是截断最后一条消息
    
    滑动窗口与摘要的边界行为：
    ┌─────────────────────────────────────────────────────────┐
    │                    总上下文结构                          │
    ├─────────────────────────────────────────────────────────┤
    │  [系统提示] (可选)  → 不可降开销                          │
    │  [关键信息块]       → 不可降开销                          │
    │  [摘要块]           → 可压缩                              │
    │  [滑动窗口]         → 可移出/可截断                        │
    └─────────────────────────────────────────────────────────┘
    
    预算分配优先级（从高到低）：
    1. 不可降开销（系统提示 + 关键信息）→ 必须保留
    2. 滑动窗口（尽可能多保留最近对话）→ 可移出旧消息
    3. 摘要块（剩余预算分配给摘要）→ 可二次压缩/截断
    
    压缩流程：
    1. 计算不可降开销
    2. 如果不可降开销 > max_tokens → 标记为 overbudget
    3. 否则，计算剩余预算
    4. 逐步移出最早的消息到摘要队列
    5. 如果只剩 1 条消息仍超预算 → 截断这条消息
    """
    
    def __init__(
        self,
        max_tokens: int = 4000,
        window_size: Optional[int] = None,
        system_prompt: Optional[str] = None,
        summarizer: Optional[BaseSummarizer] = None,
        token_estimator: Optional[Callable[[str], int]] = None,
        summary_token_ratio: float = 0.2,
    ):
        """
        初始化上下文管理器
        
        Args:
            max_tokens: 总 token 预算上限
            window_size: 滑动窗口大小（轮次数），None 表示按预算动态计算
            system_prompt: 系统提示词，始终保留在最前面
            summarizer: 摘要器，默认使用 SimpleSummarizer
            token_estimator: Token 估算函数，默认使用简单估算
            summary_token_ratio: 摘要块占用预算的最大比例（0.0-1.0）
        """
        self.max_tokens = max_tokens
        self.window_size = window_size
        self.system_prompt = system_prompt
        self.summarizer = summarizer or SimpleSummarizer()
        self.token_estimator = token_estimator or TokenEstimator().estimate
        self.summary_token_ratio = max(0.0, min(1.0, summary_token_ratio))
        
        # 内部状态
        self._all_messages: List[Message] = []  # 所有历史消息
        self._window_messages: List[Message] = []  # 滑动窗口内的消息
        self._summarized_messages: List[Message] = []  # 已被摘要的消息
        self._current_summary: str = ""  # 当前摘要文本
        self._key_info: KeyInfo = KeyInfo()  # 结构化关键信息
        
        # 统计信息
        self._compression_count: int = 0  # 压缩触发次数
        self._truncation_count: int = 0  # 截断触发次数
        self._is_overbudget: bool = False  # 是否因不可降开销而超出预算
        
        # 常量配置
        self._max_compression_iterations: int = 100  # 防止无限循环
        self._min_message_length: int = 10  # 截断后的最小消息长度
    
    def add_message(self, role: Role, content: str) -> None:
        """
        追加一轮对话消息
        
        Args:
            role: 消息角色（USER/ASSISTANT）
            content: 消息内容
        
        边界行为：
        - 追加后自动检查预算
        - 如果超出预算，触发压缩流程
        """
        message = Message(role=role, content=content)
        self._all_messages.append(message)
        self._window_messages.append(message)
        
        # 检查预算，必要时触发压缩
        self._check_budget_and_compress()
    
    def add_user_message(self, content: str) -> None:
        """便捷方法：添加用户消息"""
        self.add_message(Role.USER, content)
    
    def add_assistant_message(self, content: str) -> None:
        """便捷方法：添加助手消息"""
        self.add_message(Role.ASSISTANT, content)
    
    def set_key_info(
        self,
        entities: Optional[Dict[str, str]] = None,
        intent: Optional[str] = None,
        constraints: Optional[List[str]] = None,
        preferences: Optional[Dict[str, Any]] = None,
        **custom_kwargs,
    ) -> None:
        """
        设置结构化关键信息（持久化，不被压缩）
        
        这些信息会在上下文中优先保留，不会被滑动窗口丢弃或摘要压缩。
        
        Args:
            entities: 实体字典，如 {"用户名": "张三", "订单号": "12345"}
            intent: 用户意图，如 "查询订单状态"
            constraints: 约束条件列表，如 ["只看近30天", "不包含已取消订单"]
            preferences: 用户偏好，如 {"语言": "中文", "详细程度": "简洁"}
            **custom_kwargs: 其他自定义关键信息
        """
        if entities is not None:
            self._key_info.entities.update(entities)
        if intent is not None:
            self._key_info.intent = intent
        if constraints is not None:
            self._key_info.constraints.extend(constraints)
        if preferences is not None:
            self._key_info.preferences.update(preferences)
        if custom_kwargs:
            self._key_info.custom.update(custom_kwargs)
        
        # 更新后检查预算
        self._check_budget_and_compress()
    
    def clear(self) -> None:
        """清空所有上下文状态"""
        self._all_messages.clear()
        self._window_messages.clear()
        self._summarized_messages.clear()
        self._current_summary = ""
        self._key_info = KeyInfo()
        self._compression_count = 0
        self._truncation_count = 0
        self._is_overbudget = False
    
    def get_context(self) -> List[Dict[str, str]]:
        """
        获取最终传给模型的消息列表
        
        返回格式与 OpenAI API 兼容：
        [
            {"role": "system", "content": "..."},
            {"role": "user", "content": "..."},
            ...
        ]
        
        边界行为：
        - 如果有关键信息，会包装成系统消息放在最前面
        - 如果有摘要，会作为单独的消息放在关键信息之后
        - 滑动窗口内的消息保持原样
        """
        context: List[Dict[str, str]] = []
        
        # 1. 系统提示词（如果有）
        if self.system_prompt:
            context.append({"role": "system", "content": self.system_prompt})
        
        # 2. 关键信息块（持久化）
        key_info_msg = self._format_key_info()
        if key_info_msg:
            context.append({"role": "system", "content": key_info_msg})
        
        # 3. 摘要块（如果有）
        if self._current_summary:
            context.append({"role": "system", "content": self._current_summary})
        
        # 4. 滑动窗口内的消息
        for msg in self._window_messages:
            context.append(msg.to_dict())
        
        return context
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        获取上下文统计信息
        
        统计指标说明：
        - max_tokens: 请求的预算上限（硬上限）
        - current_total_tokens: 当前上下文的总 token 估算值
        - unreducible_overhead_tokens: 不可降开销（系统提示 + 关键信息）
        - is_overbudget: 是否因不可降开销而超出预算
          - 当 is_overbudget=True 时，即使压缩也无法满足预算
          - 此时 current_total_tokens 可能 > max_tokens
        
        Returns:
            包含统计信息的字典
        """
        total_tokens = self._estimate_total_tokens()
        window_tokens = sum(
            msg.estimate_tokens(self.token_estimator) 
            for msg in self._window_messages
        )
        key_info_tokens = self._key_info.estimate_tokens(self.token_estimator)
        summary_tokens = self.token_estimator(self._current_summary) if self._current_summary else 0
        
        # 计算不可降开销
        unreducible_overhead = 0
        if self.system_prompt:
            unreducible_overhead += self.token_estimator(self.system_prompt)
        key_info_msg = self._format_key_info()
        if key_info_msg:
            unreducible_overhead += self.token_estimator(key_info_msg)
        
        return {
            "max_tokens": self.max_tokens,
            "current_total_tokens": total_tokens,
            "unreducible_overhead_tokens": unreducible_overhead,
            "is_overbudget": self._is_overbudget,
            "window_size": len(self._window_messages),
            "window_tokens": window_tokens,
            "summarized_count": len(self._summarized_messages),
            "summary_tokens": summary_tokens,
            "key_info_tokens": key_info_tokens,
            "compression_count": self._compression_count,
            "truncation_count": self._truncation_count,
            "total_messages_count": len(self._all_messages),
        }
    
    def _format_key_info(self) -> Optional[str]:
        """将关键信息格式化为可读文本"""
        info = self._key_info.to_dict()
        has_content = False
        parts = ["【关键信息】"]
        
        if info["intent"]:
            parts.append(f"用户意图: {info['intent']}")
            has_content = True
        
        if info["entities"]:
            entities_str = ", ".join(f"{k}: {v}" for k, v in info["entities"].items())
            parts.append(f"关键实体: {entities_str}")
            has_content = True
        
        if info["constraints"]:
            constraints_str = "; ".join(info["constraints"])
            parts.append(f"约束条件: {constraints_str}")
            has_content = True
        
        if info["preferences"]:
            prefs_str = ", ".join(f"{k}: {v}" for k, v in info["preferences"].items())
            parts.append(f"用户偏好: {prefs_str}")
            has_content = True
        
        if info["custom"]:
            custom_str = ", ".join(f"{k}: {v}" for k, v in info["custom"].items())
            parts.append(f"其他信息: {custom_str}")
            has_content = True
        
        if not has_content:
            return None
        
        return "\n".join(parts)
    
    def _estimate_total_tokens(self) -> int:
        """估算当前总 token 数"""
        total = 0
        
        # 系统提示词
        if self.system_prompt:
            total += self.token_estimator(self.system_prompt)
        
        # 关键信息
        key_info_msg = self._format_key_info()
        if key_info_msg:
            total += self.token_estimator(key_info_msg)
        
        # 摘要
        if self._current_summary:
            total += self.token_estimator(self._current_summary)
        
        # 滑动窗口消息
        for msg in self._window_messages:
            total += msg.estimate_tokens(self.token_estimator)
        
        return total
    
    def _truncate_message(self, message: Message, target_tokens: int) -> Message:
        """
        截断消息到目标 token 数
        
        Args:
            message: 原始消息
            target_tokens: 目标 token 数
        
        Returns:
            截断后的消息
        """
        if message.estimate_tokens(self.token_estimator) <= target_tokens:
            return message
        
        content = message.content
        min_length = self._min_message_length
        
        # 二分法查找合适的截断点
        low = 0
        high = len(content)
        best_cut = min_length
        
        while low <= high:
            mid = (low + high) // 2
            if mid <= min_length:
                low = mid + 1
                continue
            
            truncated = content[:mid] + "..."
            estimated = self.token_estimator(truncated)
            
            if estimated <= target_tokens:
                best_cut = mid
                low = mid + 1
            else:
                high = mid - 1
        
        # 应用截断
        if best_cut < len(content):
            new_content = content[:best_cut] + "..."
            return Message(role=message.role, content=new_content, timestamp=message.timestamp)
        
        return message
    
    def _check_budget_and_compress(self) -> None:
        """
        检查预算并在必要时触发压缩（硬上限策略）
        
        === 硬上限压缩流程 ===
        1. 计算不可降开销 = 系统提示 + 关键信息
        2. 如果不可降开销 > max_tokens：
           - 设置 is_overbudget=True
           - 发出警告
           - 返回（无法进一步压缩）
        3. 否则，重置 is_overbudget=False
        4. 计算剩余预算 = max_tokens - 不可降开销
        5. 循环压缩（最多 _max_compression_iterations 次）：
           a. 计算当前总 token
           b. 如果 <= max_tokens：完成
           c. 如果窗口消息 > 1：
              - 移出最早的消息到摘要队列
              - 压缩计数 +=1
              - 重新计算摘要
           d. 否则（窗口消息 == 1）：
              - 截断这条消息
              - 截断计数 +=1
              - 完成
        
        === 边界行为 ===
        - 不可降开销永远不会被压缩
        - 如果不可降开销已超预算，设置 is_overbudget=True
        - 滑动窗口至少保留 1 轮对话（最近的一条）
        - 最后手段：截断最后一条消息
        - 有最大迭代次数限制，防止无限循环
        """
        # 计算不可降开销（系统提示 + 关键信息）
        unreducible_overhead = 0
        if self.system_prompt:
            unreducible_overhead += self.token_estimator(self.system_prompt)
        key_info_msg = self._format_key_info()
        if key_info_msg:
            unreducible_overhead += self.token_estimator(key_info_msg)
        
        # 情况 1：不可降开销已超过预算
        if unreducible_overhead >= self.max_tokens:
            self._is_overbudget = True
            print(f"警告: 不可降开销（{unreducible_overhead} tokens）已超过预算（{self.max_tokens} tokens）")
            print(f"      不可降开销 = 系统提示 + 关键信息，这部分无法被压缩")
            return
        
        # 情况 2：可以尝试压缩
        self._is_overbudget = False
        
        # 计算剩余预算
        remaining_budget = self.max_tokens - unreducible_overhead
        
        # 最大迭代次数，防止无限循环
        iterations = 0
        
        while iterations < self._max_compression_iterations:
            iterations += 1
            
            # 计算当前总 token（不含不可降开销）
            current_tokens = 0
            if self._current_summary:
                current_tokens += self.token_estimator(self._current_summary)
            for msg in self._window_messages:
                current_tokens += msg.estimate_tokens(self.token_estimator)
            
            # 检查是否在预算内
            if current_tokens <= remaining_budget:
                return
            
            # 尝试压缩
            if len(self._window_messages) > 1:
                # 策略 1：移出最早的消息到摘要队列
                oldest = self._window_messages.pop(0)
                self._summarized_messages.append(oldest)
                self._compression_count += 1
                
                # 重新计算摘要预算
                # 窗口预算 = 剩余预算 * (1 - summary_token_ratio)
                window_budget = int(remaining_budget * (1 - self.summary_token_ratio))
                summary_budget = remaining_budget - window_budget
                
                # 重新生成摘要
                if summary_budget > 0 and self._summarized_messages:
                    self._current_summary = self.summarizer.summarize(
                        self._summarized_messages,
                        max_tokens=summary_budget
                    )
            else:
                # 策略 2：只剩 1 条消息，必须截断
                if self._window_messages:
                    last_msg = self._window_messages[0]
                    
                    # 计算可用预算（扣除摘要）
                    available_for_last = remaining_budget
                    if self._current_summary:
                        available_for_last -= self.token_estimator(self._current_summary)
                    
                    # 确保至少有最小预算
                    if available_for_last < self._min_message_length:
                        available_for_last = self._min_message_length
                    
                    # 截断消息
                    truncated_msg = self._truncate_message(last_msg, available_for_last)
                    
                    # 只有实际截断了才更新
                    if truncated_msg.content != last_msg.content:
                        self._window_messages[0] = truncated_msg
                        self._truncation_count += 1
                
                # 无法进一步压缩
                return
        
        # 超过最大迭代次数
        print(f"警告: 压缩迭代超过最大次数（{self._max_compression_iterations}）")


# ============================================================================
# 演示代码
# ============================================================================

def demo_basic_usage():
    """基本用法演示"""
    print("=" * 60)
    print("演示 1: 基本用法 - 在预算内添加多轮对话")
    print("=" * 60)
    
    # 创建一个小预算的上下文管理器
    manager = ContextManager(
        max_tokens=500,
        system_prompt="你是一个友好的助手，回答用户的问题。"
    )
    
    # 添加一些对话
    manager.add_user_message("你好，我想了解一下人工智能。")
    manager.add_assistant_message("你好！人工智能（AI）是计算机科学的一个分支，致力于创建能够执行通常需要人类智能的任务的系统。")
    
    manager.add_user_message("机器学习和深度学习有什么区别？")
    manager.add_assistant_message("机器学习是AI的一个子集，让系统从数据中学习。深度学习是机器学习的一个子集，使用多层神经网络来学习复杂模式。")
    
    print("\n当前上下文：")
    for msg in manager.get_context():
        print(f"  [{msg['role']}]: {msg['content'][:80]}...")
    
    print("\n统计信息：")
    stats = manager.get_statistics()
    for key, value in stats.items():
        print(f"  {key}: {value}")


def demo_budget_compression():
    """预算压缩演示"""
    print("\n" + "=" * 60)
    print("演示 2: 预算压缩 - 超出预算时自动触发摘要")
    print("=" * 60)
    
    # 创建一个非常小的预算，强制触发压缩
    manager = ContextManager(
        max_tokens=300,
        system_prompt="你是一个旅游助手。",
        summary_token_ratio=0.3
    )
    
    # 设置关键信息（应该被持久化）
    manager.set_key_info(
        intent="规划日本东京的5天旅行",
        entities={"目的地": "东京", "天数": "5天", "预算": "人均10000元"},
        constraints=["喜欢美食", "对历史文化感兴趣", "避开高峰时段"]
    )
    
    # 添加多轮长对话，超过预算
    conversations = [
        ("user", "帮我规划一个东京5天的行程，预算人均10000元左右。"),
        ("assistant", "好的！我来帮你规划东京5天的行程。根据你的预算10000元，我建议：\n\n"
                      "第1天：浅草寺 + 晴空塔 + 秋叶原\n"
                      "第2天：筑地市场 + 银座 + 东京塔\n"
                      "第3天：明治神宫 + 原宿 + 新宿\n"
                      "第4天：迪士尼乐园或迪士尼海洋\n"
                      "第5天：台场 + 购物 + 返程\n\n"
                      "这个行程涵盖了东京的主要景点，预算方面：住宿约3000元，餐饮约2000元，"
                      "交通约500元，门票约1000元，购物约2500元，预留1000元备用。"),
        ("user", "我对历史文化比较感兴趣，能不能调整一下行程？"),
        ("assistant", "当然可以！考虑到你对历史文化感兴趣，我来调整一下行程：\n\n"
                      "第1天：浅草寺（东京最古老的寺庙）+ 上野公园（东京国立博物馆）\n"
                      "第2天：明治神宫 + 皇居 + 二重桥 + 银座\n"
                      "第3天：镰仓一日游（高德院大佛 + 鹤冈八幡宫 + 镰仓高校前站）\n"
                      "第4天：日光一日游（东照宫 + 中禅寺湖 + 华严瀑布）- 世界遗产\n"
                      "第5天：筑地场外市场 + 台场科学未来馆 + 购物返程\n\n"
                      "这个调整增加了更多历史文化景点，特别是镰仓和日光的世界遗产。"
                      "镰仓是日本中世纪的政治中心，有许多古老的寺庙和神社。"
                      "日光的东照宫是德川家康的陵墓，建筑非常精美。"),
        ("user", "太好了！那美食方面有什么推荐吗？我特别喜欢吃寿司和拉面。"),
        ("assistant", "东京是美食天堂！我来推荐一些必吃的美食和店铺：\n\n"
                      "【寿司】\n"
                      "1. 筑地场外市场的 '大和寿司' - 新鲜实惠，排队必吃\n"
                      "2. 银座的 '数寄屋桥次郎' - 米其林三星，寿司之神小野二郎的店（需提前数月预订）\n"
                      "3. 新宿的 '寿司大' - 性价比很高的回转寿司\n\n"
                      "【拉面】\n"
                      "1. 新宿的 '一兰拉面' - 单人隔间，专注吃面的体验\n"
                      "2. 涩谷的 '二郎拉面' - 大份浓郁，适合大胃王\n"
                      "3. 上野的 '阿夫利拉面' - 柚子盐味，清爽不腻\n\n"
                      "【其他推荐】\n"
                      "- 浅草的 '名代宇奈鳗鱼饭' - 百年老店\n"
                      "- 原宿的 '可丽饼' - 街头美食代表\n"
                      "- 台场的 '章鱼烧' - 大阪风味但东京也有好店\n\n"
                      "建议下载 'Gurunavi' 或 'Tabelog' App，可以查看实时评分和预订。"),
    ]
    
    print("添加对话轮次...")
    for i, (role, content) in enumerate(conversations):
        role_enum = Role.USER if role == "user" else Role.ASSISTANT
        manager.add_message(role_enum, content)
        stats = manager.get_statistics()
        print(f"  第 {i+1} 轮后: 总 tokens = {stats['current_total_tokens']}, "
              f"窗口大小 = {stats['window_size']}, 压缩次数 = {stats['compression_count']}")
    
    print("\n" + "-" * 60)
    print("压缩后的最终上下文：")
    print("-" * 60)
    
    context = manager.get_context()
    for i, msg in enumerate(context):
        print(f"\n[{i+1}] role={msg['role']}")
        content = msg['content']
        if len(content) > 200:
            content = content[:200] + "...\n[内容已截断]"
        print(content)
    
    print("\n" + "-" * 60)
    print("最终统计信息：")
    print("-" * 60)
    stats = manager.get_statistics()
    for key, value in stats.items():
        print(f"  {key}: {value}")


def demo_key_info_persistence():
    """关键信息持久化演示"""
    print("\n" + "=" * 60)
    print("演示 3: 关键信息持久化 - 验证关键信息不被误删")
    print("=" * 60)
    
    # 创建极小预算，强制压缩
    manager = ContextManager(
        max_tokens=200,
        system_prompt="你是一个购物助手。"
    )
    
    # 设置关键信息
    print("设置关键信息...")
    manager.set_key_info(
        intent="购买生日礼物",
        entities={
            "收礼人": "女朋友",
            "关系": "恋爱3年",
            "预算": "2000-3000元",
            "喜好": "香水、护肤品、首饰"
        },
        constraints=["不要太幼稚", "要有纪念意义", "最好可以定制"],
        preferences={"品牌偏好": "迪奥、香奈儿、施华洛世奇"}
    )
    
    # 添加长对话，触发压缩
    manager.add_user_message("我想给女朋友买生日礼物，预算2000-3000元，她喜欢香水和首饰。")
    manager.add_assistant_message(
        "根据你的预算和她的喜好，我有以下推荐：\n\n"
        "【香水推荐】\n"
        "1. 迪奥花漾甜心淡香水 - 约800-1200元，甜美花香调，适合年轻女生\n"
        "2. 香奈儿5号淡香水 - 约1000-1500元，经典优雅，永不过时\n"
        "3. 祖马龙蓝风铃 - 约600-900元，清新自然，适合春夏\n\n"
        "【首饰推荐】\n"
        "1. 施华洛世奇天鹅项链 - 约800-1500元，经典设计，闪耀动人\n"
        "2. 潘多拉手链 - 约1000-2500元，可以定制串珠，很有纪念意义\n"
        "3. Tiffany 银项链 - 约2000-3000元，简约优雅，品牌认知度高\n\n"
        "【组合推荐】\n"
        "建议可以选择香水+小首饰的组合，既有心意又实用。"
        "比如迪奥花漾甜心（800元）+ 施华洛世奇小耳钉（500元），"
        "总预算1300元左右，剩下的预算还可以买束鲜花或者定制贺卡。"
    )
    
    manager.add_user_message("听起来不错，能不能再推荐一些可以定制的选项？")
    manager.add_assistant_message(
        "当然可以！定制选项会让礼物更有纪念意义：\n\n"
        "【可定制首饰】\n"
        "1. Pandora 手链 - 可以选择代表你们纪念日的串珠，"
        "比如心形、日期、她的星座等，每颗串珠都有特殊含义。\n"
        "2. 周生生定制项链 - 可以刻上名字缩写或特殊日期，"
        "18K金材质，价格约2000-3000元。\n"
        "3. 卡蒂罗情侣对戒 - 可以内圈刻字，简约设计，"
        "一对约1500-2500元。\n\n"
        "【定制香水体验】\n"
        "1. 祖马龙香水定制 - 可以选择不同香型组合，"
        "还可以在瓶身刻字，价格约800-1200元。\n"
        "2. 一些小众香氛品牌提供完全个性化定制，"
        "根据她的喜好调配专属香水，价格约1500-3000元。\n\n"
        "【其他定制选项】\n"
        "- 定制相册：打印你们的照片，手写祝福语\n"
        "- 定制音乐盒：播放你们的定情歌曲\n"
        "- 定制星空灯：投射出你们纪念日那天的星空\n\n"
        "我的建议是：如果预算允许，选择一件可以定制的首饰"
        "（比如潘多拉或周生生），再配上一束鲜花和手写卡片，"
        "这样既有实用价值，又充满情感温度。"
    )
    
    # 检查关键信息是否保留
    print("\n检查压缩后的上下文...")
    context = manager.get_context()
    stats = manager.get_statistics()
    
    print(f"总轮次: {stats['total_messages_count']}")
    print(f"窗口内轮次: {stats['window_size']}")
    print(f"已摘要轮次: {stats['summarized_count']}")
    print(f"压缩次数: {stats['compression_count']}")
    
    # 验证关键信息是否存在
    print("\n验证关键信息是否被保留...")
    key_info_found = False
    for msg in context:
        if "关键信息" in msg["content"]:
            key_info_found = True
            print("✓ 关键信息块已找到：")
            print(msg["content"])
            break
    
    if not key_info_found:
        print("✗ 警告：关键信息块未找到！")
    else:
        # 检查具体内容
        context_str = str(context)
        checks = [
            ("用户意图: 购买生日礼物", "意图"),
            ("收礼人: 女朋友", "实体"),
            ("预算: 2000-3000元", "约束"),
            ("品牌偏好: 迪奥、香奈儿、施华洛世奇", "偏好"),
        ]
        
        for check_str, name in checks:
            if check_str in context_str:
                print(f"  ✓ {name}信息完整")
            else:
                print(f"  ✗ {name}信息可能丢失")


def demo_different_budgets():
    """不同预算对比演示"""
    print("\n" + "=" * 60)
    print("演示 4: 不同预算对比 - 展示预算收紧后的变化")
    print("=" * 60)
    
    # 准备相同的对话内容
    conversations = [
        (Role.USER, "我想学习编程，应该从哪门语言开始？"),
        (Role.ASSISTANT, "这是一个很好的问题！选择第一门编程语言取决于你的目标：\n\n"
                        "1. 如果你想做网站开发：推荐 Python（后端）或 JavaScript（前端）\n"
                        "2. 如果你想做数据分析/人工智能：强烈推荐 Python\n"
                        "3. 如果你想做移动应用：Swift（iOS）或 Kotlin（Android）\n"
                        "4. 如果你想做游戏开发：C#（Unity）或 C++（Unreal）\n\n"
                        "对于大多数初学者，我推荐 Python。原因：\n"
                        "- 语法简洁，接近自然英语\n"
                        "- 社区活跃，学习资源丰富\n"
                        "- 应用领域广泛，从Web到AI都能用\n"
                        "- 就业前景好"),
        (Role.USER, "好的，那我就学 Python！有什么推荐的学习路线吗？"),
        (Role.ASSISTANT, "太棒了！以下是一个完整的 Python 学习路线：\n\n"
                        "【第一阶段：基础语法（2-4周）】\n"
                        "- 变量、数据类型、运算符\n"
                        "- 条件判断、循环结构\n"
                        "- 函数、模块、包\n"
                        "- 面向对象编程基础\n"
                        "- 异常处理\n\n"
                        "【第二阶段：核心库（2-3周）】\n"
                        "- 标准库：os, sys, collections, itertools\n"
                        "- 第三方库：requests（网络请求）\n"
                        "- 第三方库：beautifulsoup4（网页解析）\n"
                        "- 数据库：sqlite3, pymysql\n\n"
                        "【第三阶段：方向选择】\n"
                        "A. Web开发：Django 或 Flask\n"
                        "B. 数据分析：NumPy, Pandas, Matplotlib\n"
                        "C. 人工智能：TensorFlow, PyTorch\n"
                        "D. 自动化测试：Selenium, pytest\n\n"
                        "【推荐资源】\n"
                        "- 廖雪峰 Python 教程（入门）\n"
                        "- 《Python编程：从入门到实践》（书籍）\n"
                        "- LeetCode 刷题（算法练习）\n"
                        "- 实际项目（最重要！）"),
        (Role.USER, "非常详细！那我每天应该学习多长时间比较合适？"),
        (Role.ASSISTANT, "学习时间因人而异，但有一些通用建议：\n\n"
                        "【初学者建议】\n"
                        "1. 每天至少 1-2 小时的专注学习时间\n"
                        "2. 最好能保证连续学习，而不是碎片化\n"
                        "3. 周末可以安排 4-6 小时的深度学习\n\n"
                        "【高效学习策略】\n"
                        "1. 番茄工作法：25分钟专注学习 + 5分钟休息\n"
                        "2. 学练结合：每学一个概念，马上写代码练习\n"
                        "3. 项目驱动：带着具体问题去学习\n"
                        "4. 输出总结：用自己的话记录学习笔记\n\n"
                        "【时间规划示例】\n"
                        "周一到周五（上班族）：\n"
                        "- 早上 30分钟：复习前一天内容\n"
                        "- 晚上 1.5小时：学习新知识 + 练习\n"
                        "\n"
                        "周末：\n"
                        "- 周六 3小时：深度学习 + 小项目\n"
                        "- 周日 2小时：复习总结 + 下周规划\n\n"
                        "【关键提醒】\n"
                        "1. 坚持比时长更重要！每天1小时 > 偶尔学8小时\n"
                        "2. 不要急于求成，基础打牢才能走得更远\n"
                        "3. 遇到卡壳很正常，学会查文档和调试\n"
                        "4. 3-6个月后尝试做一个完整项目，这是最好的检验方式"),
    ]
    
    # 测试不同预算
    budgets = [800, 500, 300]
    
    for budget in budgets:
        print(f"\n{'─' * 60}")
        print(f"预算: {budget} tokens")
        print(f"{'─' * 60}")
        
        manager = ContextManager(
            max_tokens=budget,
            system_prompt="你是一个编程学习顾问。",
            summary_token_ratio=0.25
        )
        
        # 设置关键信息
        manager.set_key_info(
            intent="学习 Python 编程",
            entities={"目标": "编程入门", "语言选择": "Python"},
            constraints=["零基础", "希望有详细学习路线"]
        )
        
        # 添加所有对话
        for role, content in conversations:
            manager.add_message(role, content)
        
        stats = manager.get_statistics()
        context = manager.get_context()
        
        print(f"总 token: {stats['current_total_tokens']} / {stats['max_tokens']}")
        print(f"窗口内消息: {stats['window_size']} 轮")
        print(f"已摘要消息: {stats['summarized_count']} 轮")
        print(f"压缩次数: {stats['compression_count']}")
        
        print("\n上下文结构:")
        for i, msg in enumerate(context):
            role = msg['role']
            preview = msg['content'][:50].replace('\n', ' ')
            if len(msg['content']) > 50:
                preview += "..."
            print(f"  [{i+1}] {role}: {preview}")


if __name__ == "__main__":
    print("=" * 60)
    print("Agent 对话上下文管理系统 - 演示")
    print("=" * 60)
    
    demo_basic_usage()
    demo_budget_compression()
    demo_key_info_persistence()
    demo_different_budgets()
    
    print("\n" + "=" * 60)
    print("演示完成！运行 pytest 来执行单元测试。")
    print("=" * 60)
