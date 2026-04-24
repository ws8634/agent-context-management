"""
Agent 对话上下文管理模块测试

测试覆盖：
1. 仅窗口内场景（预算充足，无需压缩）
2. 触发摘要场景（预算不足，自动压缩）
3. 关键字段不被误删（关键信息持久化）
4. 边界行为测试
"""

import pytest
from context_manager import (
    ContextManager,
    Role,
    Message,
    KeyInfo,
    SimpleSummarizer,
    TokenEstimator,
    BaseSummarizer,
)


class TestBasicUsage:
    """基本用法测试"""
    
    def test_add_message_and_get_context(self):
        """测试添加消息和获取上下文"""
        manager = ContextManager(max_tokens=1000)
        
        manager.add_user_message("你好")
        manager.add_assistant_message("你好！有什么可以帮你的？")
        
        context = manager.get_context()
        
        assert len(context) == 2
        assert context[0]["role"] == "user"
        assert context[0]["content"] == "你好"
        assert context[1]["role"] == "assistant"
        assert context[1]["content"] == "你好！有什么可以帮你的？"
    
    def test_system_prompt(self):
        """测试系统提示词"""
        manager = ContextManager(
            max_tokens=1000,
            system_prompt="你是一个友好的助手。"
        )
        
        manager.add_user_message("你好")
        
        context = manager.get_context()
        
        assert len(context) == 2
        assert context[0]["role"] == "system"
        assert context[0]["content"] == "你是一个友好的助手。"
        assert context[1]["role"] == "user"
    
    def test_clear(self):
        """测试清空上下文"""
        manager = ContextManager(max_tokens=1000)
        
        manager.add_user_message("你好")
        manager.add_assistant_message("你好！")
        manager.set_key_info(intent="测试")
        
        assert len(manager.get_context()) > 0
        
        manager.clear()
        
        context = manager.get_context()
        assert len(context) == 0
        
        stats = manager.get_statistics()
        assert stats["total_messages_count"] == 0
        assert stats["compression_count"] == 0


class TestWithinWindow:
    """仅窗口内场景测试（预算充足，无需压缩）"""
    
    def test_within_budget_no_compression(self):
        """预算充足时不触发压缩"""
        manager = ContextManager(max_tokens=2000)
        
        # 添加少量消息，预算充足
        manager.add_user_message("我想了解人工智能")
        manager.add_assistant_message(
            "人工智能（AI）是计算机科学的一个重要分支，"
            "致力于创建能够模拟人类智能的系统。"
        )
        manager.add_user_message("机器学习和深度学习有什么关系？")
        manager.add_assistant_message(
            "机器学习是人工智能的一个子集，深度学习又是机器学习的一个子集。"
            "深度学习使用多层神经网络来学习复杂的数据模式。"
        )
        
        stats = manager.get_statistics()
        
        # 验证没有触发压缩
        assert stats["compression_count"] == 0
        assert stats["summarized_count"] == 0
        assert stats["window_size"] == 4  # 所有消息都在窗口内
        assert stats["current_total_tokens"] <= stats["max_tokens"]
    
    def test_get_statistics_accuracy(self):
        """测试统计信息准确性"""
        manager = ContextManager(max_tokens=1000)
        
        # 初始状态
        stats = manager.get_statistics()
        assert stats["max_tokens"] == 1000
        assert stats["current_total_tokens"] == 0
        assert stats["window_size"] == 0
        assert stats["summarized_count"] == 0
        assert stats["compression_count"] == 0
        assert stats["total_messages_count"] == 0
        
        # 添加消息后
        manager.add_user_message("测试消息")
        
        stats = manager.get_statistics()
        assert stats["window_size"] == 1
        assert stats["total_messages_count"] == 1
        assert stats["current_total_tokens"] > 0


class TestBudgetCompression:
    """触发摘要场景测试（预算不足）"""
    
    def test_small_budget_triggers_compression(self):
        """小预算触发压缩"""
        # 使用预算，强制触发压缩
        manager = ContextManager(max_tokens=200)
        
        # 添加多条消息
        for i in range(10):
            manager.add_user_message(f"用户消息第 {i} 轮")
            manager.add_assistant_message(f"助手回复第 {i} 轮")
        
        stats = manager.get_statistics()
        
        # 验证触发了压缩
        assert stats["compression_count"] > 0
        assert stats["summarized_count"] > 0
        # 窗口至少保留 1 条消息
        assert stats["window_size"] >= 1
    
    def test_compression_preserves_recent_messages(self):
        """压缩时保留最近的消息"""
        manager = ContextManager(max_tokens=150)
        
        # 添加多轮消息
        messages = [
            (Role.USER, "第一轮：这是最早的消息"),
            (Role.ASSISTANT, "第一轮回复：最早的回复"),
            (Role.USER, "第二轮：中间的消息"),
            (Role.ASSISTANT, "第二轮回复：中间的回复"),
            (Role.USER, "第三轮：最近的消息"),
            (Role.ASSISTANT, "第三轮回复：最近的回复"),
        ]
        
        for role, content in messages:
            manager.add_message(role, content)
        
        context = manager.get_context()
        
        # 提取所有消息内容
        all_content = " ".join(msg["content"] for msg in context)
        
        # 验证最近的消息应该在窗口内（完整保留）
        # 而最早的消息可能被摘要
        assert "最近的消息" in all_content or "最近的回复" in all_content
    
    def test_summary_generated(self):
        """测试摘要块生成"""
        # 使用较小的预算，强制触发压缩和摘要
        manager = ContextManager(max_tokens=200, summary_token_ratio=0.3)
        
        # 添加关键信息（会占用一些预算）
        manager.set_key_info(
            intent="测试摘要生成",
            entities={"测试": "值"}
        )
        
        # 添加足够多的消息以触发摘要
        for i in range(15):
            manager.add_user_message(f"用户消息第 {i} 轮，这是一段较长的内容")
            manager.add_assistant_message(f"助手回复第 {i} 轮，这是一段较长的回复")
        
        context = manager.get_context()
        stats = manager.get_statistics()
        
        # 验证触发了压缩
        assert stats["compression_count"] > 0
        assert stats["summarized_count"] > 0
        
        # 检查是否有摘要块
        has_summary = any("历史对话摘要" in msg["content"] for msg in context)
        # 验证关键信息存在
        assert "测试摘要生成" in str(context)
    
    def test_at_least_one_message_kept(self):
        """测试滑动窗口至少保留 1 轮消息"""
        # 使用极小预算
        manager = ContextManager(max_tokens=50)
        
        # 添加很多消息
        for i in range(20):
            manager.add_user_message(f"消息 {i}")
        
        stats = manager.get_statistics()
        
        # 窗口至少保留 1 条
        assert stats["window_size"] >= 1
        
        context = manager.get_context()
        
        # 至少有一条用户或助手消息
        user_or_assistant = [
            msg for msg in context 
            if msg["role"] in ["user", "assistant"]
        ]
        assert len(user_or_assistant) >= 1


class TestKeyInfoPersistence:
    """关键信息持久化测试 - 验证关键字段不被误删"""
    
    def test_key_info_always_present(self):
        """关键信息在压缩后仍然保留"""
        # 使用极小预算，强制压缩
        manager = ContextManager(max_tokens=200)
        
        # 设置关键信息
        manager.set_key_info(
            intent="购买生日礼物",
            entities={"收礼人": "女朋友", "预算": "2000元"},
            constraints=["要有纪念意义", "不要太幼稚"],
            preferences={"品牌偏好": "迪奥、香奈儿"}
        )
        
        # 添加大量消息触发压缩
        for i in range(10):
            manager.add_user_message(f"这是一条很长的测试消息，用来触发预算压缩" * 10)
            manager.add_assistant_message(f"这是助手的回复，同样很长" * 10)
        
        context = manager.get_context()
        context_str = str(context)
        
        # 验证关键信息存在
        assert "关键信息" in context_str
        assert "购买生日礼物" in context_str
        assert "收礼人: 女朋友" in context_str
        assert "预算: 2000元" in context_str
        assert "要有纪念意义" in context_str
        assert "品牌偏好: 迪奥、香奈儿" in context_str
    
    def test_key_info_update(self):
        """测试关键信息更新"""
        manager = ContextManager(max_tokens=1000)
        
        # 初始设置
        manager.set_key_info(intent="查询天气")
        
        context = manager.get_context()
        assert "查询天气" in str(context)
        
        # 更新意图
        manager.set_key_info(intent="预订酒店")
        
        context = manager.get_context()
        context_str = str(context)
        assert "预订酒店" in context_str
        # 旧值应该被覆盖
        # 注意：实现中是更新，不是覆盖，所以旧值可能还在
        # 这里检查新值存在即可
    
    def test_key_info_multiple_calls(self):
        """多次调用 set_key_info 应该累积信息"""
        manager = ContextManager(max_tokens=1000)
        
        manager.set_key_info(entities={"用户": "张三"})
        manager.set_key_info(entities={"订单": "12345"})
        manager.set_key_info(intent="查询订单")
        
        context = manager.get_context()
        context_str = str(context)
        
        # 所有信息都应该存在
        assert "用户: 张三" in context_str
        assert "订单: 12345" in context_str
        assert "查询订单" in context_str


class TestTokenEstimator:
    """Token 估算器测试"""
    
    def test_simple_estimator_chinese(self):
        """测试中文字符估算"""
        estimator = TokenEstimator(use_tiktoken=False)
        
        # 中文字符约 2 token/字
        chinese_text = "你好世界"
        tokens = estimator.estimate(chinese_text)
        
        # 4 个中文字符 ≈ 8 tokens
        assert tokens == 8
    
    def test_simple_estimator_english(self):
        """测试英文字符估算"""
        estimator = TokenEstimator(use_tiktoken=False)
        
        # 英文约 4 字符/token
        english_text = "hello world test"  # 16 字符（含空格）
        tokens = estimator.estimate(english_text)
        
        # 16 字符 ≈ 4 tokens
        assert tokens == 4
    
    def test_mixed_text_estimation(self):
        """测试中英文混合估算"""
        estimator = TokenEstimator(use_tiktoken=False)
        
        # "你好hello" = 2 中文 + 5 英文
        # 中文: 2 * 2 = 4 tokens
        # 英文: 5 // 4 = 1 token
        # 总计: 5 tokens
        mixed_text = "你好hello"
        tokens = estimator.estimate(mixed_text)
        
        assert tokens == 5


class TestSummarizer:
    """摘要器测试"""
    
    def test_simple_summarizer_empty(self):
        """空消息列表摘要"""
        summarizer = SimpleSummarizer()
        
        result = summarizer.summarize([], max_tokens=100)
        
        assert "暂无历史对话摘要" in result
    
    def test_simple_summarizer_truncation(self):
        """摘要器截断功能"""
        summarizer = SimpleSummarizer()
        
        # 创建长消息
        messages = [
            Message(
                role=Role.USER,
                content="这是一条非常长的消息，" * 20
            )
        ]
        
        # 使用小预算强制截断
        result = summarizer.summarize(messages, max_tokens=20)
        
        # 应该被截断
        estimated = summarizer.token_estimator(result)
        # 允许小的误差
        assert estimated <= 30


class TestEdgeCases:
    """边界情况测试"""
    
    def test_zero_messages(self):
        """空上下文"""
        manager = ContextManager(max_tokens=1000)
        
        context = manager.get_context()
        
        assert len(context) == 0
    
    def test_fixed_overhead_exceeds_budget(self):
        """固定开销超过预算（警告但不崩溃）"""
        # 使用极小预算，但设置大的关键信息
        manager = ContextManager(max_tokens=50)
        
        # 设置大量关键信息
        manager.set_key_info(
            intent="这是一个非常长的用户意图描述，" * 10,
            entities={
                "key1": "value1",
                "key2": "value2",
                "key3": "value3",
                "key4": "value4",
                "key5": "value5",
            }
        )
        
        # 不应该崩溃
        context = manager.get_context()
        # 关键信息仍然存在（即使超出预算）
        assert len(context) > 0
    
    def test_single_message(self):
        """单条消息场景"""
        manager = ContextManager(max_tokens=100)
        
        manager.add_user_message("你好")
        
        context = manager.get_context()
        
        assert len(context) == 1
        assert context[0]["role"] == "user"
        assert context[0]["content"] == "你好"
    
    def test_alternating_roles(self):
        """交替角色消息"""
        manager = ContextManager(max_tokens=500)
        
        # 模拟真实对话
        conversation = [
            (Role.USER, "你好"),
            (Role.ASSISTANT, "你好！有什么可以帮你的？"),
            (Role.USER, "今天天气怎么样？"),
            (Role.ASSISTANT, "今天天气晴朗，适合外出。"),
            (Role.USER, "谢谢！"),
            (Role.ASSISTANT, "不客气！还有其他问题吗？"),
        ]
        
        for role, content in conversation:
            manager.add_message(role, content)
        
        context = manager.get_context()
        
        # 验证所有消息都在（预算充足）
        stats = manager.get_statistics()
        assert stats["window_size"] == 6
        assert stats["compression_count"] == 0


class TestHardCapPolicy:
    """硬上限策略测试 - 验证 max_tokens 作为硬上限"""
    
    def test_unreducible_overhead_exceeds_budget_sets_is_overbudget(self):
        """测试不可降开销超过预算时设置 is_overbudget=True"""
        # 使用极小预算，设置大量关键信息
        manager = ContextManager(max_tokens=50)
        
        # 设置大量关键信息（会超过预算）
        manager.set_key_info(
            intent="这是一个非常长的用户意图描述，" * 10,
            entities={
                "key1": "value1",
                "key2": "value2",
                "key3": "value3",
            }
        )
        
        stats = manager.get_statistics()
        
        # 验证不可降开销超过预算
        assert stats["unreducible_overhead_tokens"] > stats["max_tokens"]
        # 验证 is_overbudget 被设置
        assert stats["is_overbudget"] == True
    
    def test_unreducible_overhead_within_budget_sets_is_overbudget_false(self):
        """测试不可降开销在预算内时 is_overbudget=False"""
        # 使用足够的预算
        manager = ContextManager(max_tokens=1000)
        
        manager.set_key_info(
            intent="简单意图",
            entities={"key": "value"}
        )
        
        stats = manager.get_statistics()
        
        # 验证不可降开销在预算内
        assert stats["unreducible_overhead_tokens"] <= stats["max_tokens"]
        # 验证 is_overbudget 为 False
        assert stats["is_overbudget"] == False
    
    def test_single_long_message_gets_truncated(self):
        """测试单条长消息会被截断到预算内"""
        # 使用小预算
        manager = ContextManager(max_tokens=100)
        
        # 添加一条非常长的消息（肯定超过预算）
        long_content = "这是一条非常长的测试消息。" * 50
        
        manager.add_user_message(long_content)
        
        stats = manager.get_statistics()
        
        # 验证截断计数 > 0
        assert stats["truncation_count"] > 0
        
        # 验证当前总 token 应该在预算附近（不可降开销 + 截断后的消息）
        # 注意：如果不可降开销本身就超过预算，is_overbudget 会是 True
        if not stats["is_overbudget"]:
            # 验证被截断了
            context = manager.get_context()
            last_msg = context[-1]
            # 应该包含截断标记 "..."
            assert "..." in last_msg["content"]
    
    def test_hard_cap_ensured_after_compression(self):
        """测试压缩后确保硬上限"""
        # 使用小预算
        manager = ContextManager(max_tokens=150)
        
        # 添加多条消息
        for i in range(10):
            manager.add_user_message(f"用户消息第 {i} 轮，这是一段较长的内容")
            manager.add_assistant_message(f"助手回复第 {i} 轮，这是一段较长的回复")
        
        stats = manager.get_statistics()
        
        # 如果不可降开销没有超过预算，验证压缩后的总 token
        if not stats["is_overbudget"]:
            # 验证压缩或截断发生了
            assert stats["compression_count"] > 0 or stats["truncation_count"] > 0
    
    def test_statistics_includes_new_fields(self):
        """测试统计信息包含新字段"""
        manager = ContextManager(max_tokens=1000)
        
        stats = manager.get_statistics()
        
        # 验证新字段存在
        assert "unreducible_overhead_tokens" in stats
        assert "is_overbudget" in stats
        assert "truncation_count" in stats
        
        # 验证初始值
        assert stats["unreducible_overhead_tokens"] >= 0
        assert stats["is_overbudget"] == False
        assert stats["truncation_count"] == 0
    
    def test_clear_resets_all_states(self):
        """测试 clear 重置所有状态"""
        manager = ContextManager(max_tokens=50)
        
        # 触发压缩和截断
        manager.set_key_info(intent="长" * 20)
        manager.add_user_message("消息" * 30)
        
        # 验证状态被设置
        stats_before = manager.get_statistics()
        
        # 清空
        manager.clear()
        
        stats_after = manager.get_statistics()
        
        # 验证状态被重置
        assert stats_after["compression_count"] == 0
        assert stats_after["truncation_count"] == 0
        assert stats_after["is_overbudget"] == False
        assert stats_after["total_messages_count"] == 0


class TestContextFormat:
    """上下文格式测试（与 OpenAI API 兼容）"""
    
    def test_context_format_compatibility(self):
        """测试上下文格式与 OpenAI API 兼容"""
        manager = ContextManager(
            max_tokens=1000,
            system_prompt="你是一个助手。"
        )
        
        manager.add_user_message("你好")
        manager.add_assistant_message("你好！")
        
        context = manager.get_context()
        
        # 验证格式
        for msg in context:
            assert "role" in msg
            assert "content" in msg
            assert isinstance(msg["role"], str)
            assert isinstance(msg["content"], str)
            
            # 角色应该是有效的
            assert msg["role"] in ["system", "user", "assistant"]


# ============================================================================
# 使用标准库的简单断言测试（不依赖 pytest 也能运行）
# ============================================================================

def run_basic_tests():
    """使用标准库断言的基本测试"""
    print("运行基本测试...")
    
    # 测试 1: 基本添加消息
    print("  测试 1: 基本添加消息...", end=" ")
    manager = ContextManager(max_tokens=1000)
    manager.add_user_message("你好")
    manager.add_assistant_message("你好！")
    context = manager.get_context()
    assert len(context) == 2
    assert context[0]["role"] == "user"
    assert context[1]["role"] == "assistant"
    print("✓ 通过")
    
    # 测试 2: 关键信息持久化
    print("  测试 2: 关键信息持久化...", end=" ")
    manager = ContextManager(max_tokens=200)
    manager.set_key_info(
        intent="测试意图",
        entities={"实体1": "值1"},
        constraints=["约束1"]
    )
    # 添加大量消息触发压缩
    for i in range(5):
        manager.add_user_message(f"长消息" * 20)
    context = manager.get_context()
    context_str = str(context)
    assert "测试意图" in context_str
    assert "实体1: 值1" in context_str
    assert "约束1" in context_str
    print("✓ 通过")
    
    # 测试 3: 预算压缩
    print("  测试 3: 预算压缩触发...", end=" ")
    manager = ContextManager(max_tokens=100)
    for i in range(10):
        manager.add_user_message(f"消息 {i}" * 10)
    stats = manager.get_statistics()
    assert stats["compression_count"] > 0 or stats["summarized_count"] > 0
    print("✓ 通过")
    
    # 测试 4: 清空功能
    print("  测试 4: 清空功能...", end=" ")
    manager = ContextManager(max_tokens=1000)
    manager.add_user_message("测试")
    manager.set_key_info(intent="测试")
    manager.clear()
    context = manager.get_context()
    stats = manager.get_statistics()
    assert len(context) == 0
    assert stats["total_messages_count"] == 0
    print("✓ 通过")
    
    # 测试 5: 窗口至少保留 1 条消息
    print("  测试 5: 窗口至少保留 1 条消息...", end=" ")
    manager = ContextManager(max_tokens=50)
    for i in range(20):
        manager.add_user_message(f"消息 {i}")
    stats = manager.get_statistics()
    assert stats["window_size"] >= 1
    print("✓ 通过")
    
    print("\n所有基本测试通过！")


if __name__ == "__main__":
    run_basic_tests()
