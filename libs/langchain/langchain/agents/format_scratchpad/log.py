from langchain_core.agents import AgentAction


def format_log_to_str(
    intermediate_steps: list[tuple[AgentAction, str]],  # 🎯 这就是Agent的完整记忆!
    observation_prefix: str = "Observation: ",
    llm_prefix: str = "Thought: ",
) -> str:
    """
    🔄 intermediate_steps的最终转换器 - 从结构化数据到LLM可理解的文本

    📊 数据流追踪:
    AgentExecutor._call()
    → intermediate_steps = [(action1, obs1), (action2, obs2), ...]  # 原始数据
    → plan(intermediate_steps)  # 传递给Agent
    → format_log_to_str(intermediate_steps)
    → "Thought: ... Action: ... Observation: ..."  # LLM可读格式
    → 注入到prompt模板中
    → LLM基于完整历史生成下一步决策

    🧠 这个函数实现了Agent的"记忆回放"功能，将历史的思考-行动-观察
    循环转换为LLM能理解的文本格式，让Agent能够基于完整历史做决策。

    📝 生成的scratchpad格式示例:
    ```
    Thought: 我需要搜索Python相关信息
    Action: search_tool
    Action Input: "Python programming"
    Observation: Python是一种高级编程语言...
    Thought: 现在我有了基础信息，需要更具体的内容
    Action: search_tool
    Action Input: "Python pandas库"
    Observation: Pandas是Python的数据分析库...
    Thought:
    ```

    🔄 在ReAct Agent的LCEL链中的作用:
    RunnablePassthrough.assign(
        agent_scratchpad=lambda x: format_log_to_str(x["intermediate_steps"])
    )
    ↓ 这个函数将历史步骤转换为prompt的一部分
    ↓ LLM看到完整的思考历史，能够:
    1. 避免重复相同的错误行动
    2. 基于之前的观察做出更好的决策
    3. 保持推理的连续性和一致性

    Args:
        intermediate_steps: 历史步骤列表，每个元素是(AgentAction, observation)元组
                          - AgentAction.log 包含完整的思考过程
                          - observation 是工具执行的结果
        observation_prefix: 观察结果的前缀，默认"Observation: "
        llm_prefix: LLM思考的前缀，默认"Thought: "

    Returns:
        str: 格式化的思考轨迹字符串，可直接插入到prompt中
    """
    thoughts = ""
    # 🔄 遍历每一步历史记录，重建完整的思考轨迹
    for action, observation in intermediate_steps:
        """
        🎯 关键数据解构:
        action: AgentAction对象
        ├── action.tool: 工具名称 (如 "search", "calculator")
        ├── action.tool_input: 工具参数 (如 {"query": "Python"})
        └── action.log: 🔥 完整的LLM输出! 包含:
            "Thought: 我需要搜索...
             Action: search
             Action Input: Python"

        observation: 工具执行的真实结果字符串
        """

        # 📖 添加Agent之前的思考和行动记录
        thoughts += action.log  # 包含: Thought + Action + Action Input

        # ➕ 添加观察结果和为下一轮思考准备提示符
        thoughts += f"\n{observation_prefix}{observation}\n{llm_prefix}"
        """
        🔄 构建格式:
        "Thought: [之前的思考]
         Action: [工具名]
         Action Input: [参数]
         Observation: [工具结果]
         Thought: "  ← 为新一轮思考准备
        """

    return thoughts
    """
    🎯 返回的thoughts字符串就是Agent的完整"记忆"！

    LLM将看到类似这样的内容:
    "Thought: 我需要查找Python信息
     Action: search
     Action Input: Python programming
     Observation: Python is a programming language...
     Thought: 现在我知道了基础信息，需要更具体的
     Action: search
     Action Input: Python pandas
     Observation: Pandas is a data analysis library...
     Thought: "

    💡 这个函数是连接"历史记录"和"当前决策"的桥梁，
    让Agent具备了持续学习和改进的能力！
    """
