from __future__ import annotations

from collections.abc import Sequence
from typing import Optional, Union

from langchain_core.language_models import BaseLanguageModel
from langchain_core.prompts import BasePromptTemplate
from langchain_core.runnables import Runnable, RunnablePassthrough
from langchain_core.tools import BaseTool
from langchain_core.tools.render import ToolsRenderer, render_text_description

from langchain.agents import AgentOutputParser
from langchain.agents.format_scratchpad import format_log_to_str
from langchain.agents.output_parsers import ReActSingleInputOutputParser


def create_react_agent(
    llm: BaseLanguageModel,
    tools: Sequence[BaseTool],
    prompt: BasePromptTemplate,
    output_parser: Optional[AgentOutputParser] = None,
    tools_renderer: ToolsRenderer = render_text_description,
    *,
    stop_sequence: Union[bool, list[str]] = True,
) -> Runnable:
    """
    创建ReAct Agent - 现代化的LCEL实现方式

    🆕 这是现代ReAct Agent的推荐实现方式，基于LCEL (LangChain Expression Language)

    与传统Agent类的区别:
    📊 传统方式: Agent.plan() → LLMChain.predict() → OutputParser.parse()
    🔄 现代方式: Runnable链式调用 → prompt | llm | output_parser

    优势:
    ✅ 更好的组合性和可扩展性
    ✅ 支持流式处理和异步操作
    ✅ 与LCEL生态完全兼容
    ✅ 更简洁的代码结构

    基于论文: "ReAct: Synergizing Reasoning and Acting in Language Models"
    (https://arxiv.org/abs/2210.03629)

    .. warning::
       虽然这个实现基于ReAct论文，但在生产环境中建议使用LangGraph版本。
       LangGraph提供更强大和功能丰富的实现。
       参考: https://langchain-ai.github.io/langgraph/reference/prebuilt/#langgraph.prebuilt.chat_agent_executor.create_react_agent

    Args:
        llm: LLM to use as the agent.
        tools: Tools this agent has access to.
        prompt: The prompt to use. See Prompt section below for more.
        output_parser: AgentOutputParser for parse the LLM output.
        tools_renderer: This controls how the tools are converted into a string and
            then passed into the LLM. Default is `render_text_description`.
        stop_sequence: bool or list of str.
            If True, adds a stop token of "Observation:" to avoid hallucinates.
            If False, does not add a stop token.
            If a list of str, uses the provided list as the stop tokens.

            Default is True. You may to set this to False if the LLM you are using
            does not support stop sequences.

    Returns:
        A Runnable sequence representing an agent. It takes as input all the same input
        variables as the prompt passed in does. It returns as output either an
        AgentAction or AgentFinish.

    Examples:

        .. code-block:: python

            from langchain import hub
            from langchain_community.llms import OpenAI
            from langchain.agents import AgentExecutor, create_react_agent

            prompt = hub.pull("hwchase17/react")
            model = OpenAI()
            tools = ...

            agent = create_react_agent(model, tools, prompt)
            agent_executor = AgentExecutor(agent=agent, tools=tools)

            agent_executor.invoke({"input": "hi"})

            # Use with chat history
            from langchain_core.messages import AIMessage, HumanMessage
            agent_executor.invoke(
                {
                    "input": "what's my name?",
                    # Notice that chat_history is a string
                    # since this prompt is aimed at LLMs, not chat models
                    "chat_history": "Human: My name is Bob\\nAI: Hello Bob!",
                }
            )

    Prompt:

        The prompt must have input keys:
            * `tools`: contains descriptions and arguments for each tool.
            * `tool_names`: contains all tool names.
            * `agent_scratchpad`: contains previous agent actions and tool outputs as a string.

        Here's an example:

        .. code-block:: python

            from langchain_core.prompts import PromptTemplate

            template = '''Answer the following questions as best you can. You have access to the following tools:

            {tools}

            Use the following format:

            Question: the input question you must answer
            Thought: you should always think about what to do
            Action: the action to take, should be one of [{tool_names}]
            Action Input: the input to the action
            Observation: the result of the action
            ... (this Thought/Action/Action Input/Observation can repeat N times)
            Thought: I now know the final answer
            Final Answer: the final answer to the original input question

            Begin!

            Question: {input}
            Thought:{agent_scratchpad}'''

            prompt = PromptTemplate.from_template(template)

    """  # noqa: E501
    missing_vars = {"tools", "tool_names", "agent_scratchpad"}.difference(
        prompt.input_variables + list(prompt.partial_variables),
    )
    if missing_vars:
        msg = f"Prompt missing required variables: {missing_vars}"
        raise ValueError(msg)

    prompt = prompt.partial(
        tools=tools_renderer(list(tools)),
        tool_names=", ".join([t.name for t in tools]),
    )
    if stop_sequence:
        stop = ["\nObservation"] if stop_sequence is True else stop_sequence
        llm_with_stop = llm.bind(stop=stop)
    else:
        llm_with_stop = llm
    output_parser = output_parser or ReActSingleInputOutputParser()

    # 🔄 构建LCEL链式处理流程 - 这就是现代ReAct Agent的"plan"实现
    return (
        # 📝 第1步: 预处理输入数据
        RunnablePassthrough.assign(
            # 将intermediate_steps转换为agent_scratchpad格式
            # 这相当于传统Agent中的_construct_scratchpad方法
            agent_scratchpad=lambda x: format_log_to_str(x["intermediate_steps"]),
        )
        # 📋 第2步: 应用prompt模板
        # 将工具描述、历史记录、用户输入组合成完整的prompt
        | prompt
        # 🧠 第3步: LLM推理
        # 生成ReAct格式的响应 ("Thought: ... Action: ... Action Input: ...")
        | llm_with_stop
        # 📝 第4步: 输出解析
        # 将LLM文本输出解析为AgentAction或AgentFinish对象
        | output_parser
    )

    # 💡 这个链式结构等价于传统Agent的plan方法:
    # 1. prep_inputs → RunnablePassthrough.assign
    # 2. llm_chain.predict → prompt | llm
    # 3. output_parser.parse → output_parser
    #
    # 但提供了更好的可组合性和流式处理支持！
