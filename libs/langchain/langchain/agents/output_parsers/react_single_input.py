import re
from typing import Union

from langchain_core.agents import AgentAction, AgentFinish
from langchain_core.exceptions import OutputParserException
from typing_extensions import override

from langchain.agents.agent import AgentOutputParser
from langchain.agents.mrkl.prompt import FORMAT_INSTRUCTIONS

FINAL_ANSWER_ACTION = "Final Answer:"
MISSING_ACTION_AFTER_THOUGHT_ERROR_MESSAGE = (
    "Invalid Format: Missing 'Action:' after 'Thought:'"
)
MISSING_ACTION_INPUT_AFTER_ACTION_ERROR_MESSAGE = (
    "Invalid Format: Missing 'Action Input:' after 'Action:'"
)
FINAL_ANSWER_AND_PARSABLE_ACTION_ERROR_MESSAGE = (
    "Parsing LLM output produced both a final answer and a parse-able action:"
)


class ReActSingleInputOutputParser(AgentOutputParser):
    """Parses ReAct-style LLM calls that have a single tool input.

    Expects output to be in one of two formats.

    If the output signals that an action should be taken,
    should be in the below format. This will result in an AgentAction
    being returned.

    ```
    Thought: agent thought here
    Action: search
    Action Input: what is the temperature in SF?
    ```

    If the output signals that a final answer should be given,
    should be in the below format. This will result in an AgentFinish
    being returned.

    ```
    Thought: agent thought here
    Final Answer: The temperature is 100 degrees
    ```

    """

    @override
    def get_format_instructions(self) -> str:
        return FORMAT_INSTRUCTIONS

    @override
    def parse(self, text: str) -> Union[AgentAction, AgentFinish]:
        """
        🔥 ReAct格式解析的核心逻辑 - 这就是链式调用最终到达的地方!

        💡 解答了"output_parser链式调用时怎么决定调用哪个方法"的问题:

        🔄 调用路径总结:
        LCEL链: prompt | llm | output_parser
        → output_parser.invoke() [Runnable接口的标准方法]
        → self.parse_result() [BaseOutputParser的通用入口]
        → self.parse() [🔥 各个具体parser实现的核心方法]
        → ReActSingleInputOutputParser.parse() [这里!]

        🎯 多态机制:
        - 运行时根据实际parser类型调用对应的parse()方法
        - ReAct parser解析"Thought: Action: Action Input:"格式
        - JSON parser解析JSON格式
        - 每个parser都有自己的parse()实现

        📝 解析的LLM输出示例:
        ```
        Thought: 我需要搜索北京天气
        Action: search
        Action Input: 北京今天天气
        ```
        或
        ```
        Thought: 我已经得到了答案
        Final Answer: 北京今天晴天，20°C
        ```
        """
        # 🔍 检查是否包含最终答案标识
        includes_answer = FINAL_ANSWER_ACTION in text

        # 📝 ReAct格式的正则表达式匹配
        regex = (
            r"Action\s*\d*\s*:[\s]*(.*?)[\s]*Action\s*\d*\s*Input\s*\d*\s*:[\s]*(.*)"
        )
        action_match = re.search(regex, text, re.DOTALL)

        if action_match:
            # ✅ 成功匹配到Action格式
            if includes_answer:
                # ❌ 错误：同时包含Action和Final Answer
                msg = f"{FINAL_ANSWER_AND_PARSABLE_ACTION_ERROR_MESSAGE}: {text}"
                raise OutputParserException(msg)

            # 📤 提取工具名称和输入参数
            action = action_match.group(1).strip()  # 工具名称
            action_input = action_match.group(2)    # 工具输入
            tool_input = action_input.strip(" ").strip('"')

            # 🎯 返回AgentAction - Agent将执行这个工具
            return AgentAction(action, tool_input, text)

        if includes_answer:
            # ✅ 包含最终答案 - Agent完成任务
            return AgentFinish(
                {"output": text.split(FINAL_ANSWER_ACTION)[-1].strip()},
                text,
            )

        # ❌ 格式错误处理 - 缺少Action
        if not re.search(r"Action\s*\d*\s*:[\s]*(.*?)", text, re.DOTALL):
            msg = f"Could not parse LLM output: `{text}`"
            raise OutputParserException(
                msg,
                observation=MISSING_ACTION_AFTER_THOUGHT_ERROR_MESSAGE,
                llm_output=text,
                send_to_llm=True,
            )

        # ❌ 格式错误处理 - 缺少Action Input
        if not re.search(
            r"[\s]*Action\s*\d*\s*Input\s*\d*\s*:[\s]*(.*)",
            text,
            re.DOTALL,
        ):
            msg = f"Could not parse LLM output: `{text}`"
            raise OutputParserException(
                msg,
                observation=MISSING_ACTION_INPUT_AFTER_ACTION_ERROR_MESSAGE,
                llm_output=text,
                send_to_llm=True,
            )

        # ❌ 其他解析失败情况
        msg = f"Could not parse LLM output: `{text}`"
        raise OutputParserException(msg)

    @property
    def _type(self) -> str:
        return "react-single-input"
