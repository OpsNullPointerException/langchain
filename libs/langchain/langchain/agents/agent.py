"""
LangChain Agent核心模块 - 接收输入并产生动作和动作输入的链式处理器

这个模块包含了LangChain Agent框架的核心类和接口:
- BaseSingleActionAgent: 单动作Agent的基类
- BaseMultiActionAgent: 多动作Agent的基类
- AgentExecutor: Agent执行器,负责运行Agent并管理工具调用
- RunnableAgent: 基于Runnable的现代Agent实现
"""

from __future__ import annotations

import asyncio
import builtins
import contextlib
import json
import logging
import time
from abc import abstractmethod
from collections.abc import AsyncIterator, Iterator, Sequence
from pathlib import Path
from typing import (
    Any,
    Callable,
    Optional,
    Union,
    cast,
)

import yaml
from langchain_core._api import deprecated
from langchain_core.agents import AgentAction, AgentFinish, AgentStep
from langchain_core.callbacks import (
    AsyncCallbackManagerForChainRun,
    AsyncCallbackManagerForToolRun,
    BaseCallbackManager,
    CallbackManagerForChainRun,
    CallbackManagerForToolRun,
    Callbacks,
)
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseLanguageModel
from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import BaseOutputParser
from langchain_core.prompts import BasePromptTemplate
from langchain_core.prompts.few_shot import FewShotPromptTemplate
from langchain_core.prompts.prompt import PromptTemplate
from langchain_core.runnables import Runnable, RunnableConfig, ensure_config
from langchain_core.runnables.utils import AddableDict
from langchain_core.tools import BaseTool
from langchain_core.utils.input import get_color_mapping
from pydantic import BaseModel, ConfigDict, model_validator
from typing_extensions import Self, override

from langchain._api.deprecation import AGENT_DEPRECATION_WARNING
from langchain.agents.agent_iterator import AgentExecutorIterator
from langchain.agents.agent_types import AgentType
from langchain.agents.tools import InvalidTool
from langchain.chains.base import Chain
from langchain.chains.llm import LLMChain
from langchain.utilities.asyncio import asyncio_timeout

logger = logging.getLogger(__name__)


class BaseSingleActionAgent(BaseModel):
    """
    单动作Agent基类 - 每次只能执行一个动作的Agent

    这是所有单动作Agent的抽象基类，定义了Agent的核心接口:
    - plan(): 决策方法，根据历史步骤和输入决定下一步动作
    - input_keys: 定义Agent需要的输入参数
    - return_values: 定义Agent的返回值
    """

    @property
    def return_values(self) -> list[str]:
        """Return values of the agent."""
        return ["output"]

    def get_allowed_tools(self) -> Optional[list[str]]:
        """Get allowed tools."""
        return None

    @abstractmethod
    def plan(
        self,
        intermediate_steps: list[tuple[AgentAction, str]],
        callbacks: Callbacks = None,
        **kwargs: Any,
    ) -> Union[AgentAction, AgentFinish]:
        """
        Agent的核心决策方法 - 根据输入和历史决定下一步行动

        这是Agent的"大脑"，负责分析当前情况并决定:
        1. 是否需要调用工具 (返回AgentAction)
        2. 是否已完成任务 (返回AgentFinish)

        Args:
            intermediate_steps: 到目前为止LLM执行的步骤历史
                格式: [(AgentAction, observation), ...]
                每个元组包含: (执行的动作, 观察到的结果)
            callbacks: 回调函数管理器，用于日志记录和监控
            **kwargs: 用户输入的其他参数

        Returns:
            Union[AgentAction, AgentFinish]:
                - AgentAction: 指定要使用的工具和输入参数
                - AgentFinish: 表示任务完成，包含最终结果
        """

    @abstractmethod
    async def aplan(
        self,
        intermediate_steps: list[tuple[AgentAction, str]],
        callbacks: Callbacks = None,
        **kwargs: Any,
    ) -> Union[AgentAction, AgentFinish]:
        """Async given input, decided what to do.

        Args:
            intermediate_steps: Steps the LLM has taken to date,
                along with observations.
            callbacks: Callbacks to run.
            **kwargs: User inputs.

        Returns:
            Action specifying what tool to use.
        """

    @property
    @abstractmethod
    def input_keys(self) -> list[str]:
        """Return the input keys.

        :meta private:
        """

    def return_stopped_response(
        self,
        early_stopping_method: str,
        intermediate_steps: list[tuple[AgentAction, str]],  # noqa: ARG002
        **_: Any,
    ) -> AgentFinish:
        """Return response when agent has been stopped due to max iterations.

        Args:
            early_stopping_method: Method to use for early stopping.
            intermediate_steps: Steps the LLM has taken to date,
                along with observations.

        Returns:
            AgentFinish: Agent finish object.

        Raises:
            ValueError: If `early_stopping_method` is not supported.
        """
        if early_stopping_method == "force":
            # `force` just returns a constant string
            return AgentFinish(
                {"output": "Agent stopped due to iteration limit or time limit."},
                "",
            )
        msg = f"Got unsupported early_stopping_method `{early_stopping_method}`"
        raise ValueError(msg)

    @classmethod
    def from_llm_and_tools(
        cls,
        llm: BaseLanguageModel,
        tools: Sequence[BaseTool],
        callback_manager: Optional[BaseCallbackManager] = None,
        **kwargs: Any,
    ) -> BaseSingleActionAgent:
        """Construct an agent from an LLM and tools.

        Args:
            llm: Language model to use.
            tools: Tools to use.
            callback_manager: Callback manager to use.
            kwargs: Additional arguments.

        Returns:
            BaseSingleActionAgent: Agent object.
        """
        raise NotImplementedError

    @property
    def _agent_type(self) -> str:
        """Return Identifier of an agent type."""
        raise NotImplementedError

    @override
    def dict(self, **kwargs: Any) -> builtins.dict:
        """Return dictionary representation of agent.

        Returns:
            Dict: Dictionary representation of agent.
        """
        _dict = super().model_dump()
        try:
            _type = self._agent_type
        except NotImplementedError:
            _type = None
        if isinstance(_type, AgentType):
            _dict["_type"] = str(_type.value)
        elif _type is not None:
            _dict["_type"] = _type
        return _dict

    def save(self, file_path: Union[Path, str]) -> None:
        """Save the agent.

        Args:
            file_path: Path to file to save the agent to.

        Example:
        .. code-block:: python

            # If working with agent executor
            agent.agent.save(file_path="path/agent.yaml")

        """
        # Convert file to Path object.
        save_path = Path(file_path) if isinstance(file_path, str) else file_path

        directory_path = save_path.parent
        directory_path.mkdir(parents=True, exist_ok=True)

        # Fetch dictionary to save
        agent_dict = self.dict()
        if "_type" not in agent_dict:
            msg = f"Agent {self} does not support saving"
            raise NotImplementedError(msg)

        if save_path.suffix == ".json":
            with save_path.open("w") as f:
                json.dump(agent_dict, f, indent=4)
        elif save_path.suffix.endswith((".yaml", ".yml")):
            with save_path.open("w") as f:
                yaml.dump(agent_dict, f, default_flow_style=False)
        else:
            msg = f"{save_path} must be json or yaml"
            raise ValueError(msg)

    def tool_run_logging_kwargs(self) -> builtins.dict:
        """Return logging kwargs for tool run."""
        return {}


class BaseMultiActionAgent(BaseModel):
    """
    多动作Agent基类 - 可以同时执行多个动作的Agent

    与单动作Agent不同，这类Agent可以在一次决策中返回多个动作，
    允许并行执行多个工具调用，提高效率。
    常用于需要同时处理多个独立任务的场景。
    """

    @property
    def return_values(self) -> list[str]:
        """Return values of the agent."""
        return ["output"]

    def get_allowed_tools(self) -> Optional[list[str]]:
        """Get allowed tools.

        Returns:
            Optional[List[str]]: Allowed tools.
        """
        return None

    @abstractmethod
    def plan(
        self,
        intermediate_steps: list[tuple[AgentAction, str]],
        callbacks: Callbacks = None,
        **kwargs: Any,
    ) -> Union[list[AgentAction], AgentFinish]:
        """Given input, decided what to do.

        Args:
            intermediate_steps: Steps the LLM has taken to date,
                along with the observations.
            callbacks: Callbacks to run.
            **kwargs: User inputs.

        Returns:
            Actions specifying what tool to use.
        """

    @abstractmethod
    async def aplan(
        self,
        intermediate_steps: list[tuple[AgentAction, str]],
        callbacks: Callbacks = None,
        **kwargs: Any,
    ) -> Union[list[AgentAction], AgentFinish]:
        """Async given input, decided what to do.

        Args:
            intermediate_steps: Steps the LLM has taken to date,
                along with the observations.
            callbacks: Callbacks to run.
            **kwargs: User inputs.

        Returns:
            Actions specifying what tool to use.
        """

    @property
    @abstractmethod
    def input_keys(self) -> list[str]:
        """Return the input keys.

        :meta private:
        """

    def return_stopped_response(
        self,
        early_stopping_method: str,
        intermediate_steps: list[tuple[AgentAction, str]],  # noqa: ARG002
        **_: Any,
    ) -> AgentFinish:
        """Return response when agent has been stopped due to max iterations.

        Args:
            early_stopping_method: Method to use for early stopping.
            intermediate_steps: Steps the LLM has taken to date,
                along with observations.

        Returns:
            AgentFinish: Agent finish object.

        Raises:
            ValueError: If `early_stopping_method` is not supported.
        """
        if early_stopping_method == "force":
            # `force` just returns a constant string
            return AgentFinish({"output": "Agent stopped due to max iterations."}, "")
        msg = f"Got unsupported early_stopping_method `{early_stopping_method}`"
        raise ValueError(msg)

    @property
    def _agent_type(self) -> str:
        """Return Identifier of an agent type."""
        raise NotImplementedError

    @override
    def dict(self, **kwargs: Any) -> builtins.dict:
        """Return dictionary representation of agent."""
        _dict = super().model_dump()
        with contextlib.suppress(NotImplementedError):
            _dict["_type"] = str(self._agent_type)
        return _dict

    def save(self, file_path: Union[Path, str]) -> None:
        """Save the agent.

        Args:
            file_path: Path to file to save the agent to.

        Raises:
            NotImplementedError: If agent does not support saving.
            ValueError: If file_path is not json or yaml.

        Example:
        .. code-block:: python

            # If working with agent executor
            agent.agent.save(file_path="path/agent.yaml")

        """
        # Convert file to Path object.
        save_path = Path(file_path) if isinstance(file_path, str) else file_path

        # Fetch dictionary to save
        agent_dict = self.dict()
        if "_type" not in agent_dict:
            msg = f"Agent {self} does not support saving."
            raise NotImplementedError(msg)

        directory_path = save_path.parent
        directory_path.mkdir(parents=True, exist_ok=True)

        if save_path.suffix == ".json":
            with save_path.open("w") as f:
                json.dump(agent_dict, f, indent=4)
        elif save_path.suffix.endswith((".yaml", ".yml")):
            with save_path.open("w") as f:
                yaml.dump(agent_dict, f, default_flow_style=False)
        else:
            msg = f"{save_path} must be json or yaml"
            raise ValueError(msg)

    def tool_run_logging_kwargs(self) -> builtins.dict:
        """Return logging kwargs for tool run."""

        return {}


class AgentOutputParser(BaseOutputParser[Union[AgentAction, AgentFinish]]):
    """
    Agent输出解析器基类 - 将LLM的文本输出解析为结构化的动作

    这是Agent框架中的关键组件，负责将LLM生成的自然语言文本
    转换为Agent可以执行的结构化动作对象。

    解析目标:
    - AgentAction: 包含工具名称、输入参数和思考过程
    - AgentFinish: 表示任务完成，包含最终答案
    """

    @abstractmethod
    def parse(self, text: str) -> Union[AgentAction, AgentFinish]:
        """
        解析LLM输出文本为Agent动作

        这是Agent能够理解LLM意图的关键步骤。
        不同类型的Agent有不同的输出格式和解析规则。

        Args:
            text: LLM生成的原始文本输出

        Returns:
            Union[AgentAction, AgentFinish]: 解析后的结构化动作

        常见的解析模式:
        - ReAct格式: "Thought: ... Action: tool_name Action Input: {...}"
        - JSON格式: {"action": "tool_name", "action_input": "..."}
        - 函数调用格式: tool_name(arg1="value1", arg2="value2")
        """


class MultiActionAgentOutputParser(
    BaseOutputParser[Union[list[AgentAction], AgentFinish]],
):
    """Base class for parsing agent output into agent actions/finish.

    This is used for agents that can return multiple actions.
    """

    @abstractmethod
    def parse(self, text: str) -> Union[list[AgentAction], AgentFinish]:
        """Parse text into agent actions/finish.

        Args:
            text: Text to parse.

        Returns:
            Union[List[AgentAction], AgentFinish]:
                List of agent actions or agent finish.
        """


class RunnableAgent(BaseSingleActionAgent):
    """
    基于Runnable的现代Agent实现 - LangChain推荐的Agent架构

    这是新一代的Agent实现，基于LangChain的Runnable接口:
    - 更好的组合性和可扩展性
    - 支持流式处理和异步操作
    - 与LCEL (LangChain Expression Language) 完全兼容
    """

    runnable: Runnable[dict, Union[AgentAction, AgentFinish]]
    """
    🔥 核心可运行对象 - 这就是现代Agent的"大脑"!

    💡 runnable的来源和本质:

    🏗️ 创建方式 (在create_react_agent()中):
    ```python
    agent = (
        RunnablePassthrough.assign(
            agent_scratchpad=lambda x: format_log_to_str(x["intermediate_steps"])
        )
        | prompt_template    # 构建提示词
        | llm              # 语言模型推理
        | output_parser    # 解析输出
    )
    ```

    🔄 这是一个LCEL链条，等价于:
    1. 接收输入 {input, intermediate_steps}
    2. 将intermediate_steps格式化为agent_scratchpad
    3. 将所有信息填入prompt模板
    4. 调用LLM进行推理
    5. 解析LLM输出为AgentAction或AgentFinish

    📤 输入格式: dict (包含intermediate_steps和用户输入)
    📥 输出格式: AgentAction (调用工具) 或 AgentFinish (完成任务)

    🎯 这就是为什么可以直接调用 self.runnable.invoke() -
    它封装了完整的Agent思考过程!
    """
    input_keys_arg: list[str] = []  # Agent需要的输入参数列表
    return_keys_arg: list[str] = []  # Agent返回的键列表
    stream_runnable: bool = True
    """
    是否启用流式处理 - 控制LLM调用方式

    True: 流式调用LLM，可以获取中间token，支持实时响应
    False: 非流式调用，等待完整响应后返回

    流式处理的优势:
    - 用户体验更好，可以看到实时生成过程
    - 支持stream_log获取详细的执行步骤
    - 可以提前中断长时间运行的任务
    """

    model_config = ConfigDict(
        arbitrary_types_allowed=True,
    )

    @property
    def return_values(self) -> list[str]:
        """Return values of the agent."""
        return self.return_keys_arg

    @property
    def input_keys(self) -> list[str]:
        """Return the input keys."""
        return self.input_keys_arg

    def plan(
        self,
        intermediate_steps: list[tuple[AgentAction, str]],
        callbacks: Callbacks = None,
        **kwargs: Any,
    ) -> Union[AgentAction, AgentFinish]:
        """Based on past history and current inputs, decide what to do.

        Args:
            intermediate_steps: Steps the LLM has taken to date,
                along with the observations.
            callbacks: Callbacks to run.
            **kwargs: User inputs.

        Returns:
            Action specifying what tool to use.
        """
        # 构建输入：合并用户输入和历史步骤
        inputs = {**kwargs, "intermediate_steps": intermediate_steps}
        final_output: Any = None

        if self.stream_runnable:
            # 流式处理模式：逐步接收LLM的输出token
            #
            # 优势：
            # 1. 支持实时响应，用户可以看到生成过程
            # 2. 可以通过stream_log追踪详细的执行步骤
            # 3. 支持提前中断长时间运行的任务
            #
            # 注意：虽然底层是流式的，但plan方法返回的是完整结果
            # 所以需要累积所有chunk得到最终输出
            for chunk in self.runnable.stream(inputs, config={"callbacks": callbacks}):
                if final_output is None:
                    final_output = chunk
                else:
                    # 累积输出块 (chunk可能是部分AgentAction或AgentFinish)
                    final_output += chunk
        else:
            # 非流式处理模式：等待完整响应
            final_output = self.runnable.invoke(inputs, config={"callbacks": callbacks})
            """
            🔥 关键调用: self.runnable.invoke()的完整解析

            📊 数据流追踪:
            输入 inputs = {
                "input": "用户问题",
                "intermediate_steps": [(action1, obs1), (action2, obs2), ...]
            }

            🔄 runnable内部执行 (LCEL链):
            1. RunnablePassthrough.assign()
               → 添加 agent_scratchpad = format_log_to_str(intermediate_steps)
            2. prompt_template
               → 构建完整提示词，包含历史、工具描述、用户问题
            3. llm
               → ChatGPT/Claude等模型进行推理
            4. output_parser
               → 解析为AgentAction或AgentFinish

            📤 输出 final_output:
            - AgentAction: {tool: "search", tool_input: "query", log: "思考过程"}
            - AgentFinish: {return_values: {"output": "最终答案"}}

            💡 这一行代码封装了Agent的完整"思考过程"!
            """

        return final_output

    async def aplan(
        self,
        intermediate_steps: list[tuple[AgentAction, str]],
        callbacks: Callbacks = None,
        **kwargs: Any,
    ) -> Union[
        AgentAction,
        AgentFinish,
    ]:
        """Async based on past history and current inputs, decide what to do.

        Args:
            intermediate_steps: Steps the LLM has taken to date,
                along with observations.
            callbacks: Callbacks to run.
            **kwargs: User inputs.

        Returns:
            Action specifying what tool to use.
        """
        inputs = {**kwargs, "intermediate_steps": intermediate_steps}
        final_output: Any = None
        if self.stream_runnable:
            # Use streaming to make sure that the underlying LLM is invoked in a
            # streaming
            # fashion to make it possible to get access to the individual LLM tokens
            # when using stream_log with the Agent Executor.
            # Because the response from the plan is not a generator, we need to
            # accumulate the output into final output and return that.
            async for chunk in self.runnable.astream(
                inputs,
                config={"callbacks": callbacks},
            ):
                if final_output is None:
                    final_output = chunk
                else:
                    final_output += chunk
        else:
            final_output = await self.runnable.ainvoke(
                inputs,
                config={"callbacks": callbacks},
            )
        return final_output


class RunnableMultiActionAgent(BaseMultiActionAgent):
    """Agent powered by Runnables."""

    runnable: Runnable[dict, Union[list[AgentAction], AgentFinish]]
    """Runnable to call to get agent actions."""
    input_keys_arg: list[str] = []
    return_keys_arg: list[str] = []
    stream_runnable: bool = True
    """Whether to stream from the runnable or not.

    If True then underlying LLM is invoked in a streaming fashion to make it possible
        to get access to the individual LLM tokens when using stream_log with the Agent
        Executor. If False then LLM is invoked in a non-streaming fashion and
        individual LLM tokens will not be available in stream_log.
    """

    model_config = ConfigDict(
        arbitrary_types_allowed=True,
    )

    @property
    def return_values(self) -> list[str]:
        """Return values of the agent."""
        return self.return_keys_arg

    @property
    def input_keys(self) -> list[str]:
        """Return the input keys.

        Returns:
            List of input keys.
        """
        return self.input_keys_arg

    def plan(
        self,
        intermediate_steps: list[tuple[AgentAction, str]],
        callbacks: Callbacks = None,
        **kwargs: Any,
    ) -> Union[
        list[AgentAction],
        AgentFinish,
    ]:
        """Based on past history and current inputs, decide what to do.

        Args:
            intermediate_steps: Steps the LLM has taken to date,
                along with the observations.
            callbacks: Callbacks to run.
            **kwargs: User inputs.

        Returns:
            Action specifying what tool to use.
        """
        inputs = {**kwargs, "intermediate_steps": intermediate_steps}
        final_output: Any = None
        if self.stream_runnable:
            # Use streaming to make sure that the underlying LLM is invoked in a
            # streaming
            # fashion to make it possible to get access to the individual LLM tokens
            # when using stream_log with the Agent Executor.
            # Because the response from the plan is not a generator, we need to
            # accumulate the output into final output and return that.
            for chunk in self.runnable.stream(inputs, config={"callbacks": callbacks}):
                if final_output is None:
                    final_output = chunk
                else:
                    final_output += chunk
        else:
            final_output = self.runnable.invoke(inputs, config={"callbacks": callbacks})

        return final_output

    async def aplan(
        self,
        intermediate_steps: list[tuple[AgentAction, str]],
        callbacks: Callbacks = None,
        **kwargs: Any,
    ) -> Union[
        list[AgentAction],
        AgentFinish,
    ]:
        """Async based on past history and current inputs, decide what to do.

        Args:
            intermediate_steps: Steps the LLM has taken to date,
                along with observations.
            callbacks: Callbacks to run.
            **kwargs: User inputs.

        Returns:
            Action specifying what tool to use.
        """
        inputs = {**kwargs, "intermediate_steps": intermediate_steps}
        final_output: Any = None
        if self.stream_runnable:
            # Use streaming to make sure that the underlying LLM is invoked in a
            # streaming
            # fashion to make it possible to get access to the individual LLM tokens
            # when using stream_log with the Agent Executor.
            # Because the response from the plan is not a generator, we need to
            # accumulate the output into final output and return that.
            async for chunk in self.runnable.astream(
                inputs,
                config={"callbacks": callbacks},
            ):
                if final_output is None:
                    final_output = chunk
                else:
                    final_output += chunk
        else:
            final_output = await self.runnable.ainvoke(
                inputs,
                config={"callbacks": callbacks},
            )

        return final_output


@deprecated(
    "0.1.0",
    message=AGENT_DEPRECATION_WARNING,
    removal="1.0",
)
class LLMSingleActionAgent(BaseSingleActionAgent):
    """Base class for single action agents."""

    llm_chain: LLMChain
    """LLMChain to use for agent."""
    output_parser: AgentOutputParser
    """Output parser to use for agent."""
    stop: list[str]
    """List of strings to stop on."""

    @property
    def input_keys(self) -> list[str]:
        """Return the input keys.

        Returns:
            List of input keys.
        """
        return list(set(self.llm_chain.input_keys) - {"intermediate_steps"})

    @override
    def dict(self, **kwargs: Any) -> builtins.dict:
        """Return dictionary representation of agent."""
        _dict = super().dict()
        del _dict["output_parser"]
        return _dict

    def plan(
        self,
        intermediate_steps: list[tuple[AgentAction, str]],
        callbacks: Callbacks = None,
        **kwargs: Any,
    ) -> Union[AgentAction, AgentFinish]:
        """Given input, decided what to do.

        Args:
            intermediate_steps: Steps the LLM has taken to date,
                along with the observations.
            callbacks: Callbacks to run.
            **kwargs: User inputs.

        Returns:
            Action specifying what tool to use.
        """
        output = self.llm_chain.run(
            intermediate_steps=intermediate_steps,
            stop=self.stop,
            callbacks=callbacks,
            **kwargs,
        )
        return self.output_parser.parse(output)

    async def aplan(
        self,
        intermediate_steps: list[tuple[AgentAction, str]],
        callbacks: Callbacks = None,
        **kwargs: Any,
    ) -> Union[AgentAction, AgentFinish]:
        """Async given input, decided what to do.

        Args:
            intermediate_steps: Steps the LLM has taken to date,
                along with observations.
            callbacks: Callbacks to run.
            **kwargs: User inputs.

        Returns:
            Action specifying what tool to use.
        """
        output = await self.llm_chain.arun(
            intermediate_steps=intermediate_steps,
            stop=self.stop,
            callbacks=callbacks,
            **kwargs,
        )
        return self.output_parser.parse(output)

    def tool_run_logging_kwargs(self) -> builtins.dict:
        """Return logging kwargs for tool run."""
        return {
            "llm_prefix": "",
            "observation_prefix": "" if len(self.stop) == 0 else self.stop[0],
        }


@deprecated(
    "0.1.0",
    message=AGENT_DEPRECATION_WARNING,
    removal="1.0",
)
class Agent(BaseSingleActionAgent):
    """Agent that calls the language model and deciding the action.

    This is driven by a LLMChain. The prompt in the LLMChain MUST include
    a variable called "agent_scratchpad" where the agent can put its
    intermediary work.
    """

    llm_chain: LLMChain
    """LLMChain to use for agent."""
    output_parser: AgentOutputParser
    """Output parser to use for agent."""
    allowed_tools: Optional[list[str]] = None
    """Allowed tools for the agent. If None, all tools are allowed."""

    @override
    def dict(self, **kwargs: Any) -> builtins.dict:
        """Return dictionary representation of agent."""
        _dict = super().dict()
        del _dict["output_parser"]
        return _dict

    def get_allowed_tools(self) -> Optional[list[str]]:
        """Get allowed tools."""
        return self.allowed_tools

    @property
    def return_values(self) -> list[str]:
        """Return values of the agent."""
        return ["output"]

    @property
    def _stop(self) -> list[str]:
        return [
            f"\n{self.observation_prefix.rstrip()}",
            f"\n\t{self.observation_prefix.rstrip()}",
        ]

    def _construct_scratchpad(
        self,
        intermediate_steps: list[tuple[AgentAction, str]],
    ) -> Union[str, list[BaseMessage]]:
        """
        构建Agent的"草稿纸" - 让Agent能够记住和延续思考过程

        这是Agent记忆系统的核心，将历史的思考-行动-观察循环
        转换为LLM可以理解的上下文文本。

        scratchpad的作用:
        1. 为LLM提供完整的推理历史
        2. 让Agent能够基于之前的经验做出更好的决策
        3. 避免重复执行相同的错误动作

        格式示例:
        Thought: 我需要搜索相关信息
        Action: search
        Action Input: "Python pandas"
        Observation: 找到了关于pandas的信息...
        Thought: 现在我需要进一步分析...
        """
        thoughts = ""
        for action, observation in intermediate_steps:
            # action.log 包含Agent的完整思考过程 (Thought + Action + Action Input)
            thoughts += action.log
            # 添加观察结果，形成完整的思考-行动-观察循环
            thoughts += f"\n{self.observation_prefix}{observation}\n{self.llm_prefix}"
        return thoughts

    def plan(
        self,
        intermediate_steps: list[tuple[AgentAction, str]],
        callbacks: Callbacks = None,
        **kwargs: Any,
    ) -> Union[AgentAction, AgentFinish]:
        """
        Agent的核心决策方法 - 在ReAct模式下的具体实现

        📍 ReAct模式的plan方法实现路径:
        1. 如果使用传统Agent类 (如ReActDocstoreAgent):
           → 继承Agent基类 → 使用此plan方法
           → 通过LLMChain调用LLM进行推理

        2. 如果使用现代create_react_agent():
           → 返回RunnableAgent → 使用Runnable.invoke()
           → 通过LCEL链式调用: prompt | llm | output_parser

        ReAct的关键特点:
        - Thought: Agent分析当前情况和历史信息
        - Action: Agent决定调用哪个工具
        - Observation: 工具执行后的结果反馈

        Args:
            intermediate_steps: 历史的思考-行动-观察步骤
            callbacks: 回调处理器
            **kwargs: 用户输入 (通常包含"input"字段)

        Returns:
            Union[AgentAction, AgentFinish]: Agent的决策结果
        """
        # 🔧 构建完整输入: 合并用户输入、历史步骤、工具信息等
        full_inputs = self.get_full_inputs(intermediate_steps, **kwargs)

        # 🧠 LLM推理: 调用语言模型生成ReAct格式的响应
        # 输入包含: 工具描述、历史scratchpad、当前问题
        # 期望输出: "Thought: ... Action: ... Action Input: ..." 格式
        full_output = self.llm_chain.predict(callbacks=callbacks, **full_inputs)

        # 📝 输出解析: 将LLM的文本输出解析为结构化的动作
        # ReActOutputParser会识别Action和Action Input，转换为AgentAction
        # 或识别Final Answer，转换为AgentFinish
        return self.output_parser.parse(full_output)

    async def aplan(
        self,
        intermediate_steps: list[tuple[AgentAction, str]],
        callbacks: Callbacks = None,
        **kwargs: Any,
    ) -> Union[AgentAction, AgentFinish]:
        """Async given input, decided what to do.

        Args:
            intermediate_steps: Steps the LLM has taken to date,
                along with observations.
            callbacks: Callbacks to run.
            **kwargs: User inputs.

        Returns:
            Action specifying what tool to use.
        """
        full_inputs = self.get_full_inputs(intermediate_steps, **kwargs)
        full_output = await self.llm_chain.apredict(callbacks=callbacks, **full_inputs)
        return await self.output_parser.aparse(full_output)

    def get_full_inputs(
        self,
        intermediate_steps: list[tuple[AgentAction, str]],
        **kwargs: Any,
    ) -> builtins.dict[str, Any]:
        """Create the full inputs for the LLMChain from intermediate steps.

        Args:
            intermediate_steps: Steps the LLM has taken to date,
                along with observations.
            **kwargs: User inputs.

        Returns:
            Dict[str, Any]: Full inputs for the LLMChain.
        """
        thoughts = self._construct_scratchpad(intermediate_steps)
        new_inputs = {"agent_scratchpad": thoughts, "stop": self._stop}
        return {**kwargs, **new_inputs}

    @property
    def input_keys(self) -> list[str]:
        """Return the input keys.

        :meta private:
        """
        return list(set(self.llm_chain.input_keys) - {"agent_scratchpad"})

    @model_validator(mode="after")
    def validate_prompt(self) -> Self:
        """Validate that prompt matches format.

        Args:
            values: Values to validate.

        Returns:
            Dict: Validated values.

        Raises:
            ValueError: If `agent_scratchpad` is not in prompt.input_variables
             and prompt is not a FewShotPromptTemplate or a PromptTemplate.
        """
        prompt = self.llm_chain.prompt
        if "agent_scratchpad" not in prompt.input_variables:
            logger.warning(
                "`agent_scratchpad` should be a variable in prompt.input_variables."
                " Did not find it, so adding it at the end.",
            )
            prompt.input_variables.append("agent_scratchpad")
            if isinstance(prompt, PromptTemplate):
                prompt.template += "\n{agent_scratchpad}"
            elif isinstance(prompt, FewShotPromptTemplate):
                prompt.suffix += "\n{agent_scratchpad}"
            else:
                msg = f"Got unexpected prompt type {type(prompt)}"
                raise ValueError(msg)
        return self

    @property
    @abstractmethod
    def observation_prefix(self) -> str:
        """Prefix to append the observation with."""

    @property
    @abstractmethod
    def llm_prefix(self) -> str:
        """Prefix to append the LLM call with."""

    @classmethod
    @abstractmethod
    def create_prompt(cls, tools: Sequence[BaseTool]) -> BasePromptTemplate:
        """Create a prompt for this class.

        Args:
            tools: Tools to use.

        Returns:
            BasePromptTemplate: Prompt template.
        """

    @classmethod
    def _validate_tools(cls, tools: Sequence[BaseTool]) -> None:
        """Validate that appropriate tools are passed in.

        Args:
            tools: Tools to use.
        """

    @classmethod
    @abstractmethod
    def _get_default_output_parser(cls, **kwargs: Any) -> AgentOutputParser:
        """Get default output parser for this class."""

    @classmethod
    def from_llm_and_tools(
        cls,
        llm: BaseLanguageModel,
        tools: Sequence[BaseTool],
        callback_manager: Optional[BaseCallbackManager] = None,
        output_parser: Optional[AgentOutputParser] = None,
        **kwargs: Any,
    ) -> Agent:
        """Construct an agent from an LLM and tools.

        Args:
            llm: Language model to use.
            tools: Tools to use.
            callback_manager: Callback manager to use.
            output_parser: Output parser to use.
            kwargs: Additional arguments.

        Returns:
            Agent: Agent object.
        """
        cls._validate_tools(tools)
        llm_chain = LLMChain(
            llm=llm,
            prompt=cls.create_prompt(tools),
            callback_manager=callback_manager,
        )
        tool_names = [tool.name for tool in tools]
        _output_parser = output_parser or cls._get_default_output_parser()
        return cls(
            llm_chain=llm_chain,
            allowed_tools=tool_names,
            output_parser=_output_parser,
            **kwargs,
        )

    def return_stopped_response(
        self,
        early_stopping_method: str,
        intermediate_steps: list[tuple[AgentAction, str]],
        **kwargs: Any,
    ) -> AgentFinish:
        """Return response when agent has been stopped due to max iterations.

        Args:
            early_stopping_method: Method to use for early stopping.
            intermediate_steps: Steps the LLM has taken to date,
                along with observations.
            **kwargs: User inputs.

        Returns:
            AgentFinish: Agent finish object.

        Raises:
            ValueError: If `early_stopping_method` is not in ['force', 'generate'].
        """
        if early_stopping_method == "force":
            # `force` just returns a constant string
            return AgentFinish(
                {"output": "Agent stopped due to iteration limit or time limit."},
                "",
            )
        if early_stopping_method == "generate":
            # Generate does one final forward pass
            thoughts = ""
            for action, observation in intermediate_steps:
                thoughts += action.log
                thoughts += (
                    f"\n{self.observation_prefix}{observation}\n{self.llm_prefix}"
                )
            # Adding to the previous steps, we now tell the LLM to make a final pred
            thoughts += (
                "\n\nI now need to return a final answer based on the previous steps:"
            )
            new_inputs = {"agent_scratchpad": thoughts, "stop": self._stop}
            full_inputs = {**kwargs, **new_inputs}
            full_output = self.llm_chain.predict(**full_inputs)
            # We try to extract a final answer
            parsed_output = self.output_parser.parse(full_output)
            if isinstance(parsed_output, AgentFinish):
                # If we can extract, we send the correct stuff
                return parsed_output
            # If we can extract, but the tool is not the final tool,
            # we just return the full output
            return AgentFinish({"output": full_output}, full_output)
        msg = (
            "early_stopping_method should be one of `force` or `generate`, "
            f"got {early_stopping_method}"
        )
        raise ValueError(msg)

    def tool_run_logging_kwargs(self) -> builtins.dict:
        """Return logging kwargs for tool run."""
        return {
            "llm_prefix": self.llm_prefix,
            "observation_prefix": self.observation_prefix,
        }


class ExceptionTool(BaseTool):
    """
    异常处理工具 - 专门用于处理Agent解析错误的特殊工具

    当Agent输出解析失败时，这个工具会被自动调用，
    将错误信息作为观察结果返回给Agent，让它有机会自我纠正。

    这是Agent错误恢复机制的重要组成部分。
    """

    name: str = "_Exception"
    """工具名称 - 使用下划线前缀标识为系统内部工具"""
    description: str = "Exception tool"
    """工具描述 - 用于错误处理的特殊工具"""

    @override
    def _run(
        self,
        query: str,
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> str:
        """
        同步执行 - 直接返回错误信息

        这个工具的作用是将解析错误信息传递给Agent，
        让Agent能够理解什么地方出错了，并尝试纠正。
        """
        return query

    @override
    async def _arun(
        self,
        query: str,
        run_manager: Optional[AsyncCallbackManagerForToolRun] = None,
    ) -> str:
        """异步执行 - 与同步版本功能相同"""
        return query


NextStepOutput = list[Union[AgentFinish, AgentAction, AgentStep]]
RunnableAgentType = Union[RunnableAgent, RunnableMultiActionAgent]


class AgentExecutor(Chain):
    """
    Agent执行器 - Agent框架的核心控制器

    AgentExecutor是整个Agent系统的指挥中心，负责:
    1. 管理Agent的执行循环 (思考→行动→观察)
    2. 协调Agent与工具之间的交互
    3. 处理错误和异常情况
    4. 控制执行流程 (迭代次数、超时等)

    这是用户与Agent交互的主要接口。
    """

    agent: Union[BaseSingleActionAgent, BaseMultiActionAgent, Runnable]
    """
    要执行的Agent实例

    可以是:
    - BaseSingleActionAgent: 传统的单动作Agent
    - BaseMultiActionAgent: 多动作Agent
    - Runnable: 现代化的可运行Agent (推荐)
    """

    tools: Sequence[BaseTool]
    """
    Agent可以调用的工具集合

    工具是Agent与外部世界交互的桥梁，比如:
    - 搜索引擎、计算器、数据库查询
    - API调用、文件操作等
    """

    return_intermediate_steps: bool = False
    """
    是否返回中间执行步骤

    True: 返回Agent的完整思考轨迹 [(action, observation), ...]
    False: 只返回最终结果

    中间步骤对调试和理解Agent行为很有用
    """

    max_iterations: Optional[int] = 15
    """
    最大迭代次数限制 - 防止Agent陷入无限循环

    每次"思考→行动→观察"算一次迭代
    None表示无限制 (危险，可能导致无限循环)
    """

    max_execution_time: Optional[float] = None
    """
    最大执行时间限制 (秒) - 防止Agent运行时间过长

    None表示无时间限制
    结合max_iterations提供双重保护
    """

    early_stopping_method: str = "force"
    """
    提前停止策略 - 当达到限制时如何处理

    "force": 强制停止，返回标准错误消息
    "generate": 让LLM基于当前信息生成最终答案

    "generate"更智能，但可能消耗额外的LLM调用
    """
    handle_parsing_errors: Union[bool, str, Callable[[OutputParserException], str]] = (
        False
    )
    """
    解析错误处理策略 - 当LLM输出格式不正确时的处理方式

    LLM有时会生成格式不正确的输出，这个参数控制如何处理这种情况:

    False (默认): 直接抛出异常，中断执行
    True: 将错误信息作为观察结果反馈给LLM，让它重试
    字符串: 将指定的错误消息发送给LLM
    函数: 调用自定义函数处理异常，返回值作为观察结果

    推荐设置为True，这样Agent可以从错误中学习并自我纠正。
    """
    trim_intermediate_steps: Union[
        int,
        Callable[[list[tuple[AgentAction, str]]], list[tuple[AgentAction, str]]],
    ] = -1
    """How to trim the intermediate steps before returning them.
    Defaults to -1, which means no trimming.
    """

    @classmethod
    def from_agent_and_tools(
        cls,
        agent: Union[BaseSingleActionAgent, BaseMultiActionAgent, Runnable],
        tools: Sequence[BaseTool],
        callbacks: Callbacks = None,
        **kwargs: Any,
    ) -> AgentExecutor:
        """Create from agent and tools.

        Args:
            agent: Agent to use.
            tools: Tools to use.
            callbacks: Callbacks to use.
            kwargs: Additional arguments.

        Returns:
            AgentExecutor: Agent executor object.
        """
        return cls(
            agent=agent,
            tools=tools,
            callbacks=callbacks,
            **kwargs,
        )

    @model_validator(mode="after")
    def validate_tools(self) -> Self:
        """Validate that tools are compatible with agent.

        Args:
            values: Values to validate.

        Returns:
            Dict: Validated values.

        Raises:
            ValueError: If allowed tools are different than provided tools.
        """
        agent = self.agent
        tools = self.tools
        allowed_tools = agent.get_allowed_tools()  # type: ignore[union-attr]
        if allowed_tools is not None and set(allowed_tools) != {
            tool.name for tool in tools
        }:
            msg = (
                f"Allowed tools ({allowed_tools}) different than "
                f"provided tools ({[tool.name for tool in tools]})"
            )
            raise ValueError(msg)
        return self

    @model_validator(mode="before")
    @classmethod
    def validate_runnable_agent(cls, values: dict) -> Any:
        """
        🔄 Runnable到Agent的自动转换器 - 现代Agent的创建入口

        💡 这个方法解决了runnable的来源问题！

        🎯 工作流程:
        1. 用户通过AgentExecutor(agent=runnable_chain)传入LCEL链
        2. 这个验证器自动检测到agent是Runnable类型
        3. 将原始runnable包装成RunnableAgent对象
        4. RunnableAgent.runnable就指向用户传入的LCEL链

        📝 典型使用场景:
        ```python
        # 用户创建LCEL链
        agent_chain = prompt | llm | output_parser

        # 传给AgentExecutor
        executor = AgentExecutor(agent=agent_chain, tools=tools)

        # 这个方法自动转换:
        # agent_chain → RunnableAgent(runnable=agent_chain)
        ```

        🔍 为什么需要这个转换？
        - 保持向后兼容：支持直接传入Runnable
        - 统一接口：所有Agent都实现相同的plan()方法
        - 功能增强：添加流式处理、错误处理等能力
        """
        agent = values.get("agent")
        if agent and isinstance(agent, Runnable):
            # 🔍 检测输出类型，判断是单动作还是多动作Agent
            try:
                output_type = agent.OutputType
            except Exception as _:
                multi_action = False
            else:
                multi_action = output_type == Union[list[AgentAction], AgentFinish]

            stream_runnable = values.pop("stream_runnable", True)
            if multi_action:
                # 🎭 多动作Agent：一次可以执行多个工具
                values["agent"] = RunnableMultiActionAgent(
                    runnable=agent,  # 🔥 原始Runnable被保存在这里!
                    stream_runnable=stream_runnable,
                )
            else:
                # 🎯 单动作Agent：一次只执行一个工具 (常见情况)
                values["agent"] = RunnableAgent(
                    runnable=agent,  # 🔥 原始Runnable被保存在这里!
                    stream_runnable=stream_runnable,
                )
        return values

    @property
    def _action_agent(self) -> Union[BaseSingleActionAgent, BaseMultiActionAgent]:
        """Type cast self.agent.

        If the `agent` attribute is a Runnable, it will be converted one of
        RunnableAgentType in the validate_runnable_agent root_validator.

        To support instantiating with a Runnable, here we explicitly cast the type
        to reflect the changes made in the root_validator.
        """
        if isinstance(self.agent, Runnable):
            return cast("RunnableAgentType", self.agent)
        return self.agent

    @override
    def save(self, file_path: Union[Path, str]) -> None:
        """Raise error - saving not supported for Agent Executors.

        Args:
            file_path: Path to save to.

        Raises:
            ValueError: Saving not supported for agent executors.
        """
        msg = (
            "Saving not supported for agent executors. "
            "If you are trying to save the agent, please use the "
            "`.save_agent(...)`"
        )
        raise ValueError(msg)

    def save_agent(self, file_path: Union[Path, str]) -> None:
        """Save the underlying agent.

        Args:
            file_path: Path to save to.
        """
        return self._action_agent.save(file_path)

    def iter(
        self,
        inputs: Any,
        callbacks: Callbacks = None,
        *,
        include_run_info: bool = False,
        async_: bool = False,  # noqa: ARG002 arg kept for backwards compat, but ignored
    ) -> AgentExecutorIterator:
        """Enables iteration over steps taken to reach final output.

        Args:
            inputs: Inputs to the agent.
            callbacks: Callbacks to run.
            include_run_info: Whether to include run info.
            async_: Whether to run async. (Ignored)

        Returns:
            AgentExecutorIterator: Agent executor iterator object.
        """
        return AgentExecutorIterator(
            self,
            inputs,
            callbacks,
            tags=self.tags,
            include_run_info=include_run_info,
        )

    @property
    def input_keys(self) -> list[str]:
        """Return the input keys.

        :meta private:
        """
        return self._action_agent.input_keys

    @property
    def output_keys(self) -> list[str]:
        """Return the singular output key.

        :meta private:
        """
        if self.return_intermediate_steps:
            return [*self._action_agent.return_values, "intermediate_steps"]
        return self._action_agent.return_values

    def lookup_tool(self, name: str) -> BaseTool:
        """Lookup tool by name.

        Args:
            name: Name of tool.

        Returns:
            BaseTool: Tool object.
        """
        return {tool.name: tool for tool in self.tools}[name]

    def _should_continue(self, iterations: int, time_elapsed: float) -> bool:
        """
        判断Agent是否应该继续执行 - 检查终止条件

        这是Agent执行控制的关键方法，防止无限循环和超时：
        1. 检查迭代次数是否超过限制
        2. 检查执行时间是否超过限制

        任何一个条件达到都会停止执行，保护系统资源。
        """
        # 检查迭代次数限制
        if self.max_iterations is not None and iterations >= self.max_iterations:
            return False
        # 检查执行时间限制
        return self.max_execution_time is None or time_elapsed < self.max_execution_time

    def _return(
        self,
        output: AgentFinish,
        intermediate_steps: list,
        run_manager: Optional[CallbackManagerForChainRun] = None,
    ) -> dict[str, Any]:
        if run_manager:
            run_manager.on_agent_finish(output, color="green", verbose=self.verbose)
        final_output = output.return_values
        if self.return_intermediate_steps:
            final_output["intermediate_steps"] = intermediate_steps
        return final_output

    async def _areturn(
        self,
        output: AgentFinish,
        intermediate_steps: list,
        run_manager: Optional[AsyncCallbackManagerForChainRun] = None,
    ) -> dict[str, Any]:
        if run_manager:
            await run_manager.on_agent_finish(
                output,
                color="green",
                verbose=self.verbose,
            )
        final_output = output.return_values
        if self.return_intermediate_steps:
            final_output["intermediate_steps"] = intermediate_steps
        return final_output

    def _consume_next_step(
        self,
        values: NextStepOutput,
    ) -> Union[AgentFinish, list[tuple[AgentAction, str]]]:
        if isinstance(values[-1], AgentFinish):
            if len(values) != 1:
                msg = "Expected a single AgentFinish output, but got multiple values."
                raise ValueError(msg)
            return values[-1]
        return [(a.action, a.observation) for a in values if isinstance(a, AgentStep)]

    def _take_next_step(
        self,
        name_to_tool_map: dict[str, BaseTool],
        color_mapping: dict[str, str],
        inputs: dict[str, str],
        intermediate_steps: list[tuple[AgentAction, str]],
        run_manager: Optional[CallbackManagerForChainRun] = None,
    ) -> Union[AgentFinish, list[tuple[AgentAction, str]]]:
        return self._consume_next_step(
            list(
                self._iter_next_step(
                    name_to_tool_map,
                    color_mapping,
                    inputs,
                    intermediate_steps,
                    run_manager,
                ),
            ),
        )

    def _iter_next_step(
        self,
        name_to_tool_map: dict[str, BaseTool],
        color_mapping: dict[str, str],
        inputs: dict[str, str],
        intermediate_steps: list[tuple[AgentAction, str]],
        run_manager: Optional[CallbackManagerForChainRun] = None,
    ) -> Iterator[Union[AgentFinish, AgentAction, AgentStep]]:
        """
        执行单步思考-行动-观察循环 - Agent执行的核心逻辑

        这是Agent框架的心脏，实现了经典的ReAct循环:
        1. Thought (思考): Agent分析当前状况
        2. Action (行动): Agent决定使用什么工具
        3. Observation (观察): 工具执行后的结果反馈

        参数说明:
        - name_to_tool_map: 工具名称到工具对象的映射，用于快速查找
        - color_mapping: 工具名称到颜色的映射，用于日志显示
        - inputs: 用户的原始输入
        - intermediate_steps: 历史执行步骤
        - run_manager: 回调管理器，用于日志和监控

        可以重写此方法来自定义Agent的行为逻辑
        """
        try:
            # 准备中间步骤：可能需要修剪历史记录以控制长度
            intermediate_steps = self._prepare_intermediate_steps(intermediate_steps)

            # 🧠 THOUGHT阶段: 调用Agent的大脑进行思考和决策
            # 🎯 关键时刻: intermediate_steps在这里传递给Agent!
            """
            💡 这就是intermediate_steps发挥作用的核心位置！

            传递给plan()的参数详解:
            📚 intermediate_steps: [(AgentAction1, observation1), (AgentAction2, observation2), ...]
            👀 作用: Agent通过这个参数"看到"完整的执行历史

            Agent内部处理过程:
            1. 📖 读取: plan()方法接收intermediate_steps
            2. 🔄 转换: 通过scratchpad格式化函数转为文本
            3. 🧠 思考: LLM基于历史+新输入进行推理
            4. 📤 输出: 返回AgentAction(下一步要做什么)或AgentFinish(完成)

            数据流: intermediate_steps → scratchpad → prompt → LLM → decision
            """
            output = self._action_agent.plan(
                intermediate_steps,  # 🔥 Agent的完整记忆传递到这里
                callbacks=run_manager.get_child() if run_manager else None,
                **inputs,
            )
        except OutputParserException as e:
            # 🚨 异常处理机制 - 当LLM输出格式不正确时的智能恢复
            """
            LLM有时会输出格式错误的内容，比如:
            - 没有按照 "Action: tool_name" 格式输出
            - 输出了无效的JSON
            - 遗漏了必要的字段

            解决方案: 将解析错误转换为一个特殊的AgentAction，让Agent重新尝试
            """

            # 🔧 错误处理策略判断
            if isinstance(self.handle_parsing_errors, bool):
                raise_error = not self.handle_parsing_errors
            else:
                raise_error = False
            if raise_error:
                msg = (
                    "An output parsing error occurred. "
                    "In order to pass this error back to the agent and have it try "
                    "again, pass `handle_parsing_errors=True` to the AgentExecutor. "
                    f"This is the error: {e!s}"
                )
                raise ValueError(msg) from e

            # 📝 构建错误信息
            text = str(e)
            if isinstance(self.handle_parsing_errors, bool):
                if e.send_to_llm:
                    observation = str(e.observation)
                    text = str(e.llm_output)
                else:
                    observation = "Invalid or incomplete response"
            elif isinstance(self.handle_parsing_errors, str):
                observation = self.handle_parsing_errors
            elif callable(self.handle_parsing_errors):
                observation = self.handle_parsing_errors(e)
            else:
                msg = "Got unexpected type of `handle_parsing_errors`"  # type: ignore[unreachable]
                raise ValueError(msg) from e  # noqa: TRY004

            # 🎭 关键时刻: 创建特殊的"异常处理"AgentAction
            output = AgentAction("_Exception", observation, text)
            """
            🔥 这一行的作用解析:

            AgentAction("_Exception", observation, text) 创建了一个特殊的动作:

            📋 参数含义:
            - tool="_Exception": 特殊的工具名，表示这是一个异常处理动作
            - tool_input=observation: 错误信息作为输入
            - log=text: 完整的错误描述

            🎯 目的:
            1. 不中断Agent执行流程
            2. 将错误信息传递给ExceptionTool处理
            3. 让Agent在下一轮循环中看到错误信息，重新思考
            4. 实现"从错误中学习"的机制

            🔄 后续流程:
            → ExceptionTool.run(observation)
            → 生成友好的错误提示
            → 添加到intermediate_steps作为历史
            → Agent在下次plan()时看到这个错误，避免重复
            """
            if run_manager:
                run_manager.on_agent_action(output, color="green")
            tool_run_kwargs = self._action_agent.tool_run_logging_kwargs()
            observation = ExceptionTool().run(
                output.tool_input,
                verbose=self.verbose,
                color=None,
                callbacks=run_manager.get_child() if run_manager else None,
                **tool_run_kwargs,
            )
            yield AgentStep(action=output, observation=observation)
            return

        # 检查Agent是否决定完成任务
        if isinstance(output, AgentFinish):
            # 🏁 任务完成！Agent认为已经得到了最终答案
            yield output
            return

        # 🔧 ACTION阶段: Agent决定执行一个或多个工具调用
        actions: list[AgentAction]
        # 标准化为列表格式 (支持单动作和多动作Agent)
        actions = [output] if isinstance(output, AgentAction) else output

        # 首先yield所有的actions (用于日志记录)
        for agent_action in actions:
            yield agent_action

        # 然后执行每个action并获取observation
        for agent_action in actions:
            # 🔍 OBSERVATION阶段: 执行工具并获取结果
            yield self._perform_agent_action(
                name_to_tool_map,
                color_mapping,
                agent_action,
                run_manager,
            )

    def _perform_agent_action(
        self,
        name_to_tool_map: dict[str, BaseTool],
        color_mapping: dict[str, str],
        agent_action: AgentAction,
        run_manager: Optional[CallbackManagerForChainRun] = None,
    ) -> AgentStep:
        """
        执行单个Agent动作 - 调用工具并获取观察结果

        这个方法实现了Action→Observation的转换:
        1. 根据AgentAction中的工具名称查找对应工具
        2. 使用指定的输入调用工具
        3. 获取工具执行结果作为观察 (Observation)
        4. 处理工具不存在的情况

        返回AgentStep包含原始动作和观察结果
        """
        # 记录Agent动作到回调系统 (用于日志和监控)
        if run_manager:
            run_manager.on_agent_action(agent_action, color="green")

        # 查找并执行指定的工具
        if agent_action.tool in name_to_tool_map:
            # ✅ 工具存在 - 正常执行流程
            tool = name_to_tool_map[agent_action.tool]
            return_direct = tool.return_direct  # 工具是否直接返回结果
            color = color_mapping[agent_action.tool]  # 日志显示颜色
            tool_run_kwargs = self._action_agent.tool_run_logging_kwargs()

            if return_direct:
                # 直接返回工具：不需要LLM前缀，直接返回结果给用户
                tool_run_kwargs["llm_prefix"] = ""

            # 🔧 执行工具调用，获取观察结果
            observation = tool.run(
                agent_action.tool_input,  # 工具输入参数
                verbose=self.verbose,     # 是否显示详细日志
                color=color,              # 日志颜色
                callbacks=run_manager.get_child() if run_manager else None,
                **tool_run_kwargs,
            )
        else:
            # ❌ 工具不存在 - 错误处理流程
            # 使用InvalidTool来告知Agent所请求的工具不可用
            tool_run_kwargs = self._action_agent.tool_run_logging_kwargs()
            observation = InvalidTool().run(
                {
                    "requested_tool_name": agent_action.tool,           # 请求的工具名
                    "available_tool_names": list(name_to_tool_map.keys()),  # 可用工具列表
                },
                verbose=self.verbose,
                color=None,  # 错误情况使用默认颜色
                callbacks=run_manager.get_child() if run_manager else None,
                **tool_run_kwargs,
            )

        # 返回完整的执行步骤 (动作 + 观察结果)
        return AgentStep(action=agent_action, observation=observation)

    async def _atake_next_step(
        self,
        name_to_tool_map: dict[str, BaseTool],
        color_mapping: dict[str, str],
        inputs: dict[str, str],
        intermediate_steps: list[tuple[AgentAction, str]],
        run_manager: Optional[AsyncCallbackManagerForChainRun] = None,
    ) -> Union[AgentFinish, list[tuple[AgentAction, str]]]:
        return self._consume_next_step(
            [
                a
                async for a in self._aiter_next_step(
                    name_to_tool_map,
                    color_mapping,
                    inputs,
                    intermediate_steps,
                    run_manager,
                )
            ],
        )

    async def _aiter_next_step(
        self,
        name_to_tool_map: dict[str, BaseTool],
        color_mapping: dict[str, str],
        inputs: dict[str, str],
        intermediate_steps: list[tuple[AgentAction, str]],
        run_manager: Optional[AsyncCallbackManagerForChainRun] = None,
    ) -> AsyncIterator[Union[AgentFinish, AgentAction, AgentStep]]:
        """Take a single step in the thought-action-observation loop.

        Override this to take control of how the agent makes and acts on choices.
        """
        try:
            intermediate_steps = self._prepare_intermediate_steps(intermediate_steps)

            # Call the LLM to see what to do.
            output = await self._action_agent.aplan(
                intermediate_steps,
                callbacks=run_manager.get_child() if run_manager else None,
                **inputs,
            )
        except OutputParserException as e:
            if isinstance(self.handle_parsing_errors, bool):
                raise_error = not self.handle_parsing_errors
            else:
                raise_error = False
            if raise_error:
                msg = (
                    "An output parsing error occurred. "
                    "In order to pass this error back to the agent and have it try "
                    "again, pass `handle_parsing_errors=True` to the AgentExecutor. "
                    f"This is the error: {e!s}"
                )
                raise ValueError(msg) from e
            text = str(e)
            if isinstance(self.handle_parsing_errors, bool):
                if e.send_to_llm:
                    observation = str(e.observation)
                    text = str(e.llm_output)
                else:
                    observation = "Invalid or incomplete response"
            elif isinstance(self.handle_parsing_errors, str):
                observation = self.handle_parsing_errors
            elif callable(self.handle_parsing_errors):
                observation = self.handle_parsing_errors(e)
            else:
                msg = "Got unexpected type of `handle_parsing_errors`"  # type: ignore[unreachable]
                raise ValueError(msg) from e  # noqa: TRY004
            output = AgentAction("_Exception", observation, text)
            tool_run_kwargs = self._action_agent.tool_run_logging_kwargs()
            observation = await ExceptionTool().arun(
                output.tool_input,
                verbose=self.verbose,
                color=None,
                callbacks=run_manager.get_child() if run_manager else None,
                **tool_run_kwargs,
            )
            yield AgentStep(action=output, observation=observation)
            return

        # If the tool chosen is the finishing tool, then we end and return.
        if isinstance(output, AgentFinish):
            yield output
            return

        actions: list[AgentAction]
        actions = [output] if isinstance(output, AgentAction) else output
        for agent_action in actions:
            yield agent_action

        # Use asyncio.gather to run multiple tool.arun() calls concurrently
        result = await asyncio.gather(
            *[
                self._aperform_agent_action(
                    name_to_tool_map,
                    color_mapping,
                    agent_action,
                    run_manager,
                )
                for agent_action in actions
            ],
        )

        # TODO: This could yield each result as it becomes available
        for chunk in result:
            yield chunk

    async def _aperform_agent_action(
        self,
        name_to_tool_map: dict[str, BaseTool],
        color_mapping: dict[str, str],
        agent_action: AgentAction,
        run_manager: Optional[AsyncCallbackManagerForChainRun] = None,
    ) -> AgentStep:
        if run_manager:
            await run_manager.on_agent_action(
                agent_action,
                verbose=self.verbose,
                color="green",
            )
        # Otherwise we lookup the tool
        if agent_action.tool in name_to_tool_map:
            tool = name_to_tool_map[agent_action.tool]
            return_direct = tool.return_direct
            color = color_mapping[agent_action.tool]
            tool_run_kwargs = self._action_agent.tool_run_logging_kwargs()
            if return_direct:
                tool_run_kwargs["llm_prefix"] = ""
            # We then call the tool on the tool input to get an observation
            observation = await tool.arun(
                agent_action.tool_input,
                verbose=self.verbose,
                color=color,
                callbacks=run_manager.get_child() if run_manager else None,
                **tool_run_kwargs,
            )
        else:
            tool_run_kwargs = self._action_agent.tool_run_logging_kwargs()
            observation = await InvalidTool().arun(
                {
                    "requested_tool_name": agent_action.tool,
                    "available_tool_names": list(name_to_tool_map.keys()),
                },
                verbose=self.verbose,
                color=None,
                callbacks=run_manager.get_child() if run_manager else None,
                **tool_run_kwargs,
            )
        return AgentStep(action=agent_action, observation=observation)

    def _call(
        self,
        inputs: dict[str, str],
        run_manager: Optional[CallbackManagerForChainRun] = None,
    ) -> dict[str, Any]:
        """
        Agent执行的主入口 - 运行完整的Agent任务流程

        这是AgentExecutor的核心方法，实现完整的Agent执行流程:
        1. 初始化工具映射和日志配置
        2. 进入主循环：重复执行思考-行动-观察
        3. 监控执行状态：迭代次数、执行时间
        4. 处理终止条件：成功完成或达到限制
        """
        # 🔧 初始化阶段：准备执行环境

        # 构建工具名称到工具对象的快速查找映射
        name_to_tool_map = {tool.name: tool for tool in self.tools}

        # 为每个工具分配颜色，用于日志显示的可视化区分
        color_mapping = get_color_mapping(
            [tool.name for tool in self.tools],
            excluded_colors=["green", "red"],  # 预留给系统消息的颜色
        )

        # 🚀 初始化执行状态
        intermediate_steps: list[tuple[AgentAction, str]] = []  # 📚 Agent的完整执行历史
        """
        🎯 intermediate_steps的生命周期追踪:

        1. 📍 起始: 在AgentExecutor._call()中初始化为空列表 []
        2. 🔄 增长: 每次ReAct循环后，通过extend()添加新的(AgentAction, observation)
        3. 📤 传递: 作为参数传给plan()方法，让Agent了解完整历史
        4. 🔄 反馈: plan()基于历史做出新决策，产生新的AgentAction
        5. 🔧 执行: 新Action被执行，产生新observation
        6. 📝 记录: 新的(AgentAction, observation)被添加到intermediate_steps
        7. 🔁 循环: 重复步骤3-6，直到AgentFinish或达到限制

        数据流向:
        AgentExecutor._call()
        → intermediate_steps = []
        → _take_next_step(intermediate_steps)
        → plan(intermediate_steps) [Agent看到历史，做决策]
        → _perform_agent_action() [执行新Action]
        → AgentStep(action, observation)
        → intermediate_steps.extend([AgentStep]) [记录新历史]
        → 循环继续...

        这就是Agent"记忆"的本质：每次决策都基于完整的执行历史！
        """
        iterations = 0      # 迭代计数器
        time_elapsed = 0.0  # 已用时间
        start_time = time.time()  # 开始时间戳

        # 🔄 主执行循环：重复执行直到完成或达到限制
        while self._should_continue(iterations, time_elapsed):
            # 🎯 执行单次思考-行动-观察循环
            next_step_output = self._take_next_step(
                name_to_tool_map,
                color_mapping,
                inputs,
                intermediate_steps,
                run_manager=run_manager,
            )

            # 检查Agent是否认为任务已完成
            if isinstance(next_step_output, AgentFinish):
                # 🏁 任务完成！返回最终结果
                return self._return(
                    next_step_output,
                    intermediate_steps,
                    run_manager=run_manager,
                )

            # 📝 关键时刻: 将新的执行结果添加到Agent的记忆中
            # next_step_output = [AgentStep(action=AgentAction, observation="tool结果")]
            intermediate_steps.extend(next_step_output)
            """
            💡 这一行代码是Agent学习的核心！

            添加的内容:
            - AgentAction: 包含Agent的思考过程(action.log)、工具名称、输入参数
            - observation: 工具执行的真实结果

            作用:
            1. 🧠 让Agent在下次plan()时能看到完整历史
            2. 🚫 避免重复相同的错误决策
            3. ✅ 基于之前的观察做出更明智的选择
            4. 📈 实现渐进式问题解决

            格式: [(action1, obs1), (action2, obs2), ...]
            → 转换为scratchpad: "Thought:... Action:... Observation:... Thought:..."
            """

            # 检查是否有工具需要直接返回结果 (跳过进一步处理)
            if len(next_step_output) == 1:
                next_step_action = next_step_output[0]
                tool_return = self._get_tool_return(next_step_action)
                if tool_return is not None:
                    # 工具直接返回，无需继续循环
                    return self._return(
                        tool_return,
                        intermediate_steps,
                        run_manager=run_manager,
                    )

            # 📊 更新执行统计信息
            iterations += 1
            time_elapsed = time.time() - start_time
        # ⏰ 达到执行限制：需要提前终止
        # 根据配置的策略生成停止响应
        output = self._action_agent.return_stopped_response(
            self.early_stopping_method,  # "force" 或 "generate"
            intermediate_steps,
            **inputs,
        )
        return self._return(output, intermediate_steps, run_manager=run_manager)

    async def _acall(
        self,
        inputs: dict[str, str],
        run_manager: Optional[AsyncCallbackManagerForChainRun] = None,
    ) -> dict[str, str]:
        """Async run text through and get agent response."""
        # Construct a mapping of tool name to tool for easy lookup
        name_to_tool_map = {tool.name: tool for tool in self.tools}
        # We construct a mapping from each tool to a color, used for logging.
        color_mapping = get_color_mapping(
            [tool.name for tool in self.tools],
            excluded_colors=["green"],
        )
        # 🎯 异步执行版本的intermediate_steps初始化
        intermediate_steps: list[tuple[AgentAction, str]] = []
        """
        📍 这是AgentExecutor._acall()方法中的初始化点

        与同步版本(_call)完全相同的生命周期:
        1. 初始化为空列表 []
        2. 在异步循环中通过_atake_next_step()逐步填充
        3. 每次循环都传递给Agent的aplan()方法
        4. Agent基于历史做出新的决策
        5. 执行结果被添加回intermediate_steps

        🔄 异步执行的优势:
        - 支持大量并发Agent实例
        - 不阻塞事件循环
        - 更好的I/O性能(网络调用、数据库等)
        """
        # Let's start tracking the number of iterations and time elapsed
        iterations = 0
        time_elapsed = 0.0
        start_time = time.time()
        # We now enter the agent loop (until it returns something).
        try:
            async with asyncio_timeout(self.max_execution_time):
                while self._should_continue(iterations, time_elapsed):
                    next_step_output = await self._atake_next_step(
                        name_to_tool_map,
                        color_mapping,
                        inputs,
                        intermediate_steps,
                        run_manager=run_manager,
                    )
                    if isinstance(next_step_output, AgentFinish):
                        return await self._areturn(
                            next_step_output,
                            intermediate_steps,
                            run_manager=run_manager,
                        )

                    intermediate_steps.extend(next_step_output)
                    if len(next_step_output) == 1:
                        next_step_action = next_step_output[0]
                        # See if tool should return directly
                        tool_return = self._get_tool_return(next_step_action)
                        if tool_return is not None:
                            return await self._areturn(
                                tool_return,
                                intermediate_steps,
                                run_manager=run_manager,
                            )

                    iterations += 1
                    time_elapsed = time.time() - start_time
                output = self._action_agent.return_stopped_response(
                    self.early_stopping_method,
                    intermediate_steps,
                    **inputs,
                )
                return await self._areturn(
                    output,
                    intermediate_steps,
                    run_manager=run_manager,
                )
        except (TimeoutError, asyncio.TimeoutError):
            # stop early when interrupted by the async timeout
            output = self._action_agent.return_stopped_response(
                self.early_stopping_method,
                intermediate_steps,
                **inputs,
            )
            return await self._areturn(
                output,
                intermediate_steps,
                run_manager=run_manager,
            )

    def _get_tool_return(
        self,
        next_step_output: tuple[AgentAction, str],
    ) -> Optional[AgentFinish]:
        """Check if the tool is a returning tool."""
        agent_action, observation = next_step_output
        name_to_tool_map = {tool.name: tool for tool in self.tools}
        return_value_key = "output"
        if len(self._action_agent.return_values) > 0:
            return_value_key = self._action_agent.return_values[0]
        # Invalid tools won't be in the map, so we return False.
        if (
            agent_action.tool in name_to_tool_map
            and name_to_tool_map[agent_action.tool].return_direct
        ):
            return AgentFinish(
                {return_value_key: observation},
                "",
            )
        return None

    def _prepare_intermediate_steps(
        self,
        intermediate_steps: list[tuple[AgentAction, str]],
    ) -> list[tuple[AgentAction, str]]:
        """
        准备中间步骤 - 智能管理Agent的记忆长度

        随着Agent执行时间增长，历史步骤会越来越多，可能导致:
        1. 上下文长度超过LLM限制
        2. 处理速度变慢
        3. 成本增加

        这个方法提供了灵活的历史管理策略:
        - 数字: 只保留最近N步
        - 函数: 自定义筛选逻辑
        - -1: 保留所有历史 (默认)
        """
        if (
            isinstance(self.trim_intermediate_steps, int)
            and self.trim_intermediate_steps > 0
        ):
            # 只保留最近的N个步骤，丢弃更早的历史
            return intermediate_steps[-self.trim_intermediate_steps :]
        if callable(self.trim_intermediate_steps):
            # 使用自定义函数处理历史步骤 (例如智能压缩、关键步骤提取)
            return self.trim_intermediate_steps(intermediate_steps)
        # 保留所有历史步骤
        return intermediate_steps

    @override
    def stream(
        self,
        input: Union[dict[str, Any], Any],
        config: Optional[RunnableConfig] = None,
        **kwargs: Any,
    ) -> Iterator[AddableDict]:
        """Enables streaming over steps taken to reach final output.

        Args:
            input: Input to the agent.
            config: Config to use.
            kwargs: Additional arguments.

        Yields:
            AddableDict: Addable dictionary.
        """
        config = ensure_config(config)
        iterator = AgentExecutorIterator(
            self,
            input,
            config.get("callbacks"),
            tags=config.get("tags"),
            metadata=config.get("metadata"),
            run_name=config.get("run_name"),
            run_id=config.get("run_id"),
            yield_actions=True,
            **kwargs,
        )
        yield from iterator

    @override
    async def astream(
        self,
        input: Union[dict[str, Any], Any],
        config: Optional[RunnableConfig] = None,
        **kwargs: Any,
    ) -> AsyncIterator[AddableDict]:
        """Async enables streaming over steps taken to reach final output.

        Args:
            input: Input to the agent.
            config: Config to use.
            kwargs: Additional arguments.

        Yields:
            AddableDict: Addable dictionary.
        """

        config = ensure_config(config)
        iterator = AgentExecutorIterator(
            self,
            input,
            config.get("callbacks"),
            tags=config.get("tags"),
            metadata=config.get("metadata"),
            run_name=config.get("run_name"),
            run_id=config.get("run_id"),
            yield_actions=True,
            **kwargs,
        )
        async for step in iterator:
            yield step
