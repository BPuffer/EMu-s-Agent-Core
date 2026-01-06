"""
core/agent.py

实现了一个Agent，拥有静态的提示词、模型和工具调用，
可以自动解算函数调用，支持传入不同提示词
"""
from abc import ABC

from openai import AsyncOpenAI

from config import Config
from src.core.context import Context
from src.core.tools import ToolManager, FunctionTool

from loguru import logger


class Agent:
    """
    一个智能体受到AgentManager的管理。Agent包含了智能体system(新api有个dev了，用用。), tc等元信息, 但不包含上下文等。
    """
    name: str = None
    system: str = None
    model: str = None
    tools: list[FunctionTool] = []
    semaphore: int = 99999  # 无限并发
    # 并发量不在此控制，在TaskDispatcher中控制

    def __init__(self):
        self.api = AsyncOpenAI(api_key=Config.openai_api_key, base_url=Config.openai_base_url)
        # 这里暂时不做流式输出
        self.tool_manager = ToolManager()
        for tool in self.tools:
            self.tool_manager.register(tool)
            tool.agent = self  # 循环引用，后面删的时候要一起删
        logger.info(f"Agent '{self.name}' initialized with {len(self.tools)} tools: {[tool.name for tool in self.tools]}")

    def __hash__(self):
        return hash(id(self))

    def __del__(self):
        for tool in self.tools:
            del tool
        del self

    async def call(self, prompt: str | Context, _total="") -> str:
        logger.info(f"Agent '{self.name}' received prompt: {str(prompt)}")
        if isinstance(prompt, str):
            messages = Context(self.system)
            messages.append_user(prompt)
        elif isinstance(prompt, Context):
            messages = prompt
        else:
            raise ValueError("不预期的call参数类型，应为str(单次/初始对话)或Context(继续对话)")
        total_reply = _total
        logger.debug(f"Agent '{self.name}' sending {len(messages.build())} messages to {self.model}")
        try:
            response = await self.api.chat.completions.create(
                model=self.model,
                messages=messages.build(),
                tools=self.tool_manager.build(),
                tool_choice="auto",
            )
        except Exception as e:
            logger.error(f"Agent '{self.name}' Requesting error: {e}")
            return prompt + f"{e}"
        if not response.choices:
            if hasattr(response, "error"):
                logger.error(f"Agent '{self.name}' API error: {response.error}")
                logger.debug(f"===== payload =====")
                logger.debug(f"model: {self.model}")
                logger.debug(f"messages: {messages.build()}")
                logger.debug(f"tools: {self.tool_manager.build()}")
                return prompt + f"{response.error}"
            else:
                logger.error(f"Agent '{self.name}' unexpected response: {response}")
                return prompt + f"{response}"
        else:
            logger.debug(f"Agent '{self.name}' got {len(response.choices)} choices")

        choice = response.choices[0]  # 提取选择
        logger.info(f"Agent '{self.name}' got response with finish_reason: {choice.finish_reason}")
        total_reply += (choice.message.content or "").strip()  # 返回文本添加最新回复
        messages.append_ai(choice.message, choice.finish_reason)  # 上下文添加一下最新回复
        if choice.finish_reason == "tool_calls":
            logger.info(f"Agent '{self.name}' got {len(choice.message.tool_calls) if hasattr(choice.message, 'tool_calls') else 0} tool calls")
        if tc_reply := messages.solve(self.tool_manager):
            logger.debug(f"Agent '{self.name}' solved tool calls, continuing conversation")
            total_reply += tc_reply
            return await self.call(messages, total_reply)
        logger.info(f"Agent '{self.name}' conversation completed, total reply: {len(total_reply)} chars")
        return total_reply


class ContextedAgent(ABC, Agent):
    semaphore = 1  # 要控制上下文的嘛
    def __init__(self):
        super().__init__()
        self.messages = Context(self.system)

    async def call(self, prompt: str | Context, _total=""):
        if isinstance(prompt, str):
            self.messages.append_user(prompt)
            messages = self.messages
        elif isinstance(prompt, Context):
            messages = prompt
        else:
            raise ValueError("不预期的call参数类型，应为str(单次/初始对话)或Context(继续对话)")
        return await super().call(messages, _total)

