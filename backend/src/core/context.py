"""
core/context.py

实现了一个Context类，用于自动管理上下文，其必要性在于：
1. pydantic化，避免直接操作dict
2. 提供接口保护和状态机检查
3. 接入上下文函数求解，进一步保护复杂的函数调用机制

"""


import json
from typing import Literal, List, TYPE_CHECKING, TypeVar

from src.utils import dict_to_equal_comma_string, Prompt

from loguru import logger

FinishReason = Literal["stop", "length", "tool_calls", "content_filter", "function_call"]
T = TypeVar("T", str, "Context")

from openai.types.chat import (
    ChatCompletionMessage as CCAiMsg
)
from src.models import (
    ChatCompletionSystemMessage as CCSysMsg,
    newChatCompletionSystemMessage as newCCSysMsg,
    ChatCompletionUserMessage as CCUserMsg,
    newChatCompletionUserMessage as newCCUserMsg,
    ChatCompletionToolMessage as CCToolMsg,
    newChatCompletionToolMessage as newCCToolMsg,
    ROLE_USER, ROLE_ASSISTANT, ROLE_TOOL, ROLE_SYSTEM
)
MsgUnion = CCSysMsg | CCUserMsg | CCToolMsg | CCAiMsg

if TYPE_CHECKING:
    from src.core.tools import ToolManager


class Context:
    """
    上下文类，用于存储上下文信息。

    上下文状态机（时间顺序）
    system --> user <-> ai <-> tool
    (这个能写成一行真是太有美感了)
    """
    def __init__(self, system: str):
        self._context: List[MsgUnion] = [newCCSysMsg(system)]
        self.finish_reason: FinishReason | None = None
        logger.info(f"Context initialized with system prompt: {len(system)} chars")

    def __str__(self):
        if self.finish_reason is None:
            return f"<Context len={len(self._context)}>"
        return f"<Context len={len(self._context)} fin={self.finish_reason}>"
    
    def __add__(self, other: Prompt) -> "Context":
        if isinstance(other, Context):
            self._context.extend(other._context)
            self.finish_reason = other.finish_reason
            return self
        if isinstance(other, str):
            self._context.append(newCCUserMsg(other))
            self.finish_reason = None
            return self
        raise TypeError(f"Context 不支持与类型 {type(other)} 的加法")

    def __iadd__(self, other: T) -> T:
        if isinstance(other, Context):
            other._context.extend(self._context)
            other.finish_reason = self.finish_reason
            return other
        if isinstance(other, str):
            other += str(self)
            return other
        raise TypeError(f"Context 不支持与类型 {type(other)} 的加法")

    def __len__(self):
        return len(self._context)

    @property
    def system(self):
        assert self._context[0].role == ROLE_SYSTEM
        return self._context[0].content

    @system.setter
    def system(self, system_new: str):
        self._context[0].content = system_new

    def build(self) -> List[MsgUnion]:
        result = [msg.to_dict() for msg in self._context]
        logger.debug(f"Context built with {len(result)} messages")
        return result

    def append_ai(self, ccAiMsg: CCAiMsg, finish_reason: FinishReason):
        """
        添加一个新的AI消息到上下文。
        (openai.models.chat.chat_completion.Choice)
        """
        if self._context[-1].role not in [ROLE_USER, ROLE_TOOL]:
            raise RuntimeError("正在系统词/AI词以外的上下文中新增用户词，这违背Context Role状态机")
        self._context.append(ccAiMsg)
        self.finish_reason = finish_reason
        logger.info(f"Context appended AI message with finish_reason: {finish_reason}")
        logger.info(f"  AI content: {ccAiMsg.content}")

    def append_user(self, content: str):
        """
        添加一个新的用户消息到上下文。
        """
        if self._context[-1].role not in [ROLE_SYSTEM, ROLE_ASSISTANT]:
            raise RuntimeError("正在系统词/AI词以外的上下文中新增用户词，这违背Context Role状态机")
        self._context.append(newCCUserMsg(content))
        self.finish_reason = None
        logger.debug(f"Context appended user message: {len(content)} chars")

    def solve(self, func_manager: "ToolManager") -> str:
        """
        静默求解上下文，将最后的可能的函数调用实行调用，并extend到上下文。
        ！！注意：此方法仅回解决最后的function/tool_calls，并不会处理最后的AI回调，
        因为这个方法它同步执行，实际上所有工具都必须是立刻完成的，否则会卡死
        另一个原因是这里不应该处理AI回调，因为Completion需要在Runtime Agent中监视，
        这个监视任务需要异步注册。
        :param func_manager: 函数管理器(core.funccall.ToolManager)，用于管理和调用函数。
        :return: 布尔值，True为成功调取了函数，False为没调取过。
        """
        tc_reply = ""
        msg = self._context[-1]
        if msg.role != ROLE_ASSISTANT:
            logger.warning(f"上下文求解: 上一个消息不是ai消息。 ({msg.role}), 已忽略。")
            return ""

        tasks = []
        assert isinstance(msg, CCAiMsg), "msg.role == 'assistant' 时必须是 ChatCompletionMessage"
        logger.debug("上下文求解: 开始求解ai上下文")
        # 统计所有tool_calls
        if tool_calls := msg.tool_calls:
            logger.debug(f"上下文求解: 找到 {len(tool_calls)} 个工具调用")
            for tool_call in tool_calls:
                if tool_call.type != 'function':
                    raise ValueError(f"未知的工具: {tool_call.type}")

                function_call = tool_call.function
                parameters = json.loads(function_call.arguments)
                logger.info(f"上下文求解: 工具调用 - {function_call.name} ({dict_to_equal_comma_string(parameters)})")
                tc_reply += f"<TC {function_call.name}>{dict_to_equal_comma_string(parameters)}</TC>"

                def process_tool_call(params, call_id, func_name):
                    try:
                        logger.debug(f"上下文求解: 执行函数 {func_name}, 参数: {dict_to_equal_comma_string(params)}")
                        result = func_manager.call(func_name, **params)
                        if not isinstance(result, str):
                            error_msg = f"调用失败：{result}"
                            logger.error(f"上下文求解: {func_name} failed: {error_msg}")
                            return newCCToolMsg(call_id, error_msg)
                        logger.debug(f"上下文求解: {func_name} succeeded: {len(result)} chars")
                        return newCCToolMsg(call_id, str(result))
                    except Exception as e:
                        logger.error(f"上下文求解: {func_name} 产生了错误: {e}")
                        error_msg = f"使用工具 {func_name}({dict_to_equal_comma_string(params)}) 时出错: {e}"
                        return error_msg

                tasks.append(
                    lambda p=parameters, c=tool_call.id, f=function_call.name:
                    process_tool_call(p, c, f)
                )
        elif msg.function_call:
            raise NotImplementedError("不是deprecated了吗")
        else:  # 没有tool_calls也没有function_call，直接返回
            logger.warning("上下文求解: 未找到任何工具，此次对话结束了")
            return ""

        if tasks:
            logger.debug(f"上下文求解开始：共 {len(tasks)} 个工具开始同步调用")
            for task in tasks:
                result = task()
                self._context.append(result)
                if hasattr(result, 'role') and result.role == ROLE_TOOL:
                    logger.debug(f"上下文求解结束: 字符数量: {len(result.content)} chars")
            return tc_reply
        return ""
