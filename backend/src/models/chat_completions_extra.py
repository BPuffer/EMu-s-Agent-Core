from typing import Literal, Optional

from openai._models import BaseModel  # noqa

ROLE_SYSTEM = "system"
ROLE_USER = "user"
ROLE_ASSISTANT = "assistant"
ROLE_FUNCTION = "function"
ROLE_TOOL = "tool"


class ChatCompletionSystemMessage(BaseModel):
    """
    Developer-provided instructions that the model should follow, regardless of
    messages sent by the user. With o1 models and newer, use `developer` messages
    for this purpose instead.

    注意：使用时要传入role="system"，否则输出不会包含这个字段。
    """
    if False:  # 此Model的TypedDict版本如下：
        from openai.types.chat import ChatCompletionSystemMessageParam  # noqa

    role: Literal["system"]
    content: str
    name: Optional[str] = None


def newChatCompletionSystemMessage(content: str, name: Optional[str] = None) -> ChatCompletionSystemMessage:
    if not name:
        return ChatCompletionSystemMessage(role="system", content=content)
    # 这个逻辑要留，因为name如果显式传了即使是None也会出现在输出中
    return ChatCompletionSystemMessage(role="system", content=content, name=name)


class ChatCompletionUserMessage(BaseModel):
    """
    Messages sent by an end user, containing prompts or additional context
    information.

    注意：使用时要传入role="user"，否则输出不会包含这个字段。
    """
    if False:  # 此Model的TypedDict版本如下：
        from openai.types.chat import ChatCompletionUserMessageParam  # noqa

    role: Literal["user"]
    content: str
    name: Optional[str] = None


def newChatCompletionUserMessage(content: str, name: Optional[str] = None) -> ChatCompletionUserMessage:
    if not name:
        return ChatCompletionUserMessage(role="user", content=content)
    # 这个逻辑要留，因为name如果显式传了即使是None也会出现在输出中
    return ChatCompletionUserMessage(role="user", content=content, name=name)


class ChatCompletionToolMessage(BaseModel):
    """
    注意：使用时要传入role="tool"，否则输出不会包含这个字段。
    """
    if False:  # 此Model的TypedDict版本如下：
        from openai.types.chat import ChatCompletionToolMessageParam  # noqa

    role: Literal["tool"]
    content: str
    tool_call_id: str


def newChatCompletionToolMessage(tool_call_id: str, content: str) -> ChatCompletionToolMessage:
    return ChatCompletionToolMessage(role="tool", content=content, tool_call_id=tool_call_id)


class ChatCompletionFunctionMessage(BaseModel):
    """
    注意：使用时要传入role="function"，否则输出不会包含这个字段。
    """
    if False:  # 此Model的TypedDict版本如下：
        from openai.types.chat import ChatCompletionFunctionMessageParam  # noqa

    role: Literal["function"]
    content: str
    name: str


def newChatCompletionFunctionMessage(content: str, name: str) -> ChatCompletionFunctionMessage:
    return ChatCompletionFunctionMessage(role="function", content=content, name=name)


class FunctionParameterProperty(BaseModel):
    """
    函数调用的单个参数的属性。
    """

    type: Literal["string", "number", "integer", "boolean", "array", "object"]
    description: str


class FunctionToolParameter(BaseModel):
    """
    这是一个新的Model，用于描述函数调用的参数。
    """

    type: Literal["object"]
    properties: dict[str, FunctionParameterProperty]
    required: list[str] = []
    description: Optional[str] = None
