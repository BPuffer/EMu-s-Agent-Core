"""
core/tools.py

这里定义工具调用的标准格式和工具箱
新工具继承Tool创建，Agent借助工具箱(ToolManager)给工具装箱(register)并使用(build)。
。。不用手动装箱使用。定义的时候把工具定义进去就行。
"""
from abc import ABC, abstractmethod
from typing import Optional, Dict, TYPE_CHECKING

from loguru import logger

from openai.types.chat import ChatCompletionFunctionToolParam as CCFunctionTool
from openai.types.shared_params import FunctionDefinition

from src.models.chat_completions_extra import FunctionParameterProperty, FunctionToolParameter

if TYPE_CHECKING:
    from src.core.agent import Agent


class Tool(ABC):
    name: str = None
    description: Optional[str] = None

    @abstractmethod
    def build(self) -> CCFunctionTool:
        pass

class FunctionTool(Tool, ABC):
    parameters: FunctionToolParameter = None

    def __init__(self):
        self.agent: Optional["Agent"] = None

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if not isinstance(cls, ABC):
            if cls.name is None:
                raise ValueError("FunctionTool must define a name")

    def build(self):
        return CCFunctionTool(
            type="function",
            function=FunctionDefinition(
                name=self.name,
                description=self.description,
                parameters=self.parameters.to_dict()
            )
        )

    @abstractmethod
    def call(self, *args, **kwargs) -> str:
        """相信我，这里不提前考虑异步是明智的。"""
        pass

class CustomTool(Tool, ABC):  # 可能不需要TODO
    name: str = None
    description: Optional[str] = None
    format: Dict[str, object] = None

class ToolManager:
    def __init__(self):
        self.functions: dict[str, FunctionTool] = {}

    def register(self, function_call: FunctionTool):
        self.functions[function_call.name] = function_call
        logger.info(f"ToolManager: Registered tool {function_call.name} - {function_call.description or 'no description'}")

    def call(self, name, *args, **kwargs) -> str | Exception:
        """
        返回str表示调用成功，None表示调用失败，需要让gpt重试
        """
        if name not in self.functions:
            logger.error(f"ToolManager: Tool {name} not found")
            return "找不到提供该函数的工具"
        try:
            logger.debug(f"工具管理器: Calling tool {name} with params: {kwargs}")
            result = self.functions[name].call(*args, **kwargs)
            logger.debug(f"工具管理器: Tool {name} returned: {result}")
            return result
        except Exception as e:  # ai参数或者函数本身错误
            logger.error(f"工具管理器: Error calling tool {name}: {e}")
            return e

    def build(self, is_tools=True) -> list[CCFunctionTool]:
        logger.debug(f"工具管理器: built {len(self.functions)} tools")
        return [function.build() for function in self.functions.values()]

# ---

class ExampleFunctionTool(FunctionTool):
    name: str = "example_function"
    description: Optional[str] = "示例函数，用于演示函数调用的格式。"
    parameters: FunctionToolParameter = FunctionToolParameter(
        type="object",
        properties={
            "param1": FunctionParameterProperty(
                type="string",
                description="第一个参数，用于演示。"
            ),
            "param2": FunctionParameterProperty(
                type="number",
                description="第二个参数，用于演示。"
            )
        },
        required=["param1"]
    )

    def call(self, param1: str, param2: float) -> str:
        from uuid import uuid4
        uid = uuid4().hex
        ret = f"你调用了示例函数，参数为 param1={param1}，param2={param2}，调用uid: {uid}"
        logger.debug(ret)
        return ret
