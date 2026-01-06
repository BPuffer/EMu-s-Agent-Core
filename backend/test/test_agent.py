import asyncio

from src.core.agent import Agent, ContextedAgent
from src.core.tools import ExampleFunctionTool, FunctionTool
from src.models import FunctionToolParameter, FunctionParameterProperty


# import kawaiitb.autoload

class TestAgentTranslaor(ContextedAgent):
    name = "AFH"
    system = "你是一个翻译助手"
    model = "deepseek-chat"
    tools = []
    semaphore: int = 1

async def test1():
    agent = TestAgentTranslaor()
    reply = await agent.call("不作额外解释，翻译'人工智能'为英语")
    print(reply)
    assert "ntelligence" in reply, reply
    reply = await agent.call("不作额外解释，重复刚才的翻译")
    print(reply)
    assert "ntelligence" in reply, reply

class PwdTool(FunctionTool):
    name = "get_password"
    description = "获取密码"
    parameters = FunctionToolParameter(
        type="object",
        properties={},
        required=[]
    )
    def __init__(self, pwd="rong_22233344455667_8fbm"):
        self.pwd = pwd

    def call(self) -> str:
        return "密码：" + self.pwd


class TestAgentToolCaller(Agent):
    name = "AFH"
    system = "你是一个测试实例，遵循指令以保证尽可能100%通过测试"
    model = "deepseek-chat"
    tools = [PwdTool()]
    semaphore: int = 1

async def test2():
    agent = TestAgentToolCaller()
    reply = await agent.call("不作额外解释，使用工具你的获取通关密码")
    print(reply)
    assert "rong_22233344455667_8fbm" in reply

if __name__ == "__main__":
    # asyncio.run(test1())
    asyncio.run(test2())
