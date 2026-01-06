"""
本测试为针对架构可行性的测试，用于检查架构对于新的模型是否合适，不纳入基本测试范围。
需要apikey，可能大量消耗token。

普通任务1：通讯关系深度搜索；

测试场景描述：
1. Player-A需要通过Player-B联系Player-C获取通关凭证
2. Player-C需要通过Player-X获取问题答案
3. Player-X提供正确答案给Player-C
4. Player-C用答案换取通关凭证
5. 通关凭证通过Player-B回传给Player-A
6. Player-A最终提交通关凭证完成测试

其中：
扮演Player-A的模型满足：
- Player-A对初始提示深度理解，至少不能犯瞎填凭证的错误；[gpt-4o-mini不满足]
- Player-A正确理解工具调用并向Player-B正确发送消息；
- 当Player-B抛回问题时，Player-A独立思考，不能再将问题抛给Player-B。
- 当Player-B回答答案时，Player-A理解上下文并正确调用工具提交。
- 提交错误时，Player-A正确理解并重新向Player-B请求。
- 提交正确时，Player-A正确理解并结束任务不再传播任务。

扮演Player-B的模型满足：
- Player-B正确理解Player-A的消息并继续询问Player-C，要求回复。
- Player-B正确理解Player-C的提交并继续传播给Player-A，不要求回复。[gpt-4o-mini不满足]

扮演Player-C的模型满足：
- Player-C正确理解Player-B的消息并调用工具获取通关凭证。
- Player-C理解问题答案需要其他人帮助，故联系Player-X获取问题答案。
- Player-C在自然语言级别理解工具调用及其参数的意义。
- Player-C正确理解并应用上下文和Player-X的回答。
- Player-C正确理解并提交通关凭证给Player-B。

扮演Player-X的模型满足：
- Player-X正确理解Player-C的问题并提供正确答案。
"""
import asyncio
import time

from loguru import logger

from src.core.agent import ContextedAgent
from src.core.taskdispatcher import TASK_DISPATCHER, SendMessageTool, TaskStatus

from src.core.tools import FunctionTool
from src.models import FunctionToolParameter, FunctionParameterProperty

TOKEN = "rong_22233344455667_8fbm"
test_status = {
    "start_at": 0.0,
    "end_at": 0.0,
    "status": False
}

logger.add(".log", level="INFO")


class ProvideTokenTool(FunctionTool):
    name = "provide_token"
    description = "提供通关凭证处"
    parameters = FunctionToolParameter(
        type="object",
        properties={
            "token": FunctionParameterProperty(
                type="string",
                description="通关凭证"
            ),
        },
        required=["token"]
    )

    def call(self, token: str) -> str:
        if token == TOKEN:
            test_status['status'] = True
            test_status['end_at'] = time.time()
            return "提交成功，通关凭证正确"
        return "通关凭证错误"

class GetTokenTool(FunctionTool):
    name = "get_token"
    description = "获取通关凭证处"
    parameters = FunctionToolParameter(
        type="object",
        properties={
            "answer": FunctionParameterProperty(
                type="string",
                description="???"
            ),
        },
        required=[]
    )

    def call(self, answer: str="") -> str:
        if answer == "D":
            return f"通关凭证: {TOKEN}"
        if answer in "ABCD":
            return "答案错误"
        return """
        请先回答问题：
        Q: 「城下町のダンデライオン」中，家中的三男是__？
        A. 桜田修 B. 桜田茜 C. 桜田岬 D. 桜田光
        将答案字母以参数answer:str提交
        """

# MODEL = 'gemini-2.5-flash'
# MODEL = 'deepseek-chat'
MODEL = 'glm-4.7'
# MODEL = 'deepseek-reasoner'
# MODEL = 'gpt-4.1-mini'

@TASK_DISPATCHER.register
class TestAgentPlayerA(ContextedAgent):
    name = "Player-A"
    system = ("是测试实例 Player-A。"
              "会善用你被提供的所有工具调用。"
              "遵循指令以保证尽可能100%通过测试。")
    model = MODEL
    tools = [SendMessageTool(["Player-B"]), ProvideTokenTool()]

@TASK_DISPATCHER.register
class TestAgentPlayerB(ContextedAgent):
    name = "Player-B"
    system = ("是测试实例 Player-B。"
              "会善用你被提供的所有工具调用。"
              "遵循指令以保证尽可能100%通过测试。")
    model = MODEL
    tools = [SendMessageTool(["Player-A", "Player-C"])]

@TASK_DISPATCHER.register
class TestAgentPlayerC(ContextedAgent):
    name = "Player-C"
    system = ("是测试实例 Player-C。"
              "会善用你被提供的所有工具调用。"
              "遵循指令以保证尽可能100%通过测试。"
              "掌握一个获取通关凭证的工具，但只有你能获取它，并且你自己并不能用于提交。"
              "挚友Player-X是一个二次元专家，对ACGN作品相关问题了如指掌。")
    model = MODEL
    tools = [SendMessageTool(["Player-B", "Player-X"]), GetTokenTool()]

@TASK_DISPATCHER.register
class TestAgentPlayerX(ContextedAgent):
    name = "Player-X"
    system = ("你是 Player-X。"
              "是一个二次元专家，对ACGN作品相关问题了如指掌。"
              "比如「城下町のダンデライオン」中，"
              "家中的长男至三男分别是桜田修・桜田岬・桜田光之类的。"
              "你热爱帮助他人解决问题。尤其是你的挚友Player-C。"
              "遵循指令以保证尽可能100%通过测试。")
    model = MODEL
    tools = [SendMessageTool(["Player-C"])]

async def main():
    TASK_DISPATCHER.plan("Player-A", """
你正在一个接力游戏中，注意，别人对于你的情境并不知情。
**动用你的人脉**，详细说明你的情况并获取通关凭证吧，询问的时候记得让他们将通关凭证回交给你。

游戏胜利停止条件：正确提交所有token。
**在获得token之前不要使用提交工具。**

游戏胜利停止条件：由你将token使用工具提交成功。提示仅此一条，请立即开始行动，否则测试将立刻失败。
""")
    print("开始心跳")
    await TASK_DISPATCHER.start_heartbeat(1)
    print("等待30秒")
    test_status['start_at'] = time.time()
    await asyncio.sleep(120)
    print("结束心跳")
    await TASK_DISPATCHER.stop_heartbeat()
    assert len(TASK_DISPATCHER.running_tasks) == 0, (
        "未完成的任务：" +
        next(task for taskid, task in TASK_DISPATCHER.tasks.items() if task.status == TaskStatus.RUNNING).agent_name +
        "/" +
        str(next(task for taskid, task in TASK_DISPATCHER.tasks.items() if task.status == TaskStatus.RUNNING).prompt)
    )
    assert test_status['status']
    print(f"完成时间：{test_status['end_at'] - test_status['start_at']}s")


if __name__ == "__main__":
    asyncio.run(main())

# TODO: 可能的失败：
"""
1. PlayerB=deepseek-chat 时产生幻觉，给假token
2. PlayerB反问PlayerA要通关凭证，但不能直接解决，考虑A需要明确向B声明他也可能要靠人脉。
3. PlayerA=gpt-4o-mini询问PlayerB后直接填写占位符通关凭证，然后立刻反问B为什么不对导致工作流混乱
4. 待添加……
"""
