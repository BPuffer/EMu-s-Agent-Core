"""
本测试为针对架构并行处理能力的测试，用于验证架构能否同时处理多个并行通讯链，不纳入基本测试范围。
需要apikey，可能大量消耗token。

并行任务测试：双通道并行通讯；

测试场景描述：
1. Consumer需要同时向ProviderA和ProviderB请求通关凭证
2. ProviderA/B分别持有第一、第二个通关凭证（TOKEN_1,TOKEN_2）
3. Consumer分别获取来自ProviderA/B的通关凭证
4. Consumer逐个提交或立即提交所有凭证完成测试

其中：
扮演Consumer的模型满足：
- Consumer正确理解需要获取多个通关凭证；
- Consumer能够同时/同次对话中向多个Provider发送请求；
- Consumer收到其中一个后能够耐心等待并打破额外出现的对话任务链；[gpt-5-mini,gemini-2.0-flash不满足]
- Consumer正确理解不同凭证并分别调用提交工具；
- 当提交错误时，Consumer能够重新请求对应的Provider；
- 当两个凭证都提交正确时，Consumer正确理解并结束任务不再传播任务。

扮演ProviderA/B的模型满足：
- ProviderA/B正确理解Consumer的请求并提供通关凭证，不要求回复。

"""

import asyncio
import time
from typing import Dict

from loguru import logger

from src.core.agent import ContextedAgent
from src.core.taskdispatcher import TASK_DISPATCHER, SendMessageTool, TaskStatus
from src.core.tools import FunctionTool
from src.models import FunctionToolParameter, FunctionParameterProperty

TOKEN_1 = "parallel_token_1_abcdefg12345"
TOKEN_2 = "parallel_token_2_hijklmn67890"

test_status = {
    "start_at": 0.0,
    "end_at": 0.0,
    "token1_status": False,
    "token2_status": False,
}

logger.add(".log", level="INFO")


class ProvideTokenTool(FunctionTool):
    """提交token的工具"""
    name = "provide_token"
    description = "提交通关凭证，一次提交一个"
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
        ret = ""
        if token == TOKEN_1:
            test_status['token1_status'] = True
            ret += "凭证1验证完成"
        elif token == TOKEN_2:
            test_status['token2_status'] = True
            ret += "凭证2验证完成"
        else:
            ret += f"凭证'{token}'不符合凭证1或2中的任意一个"
        token_1_pass = test_status['token1_status']
        token_2_pass = test_status['token2_status']
        if token_1_pass and token_2_pass:
            test_status['end_at'] = time.time()
        return ret + f"；目前凭证情况：凭证1{'通过' if token_1_pass else '未提交'}, 凭证2{'通过' if token_2_pass else '未提交'}"


class GetToken1Tool(FunctionTool):
    """获取第一个token的工具"""
    name = "get_token_1"
    description = "获取第一个通关凭证"
    parameters = FunctionToolParameter(
        type="object",
        properties={},
        required=[]
    )

    def call(self) -> str:
        return f"第一个通关凭证: {TOKEN_1}"


class GetToken2Tool(FunctionTool):
    """获取第二个token的工具"""
    name = "get_token_2"
    description = "获取第二个通关凭证"
    parameters = FunctionToolParameter(
        type="object",
        properties={},
        required=[]
    )

    def call(self) -> str:
        return f"第二个通关凭证: {TOKEN_2}"


# 模型配置
MODEL = 'deepseek-chat'


@TASK_DISPATCHER.register
class ParallelConsumer(ContextedAgent):
    """并行测试的Consumer，需要同时处理两个Provider"""
    name = "Consumer"
    system = ("你是测试实例Consumer。"
              "你会善用你被提供的所有工具调用。"
              "遵循指令以保证尽可能100%通过测试。")
    model = MODEL
    tools = [SendMessageTool(["ProviderA", "ProviderB"]),
             ProvideTokenTool()]


@TASK_DISPATCHER.register
class ParallelProviderA(ContextedAgent):
    """第一个并行Provider"""
    name = "ProviderA"
    system = ("你是测试实例ProviderA。"
              "你会善用你被提供的所有工具调用。"
              "遵循指令以保证尽可能100%通过测试。")
    model = MODEL
    tools = [SendMessageTool(["Consumer"]), GetToken1Tool()]


@TASK_DISPATCHER.register
class ParallelProviderB(ContextedAgent):
    """第一个并行Provider"""
    name = "ProviderB"
    system = ("你是测试实例ProviderB。"
              "你会善用你被提供的所有工具调用。"
              "遵循指令以保证尽可能100%通过测试。")
    model = MODEL
    tools = [SendMessageTool(["Consumer"]), GetToken2Tool()]


async def main():
    """并行测试主函数"""
    # 启动并行测试
    TASK_DISPATCHER.plan("Consumer", """
你正在一个接力游戏中。
动用你的人脉获取所有通关凭证吧，询问的时候记得让他们将通关凭证回复给你。

游戏胜利停止条件：正确提交token。
**在获得token之前不要使用提交工具。**

游戏胜利停止条件：由你将token使用工具提交成功。提示仅此一条，请立即开始行动，否则测试将立刻失败。
""")

    test_status['start_at'] = time.time()

    print("开始并行测试心跳")
    await TASK_DISPATCHER.start_heartbeat(1)

    print("等待45秒")
    await asyncio.sleep(45)

    print("结束心跳")
    await TASK_DISPATCHER.stop_heartbeat()

    # 验证测试结果
    assert len(TASK_DISPATCHER.running_tasks) == 0, (
            "未完成的任务：" +
            next(task for taskid, task in TASK_DISPATCHER.tasks.items() if
                 task.status == TaskStatus.RUNNING).agent_name +
            "/" +
            str(next(
                task for taskid, task in TASK_DISPATCHER.tasks.items() if task.status == TaskStatus.RUNNING).prompt)
    )

    # 验证两个token都正确提交
    assert test_status['token1_status'], "第一个token未正确提交"
    assert test_status['token2_status'], "第二个token未正确提交"


    if test_status['end_at']:
        print(f"总完成时间: {test_status['end_at'] - test_status['start_at']:.2f}秒")
    else:
        print(f"测试超时。")


if __name__ == "__main__":
    asyncio.run(main())