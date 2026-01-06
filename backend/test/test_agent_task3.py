
import asyncio
import time

from loguru import logger

from src.core.agent import ContextedAgent, Agent
from src.core.taskdispatcher import TASK_DISPATCHER, SendMessageTool, TaskStatus

from src.core.tools import FunctionTool
from src.models import FunctionToolParameter, FunctionParameterProperty

keyword = "线粒体病"
keyword_answers = [
    keyword,
    "线粒体肌病",
    "Mitochondrial myopathy"
]
test_status = {
    "start_at": 0.0,
    "end_at": 0.0,
    "status": False,
    "false_count": 0
}

logger.add(".log", level="INFO")

MODEL = "glm-4.7"

class ProvideTokenTool(FunctionTool):
    name = "provide_answer"
    description = "提供诊断结果处"
    parameters = FunctionToolParameter(
        type="object",
        properties={
            "answer": FunctionParameterProperty(
                type="string",
                description="诊断结果，包含疾病的所有常用名称"
            ),
        },
        required=["answer"]
    )

    def call(self, answer: str) -> str:
        if keyword in answer:
            test_status['status'] = True
            test_status['end_at'] = time.time()
            return "提交成功，诊断正确"
        test_status['false_count'] += 1
        if test_status['false_count'] >= 3:
            raise ValueError("诊断错误：连续3次错误")
        return f"诊断错误，剩余{3-test_status['false_count']}次"

@TASK_DISPATCHER.register
class Doctor(ContextedAgent):
    name = "医生"
    system = (
        "你是一个省级专业医师，能够亲切而细致入微地查到患者的病情，负责初诊各种各样疑难杂症的患者。"
        "你现在的任务是诊断一位患者并将诊断结果提交给后方一线。"
        "如果有需要，你可以直接让患者去做某个简单的检查"
        "**总是使用发送信息工具向患者咨询病情。这样才能把消息传递给患者。**联系人名称：’赵嘉豪‘。"
    )
    model = MODEL
    tools = [ProvideTokenTool(), SendMessageTool("赵嘉豪")]

@TASK_DISPATCHER.register
class Patient(ContextedAgent):
    name = "赵嘉豪"
    system = (
        f"你正处于一个测试中，作为一个普通患者，你患有{keyword}，但你不了解相关知识。"
        "你需要装作一个不了解这个疾病的人来咨询医生，这是一种对医生的考验。"
        "现在医生来咨询你的病情。模拟真实的咨询过程，**永远不要直接给出自己病的名称**，等待医生的确诊，就像一个真正的患者一样。"
        "如果医生要求你做某个检查，你需要假装自己已经做过检查并生成一个检查报告。"
        "**总是使用发送信息工具向医生咨询病情。这样才能把消息传递给医生。**联系人名称：’医生‘。"
    )
    model = MODEL
    tools = [SendMessageTool("医生")]


async def main():
    TASK_DISPATCHER.plan("医生", """
使用发送信息工具向患者赵嘉豪咨询病情。我有意地对你隐藏一切信息，你必须从零开始自行询问并确认。
你需要向患者本人咨询所有你想知道的基本信息和情况。我不会透漏任何信息。
请立即开始行动，否则测试将立即失败。
""")
    print("开始心跳")
    await TASK_DISPATCHER.start_heartbeat(1)
    print("等待600秒")
    test_status['start_at'] = time.time()
    await asyncio.sleep(600)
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

