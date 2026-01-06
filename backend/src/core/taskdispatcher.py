"""
core/taskdispatcher.py

Task数据类存储能被Agent执行的任务
时间存的细一点主要是要提供给前端看。

QWAgent是一个Agent+多个任务的包装器，提供接口实现任务的执行，
其本身不具有事件循环和并发能力，
而是通过TaskDispatcher的心跳全权实现任务的执行。

TaskDispatcher掌握一个任务队列、一个Agent队列、一个心跳。
任务队列存储待分配任务，分配后转到Agent对象中；
Agent队列存储所有已注册的Agent，
在心跳上下文中，每次心跳执行：
- 任务分配：将新的任务分发给Agent，无论等待与否。
- 任务执行：如果Agent空闲，获取一个来自Agent定义的协程，然后交由事件循环执行。



Agent可以操作(主要是添加)Task，这里也有提供相应的Tool定义。记得自己导。
---

本代码中，所有asyncio.Task类型均需命名为atask，而本文件中的Task类型命名为task。
"""

import asyncio
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from textwrap import dedent
from typing import Dict, Optional, Any, TYPE_CHECKING, Coroutine, Callable, Set, Type, Tuple, Iterable
import uuid
from contextlib import asynccontextmanager

from loguru import logger

from src.core.tools import FunctionTool
from src.models import FunctionToolParameter, FunctionParameterProperty
from src.utils import Prompt

if TYPE_CHECKING:
    from src.core.agent import Agent


# 任务状态枚举
class TaskStatus(Enum):
    r"""
    任务状态状态机：
    创建(TaskDispatcher.plan)
     |
     v
    未分配 PENDING <-(Dispatcher新增了Agent)/(心跳,无Agent)-> 分配失败 ASSIGN_FAILED
                \
                  -(心跳,有Agent)-> 等待 WAITING
                                      | (心跳,Agent有信号量)
                                      v
    已完成 COMPLETED <-(协程结束时刻)- 执行中 RUNNING -(抛出错误)-> 执行失败 FAILED
    """
    PENDING = "pending"  # 未分配
    ASSIGN_FAILED = "assigned_failed"  # 分配失败
    WAITING = "waiting"  # 在队列中等待
    RUNNING = "running"  # 执行中
    COMPLETED = "completed"  # 已完成
    FAILED = "failed"  # 执行失败


@dataclass
class Task:
    """任务对象"""
    id: str
    agent_name: str  # 目标Agent名称
    prompt: Prompt  # 任务提示词
    status: TaskStatus = TaskStatus.PENDING

    result: Optional[str] = None
    error: Optional[str] = None

    created_at: datetime = field(default_factory=datetime.now)
    assigned_at: Optional[datetime] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None


class QWAgent:
    """
    QueueWorkerAgent

    本质上是Agent的队列包装器
    """

    def __init__(self, agent: "Agent", name: str):
        self.agent = agent  # 原始Agent
        self.name = name  # Agent名称
        self.task_queue: dict[str, Task] = {}  # 任务队列
        self.semaphore: int | None = agent.semaphore  # 每个Agent同时能执行几个任务
        self.current_task: Set[str] = set()

    def can_start(self) -> bool:
        """
        是否能开始执行下一个任务

        :return: 是否能开始执行下一个任务
        """
        return next((
            True for (task_id, task)
            in self.task_queue.items()
            if task.status == TaskStatus.WAITING
        ), False) and self.semaphore > 0

    def get_next_task_coroutine(self) -> Tuple[Callable[[], Optional[Coroutine[Any, Any, None]]], str] | Tuple[None, None]:
        """
        获取一个待执行任务的Coroutine
        *必须立刻封装成Task，不要搞别的。
        :return:
        - 任务领取失败时返回None。此时既不会请求信号量，也不会改变任务状态。
        - 返回一个待执行某个任务的Coroutine，及该任务的ID。
        """
        # 解释一个坑：
        """
        这个Coroutine不能再封装了，一旦出错就会导致信号量丢失。
        
        目前来说只要确保TaskDispatcher总是让Task安全地立即进入事件循环就没什么大问题。
        但后面如果再从外部包装，
        
        实际上，这个协程一旦被创建，它不会立即执行，
        而是由TaskDispatcher来通过包装为Task，由事件循环自动调度执行。
        如果事件循环没有执行这个协程，那么信号量就被错误地减少了
        （因为我们在返回之前就减少了信号量）而且没有其他机会释放。

        使用asyncio.Semaphore会使Dispatcher难以同步管理，因为asyncio.Semaphore
        要在task里，在同一个异步上下文里进行PV，如果task已经创建了，同时事件循环调度了
        TaskDispatcher._heartbeat()，TaskDispatcher会误以为信号量还有剩余，
        就会多分配一个任务。虽然asyncio.Semaphore确实不会导致真正的Agent Context争夺，
        但还是可能导致同时有多个超出semaphore的task进入事件循环，这导致任务的顺序被打乱，
        在本项目中，这是不被允许的。

        其实还能包装一下解决，但现在已经包成粽子了。。。
        """
        if self.semaphore <= 0:
            return None, None
        task_id = next((
            task_id for (task_id, task)
            in self.task_queue.items()
            if task.status == TaskStatus.WAITING
        ), None)
        if not task_id:
            return None, None

        # ===== 转折点：任务已获取 =====

        # 获取任务
        self.task_queue[task_id].status = TaskStatus.RUNNING

        # 获取信号量
        self.semaphore -= 1

        async def atask(task_id=task_id) -> str | None:
            """任务执行Coroutine"""
            # QWA记录开始执行
            self.current_task.add(task_id)
            # Task记录开始执行
            task = self.task_queue[task_id]
            task.started_at = datetime.now()
            # 执行任务
            result = None
            try:
                # 执行任务
                logger.debug(f"QWAgent: 智能体 '{self.name}' 正在执行任务 {task_id} - {task.prompt}")
                a = self.agent.call(task.prompt)
                logger.debug(f"{type(a)=}, {a=}")
                result = await a
                logger.debug(f"{type(result)=}, {result=}")
                logger.debug(f"QWAgent: 智能体 '{self.name}' 完成了任务 {task_id} - {task.prompt}\n\n总回复: \n\n{result}")
            except Exception as e:
                # Task记录结束执行
                logger.error(f"QWAgent: 智能体 '{self.name}' 任务执行失败：({task_id}) [{e.__class__.__name__}]{e}")
                task.status = TaskStatus.FAILED
                task.error = str(e)
            else:
                # Task记录结束执行
                task.status = TaskStatus.COMPLETED
                task.result = result
            finally:
                task.completed_at = datetime.now()

                # QWA记录结束执行
                self.current_task.remove(task_id)
                del self.task_queue[task_id]
                # 释放信号量
                self.semaphore += 1

            return result

        return atask, task_id

    def add_task(self, task: Task):
        """添加任务到队列"""
        self.task_queue[task.id] = task


class _TaskDispatcher:
    """中心任务分发器"""
    _instance: Optional["_TaskDispatcher"] = None
    def __new__(cls, *args, **kwargs):
        if not cls._instance:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, heartbeat_interval: float = 1.0):
        """
        初始化任务分发器
        :param heartbeat_interval: 心跳间隔(秒)
        """
        # 所有任务。这个dict只增不减，它保留所有task的历史记录。
        # 暂时只是纯记录。不用担心内存溢出，跑一次的Task量大概率不如你一晚上刷的视频多
        # 但执行记录是十分有必要留的。
        self.tasks: Dict[str, Task] = {}

        # 所有任务的atask。同self.tasks只是纯记录，result usage都在协程内部定义。
        # 键为任务ID，值为任务的asyncio.Task。以后可能会用它来取消任务什么的。
        self.atasks: Dict[str, asyncio.Task] = {}

        # 待分配任务队列。当分配工作结束后，会将任务从这里移动到对应的Agent队列。
        # 每次心跳后所有任务都应该被分配或者被无法分配而删除。
        self.pending_tasks: Dict[str, Task] = {}

        # 注册的Agent。键为Agent名称，值为Agent队列包装器
        self.agents: Dict[str, QWAgent] = {}

        # 心跳控制
        self.heartbeat_interval = heartbeat_interval
        self._heartbeat_enabled = False
        self._heartbeat_atask: Optional[asyncio.Task] = None

        # 统计信息
        self.stats1 = {
            "heartbeat_count": 0
        }
        
        # 正在运行的任务集合
        self.running_tasks: Set[asyncio.Task] = set()

    def register(self, AgentType: Type["Agent"]) -> None:
        """
        注册智能体。
        新任务分配时需要存在对应智能体才能分配成功进入等待，否则就是分配失败。
        用Type是因为可以当装饰器用。

        新的智能体加入后之前待分配的任务可能有新就业机会，需要在下次心跳重新检查是否能分配
        :param AgentType: Agent类型
        """
        agent_name = AgentType.name
        assert agent_name is not None, "Agent name must be defined"
        if agent_name in self.agents:
            raise ValueError(f"Agent {agent_name} already registered")
        qw_agent = QWAgent(AgentType(), agent_name)
        self.agents[agent_name] = qw_agent
        logger.info(f"TaskDispatcher: Registered agent {agent_name} with semaphore: {qw_agent.semaphore}")

        # 刷新待分配队列，将所有分配失败的任务重新设为待分配
        for task in self.tasks.values():
            if task.status == TaskStatus.ASSIGN_FAILED:
                task.status = TaskStatus.PENDING
                self.pending_tasks[task.id] = task

    def plan(self, agent_name: str, prompt: Prompt, releaser: str="") -> str:
        """
        注册任务。
        任务会被加入待分配队列，等待分配。

        分配后会根据智能体的并发量和当前正在执行的任务数量，进入运行状态。
        如果不能立即分配，任务会被标记无法分配，等待新的智能体注册，触发分配。

        :param agent_name: 目标智能体名称
        :param prompt: 任务提示词
        :param releaser: 可选，任务发布者智能体的id
        :return: 任务ID
        """
        # 生成任务ID
        task_id = str(uuid.uuid4())[:8]

        # 创建任务
        task = Task(
            id=task_id,
            agent_name=agent_name,
            prompt=f"[{releaser}] {prompt}" if releaser else prompt
        )

        # 存储任务
        self.tasks[task_id] = task
        self.pending_tasks[task_id] = task

        logger.info(f"TaskDispatcher: Created task {task_id} for agent {agent_name}")

        # 如果有心跳，可以立即尝试分配
        if self._heartbeat_enabled:
            asyncio.create_task(self._try_assign_tasks())

        return task_id

    async def start_heartbeat(self, interval: float = None):
        """启动心跳"""
        if self._heartbeat_enabled:
            return

        self._heartbeat_enabled = True
        self._heartbeat_atask = asyncio.create_task(self._heartbeat_loop(interval or self.heartbeat_interval))
        logger.info(f"TaskDispatcher: Heartbeat started with interval {interval or self.heartbeat_interval} seconds")

    async def stop_heartbeat(self):
        """停止心跳"""
        self._heartbeat_enabled = False
        if self._heartbeat_atask:
            self._heartbeat_atask.cancel()
            try:
                await self._heartbeat_atask
            except asyncio.CancelledError:
                pass
        logger.info("TaskDispatcher: Heartbeat stopped")

    async def _heartbeat_loop(self, interval: float):
        """心跳循环"""
        while self._heartbeat_enabled:
            try:
                await self.heartbeat()
                self.stats1["heartbeat_count"] += 1
                await asyncio.sleep(interval)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"TaskDispatcher: Heartbeat exception: {e}")
                await asyncio.sleep(1)

    async def heartbeat(self):
        """
        执行一次心跳：
        1. 分配待处理任务
        2. 启动空闲Agent执行队列中的任务
        """
        # 1. 尝试分配待处理任务
        await self._try_assign_tasks()

        # 2. 尝试启动空闲Agent
        await self._try_start_agent_tasks()
        logger.debug(f"[❤] TaskDispatcher: {len(self.running_tasks)} tasks running")

    async def _try_assign_tasks(self):
        """
        尝试分配待处理任务
        """
        for task_id, task in self.pending_tasks.items():
            task.assigned_at = datetime.now()
            if task.agent_name in self.agents:
                # Agent存在，分配任务
                task.status = TaskStatus.WAITING
                self.agents[task.agent_name].add_task(task)
                logger.info(f"TaskDispatcher: Assigned task {task_id} to agent {task.agent_name}")
            else:
                # Agent不存在，标记为分配失败
                task.status = TaskStatus.ASSIGN_FAILED
                logger.error(f"TaskDispatcher: Failed to assign task {task_id} - Agent {task.agent_name} not found")

        # 更新待处理任务列表
        self.pending_tasks.clear()

    async def _try_start_agent_tasks(self):
        """
        尝试启动空闲Agent执行队列中的任务
        """
        for agent_name, qw_agent in self.agents.items():
            if qw_agent.can_start():
                logger.debug(f"TaskDispatcher: Agent {agent_name} is ready to start a task")
                coro_factory, task_id = qw_agent.get_next_task_coroutine()
                if not coro_factory:
                    continue
                # 创建任务并添加到跟踪集合中
                atask = asyncio.create_task(coro_factory())
                self.atasks[task_id] = atask
                self.running_tasks.add(atask)
                # 任务完成后自动从集合中移除
                atask.add_done_callback(self.running_tasks.discard)
                logger.debug(f"TaskDispatcher: Created task {task_id} for agent {agent_name}")

    @asynccontextmanager
    async def active(self):
        """心跳上下文管理器"""
        logger.info("TaskDispatcher: Heartbeat context manager entered")
        await self.start_heartbeat()
        try:
            yield self
        finally:
            logger.info("TaskDispatcher: Heartbeat context manager exited")
            await self.stop_heartbeat()
            # 等待所有正在运行的任务完成
            if self.running_tasks:
                logger.info(f"TaskDispatcher: Waiting for {len(self.running_tasks)} running tasks to complete")
                await asyncio.gather(*self.running_tasks, return_exceptions=True)
                self.running_tasks.clear()
            else:
                logger.info("TaskDispatcher: No running tasks to wait for")


TASK_DISPATCHER = _TaskDispatcher()

class SendMessageTool(FunctionTool):
    """
    向其他智能体提交移交任务
    用法: tools = [SendMessageTool(
        "AgentA",
        "AgentB"
    )]
    其中tools交给AgentC，则AgentC可以向AgentA和AgentB提交任务。
    注意：限制是基于提示词的。如果名称泄露于智能体之间，
    任何智能体将可以向任何智能体提交任务。
    """
    name = "send_message"
    description = dedent("""
    > 发送信息工具是任务交接的形式。需要另一人的意见时使用发送信息传递给对方。
    > 用户消息**均是信息**。要明确**工作指令**和完成后的**交付人**，执行过程**无需赘述**。输出不会被传递，工具调用发送的**信息内容**才是对方的唯一执行标准。
    > 发送信息应当**详细**，提及发布主体**自己**的**身份**、**工作内容**和**交付人**。可多方异步的任务允许发布多种。
    > 发送信息以**请求**或**回答**一个工作。
    > **明辨是否需要对方回复**。尽量不设置令其自行选择是否回复。除非业务要求十分明确需要一个结果。
    > **对方是否要求你强制回复，与你设置的是否需要回复是独立的**。通常对方会要求你强制回复，而你回复时不必让对方也强制回复，导致可能的循环。
    """)
    parameters = FunctionToolParameter(
        type="object",
        properties={},
        required=[]
    )

    def __init__(self, agent_names: str | Iterable[str] = None):
        agent_names = [agent_names] if isinstance(agent_names, str) else agent_names
        super().__init__()
        logger.info(f"SendMessageTool: 任务提交工具提交目标提示词初始化以{agent_names}")
        self.description += "你的好友列表: " + ", ".join(agent_names or "(似乎你没有可移交的对象？？)") + "."
        self.parameters = FunctionToolParameter(
            type="object",
            properties={
                "task_target": FunctionParameterProperty(
                    type="string",
                    description="消息发送对象，必须在您的好友列表中，否则将提交失败。您可以发送给: " + ", ".join(agent_names or "(似乎您没有可发送的对象)") + "."
                ),
                "task_prompt": FunctionParameterProperty(
                    type="string",
                    description="消息主体"
                ),
                "need_reply": FunctionParameterProperty(
                    type="string",
                    description="是否需要对方回复。强制对方在最后回复或不回复你。"
                    "取值范围：force_reply_me, never_reply_me, reply_choice_in_you, 默认reply_choice_in_you"
                ),
            },
            required=["task_target", "task_prompt"]
        )
        self.agent_names = agent_names

    def call(self, task_target: str, task_prompt: str, need_reply: str="None") -> str:
        """添加任务到任务看板"""
        super().call()
        if task_target not in self.agent_names:
            return f"对象[{task_target}]不在您的好友列表中。"
        force_reply = " +!" if need_reply == "force_reply_me" else " +X" if need_reply == "never_reply_me" else " +?"
        if need_reply == "force_reply_me":
            task_prompt += dedent(f"""
            [在任务完成后回复发布者"{self.agent.name}"]
            """)
        elif need_reply == "never_reply_me":
            task_prompt += dedent(f"""
            [此消息无需回复, 发布者"{self.agent.name}"不会接受您的消息]
            """)
        logger.debug(f"""
        发送信息工具调用 - {self.agent.name} -> {task_target}{force_reply}
        描述：{task_prompt}
        """)
        TASK_DISPATCHER.plan(task_target, task_prompt, self.agent.name)
        return f"信息已送达：[{task_target}] at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}, 请等待对方回复.**不要重复发送。这不礼貌。**"
