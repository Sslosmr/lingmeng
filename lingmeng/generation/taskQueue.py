"""API 之外的两个进程共用队列配置：发布器发送消息，worker 消费消息。"""

from dataclasses import dataclass

import aio_pika
from aio_pika.abc import AbstractChannel, AbstractConnection, AbstractExchange, AbstractQueue

from lingmeng.config import ApiConfig


class QueueConnection(aio_pika.Connection):
    def __del__(self) -> None:
        if not self.close_called:
            super().__del__()

    async def connect(self, timeout=None) -> None:
        try:
            await super().connect(timeout=timeout)
        except BaseException:
            # 连接失败也在所属事件循环内关闭，避免 aio-pika 析构落到数据库线程中。
            await self.close()
            raise


@dataclass(frozen=True)
class TaskQueue:
    connection: AbstractConnection
    channel: AbstractChannel
    exchange: AbstractExchange
    queue: AbstractQueue


async def openQueue(config: ApiConfig) -> TaskQueue:
    if config.brokerUrl is None:
        raise RuntimeError("请先配置 brokerUrl")

    connection = await aio_pika.connect(
        config.brokerUrl.get_secret_value(),
        heartbeat=30,
        timeout=10,
        connection_class=QueueConnection,
        client_properties={"connection_name": "toonflowGeneration"},
    )
    try:
        # 发布确认用于判断 broker 是否接收；消息无法路由时必须向发布者报错。
        channel = await connection.channel(publisher_confirms=True, on_return_raises=True)
        # prefetch 限制未 ACK 的投递数，与 worker 的执行并发额度配合。
        await channel.set_qos(prefetch_count=config.workerConcurrency)
        exchange = await channel.declare_exchange(
            "toonflowTasks",
            aio_pika.ExchangeType.DIRECT,
            durable=True,
        )
        queue = await channel.declare_queue(
            "generationJobs",
            durable=True,
            arguments={"x-queue-type": "classic"},
        )
        await queue.bind(exchange, routing_key="generationStep")
        return TaskQueue(connection, channel, exchange, queue)
    except BaseException:
        await connection.close()
        raise
