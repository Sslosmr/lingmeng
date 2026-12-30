"""outbox 发布器与任务对账入口。

本进程只负责可靠投递，不调用模型。业务事务先写 outbox，
发布器随后把任务身份交给 RabbitMQ，worker 再查询数据库执行。
"""

import asyncio
import json
import logging

import aio_pika
from aio_pika.abc import AbstractExchange
from pamqp.commands import Basic
from sqlalchemy.engine import Engine

from lingmeng.config import readConfig
from lingmeng.database import createDatabase, requireSchema
from lingmeng.generation.generationExecution import GenerationExecution
from lingmeng.generation.taskOutbox import claimOutbox, markPublished
from lingmeng.generation.taskQueue import openQueue


async def publishStep(engine: Engine, exchange: AbstractExchange, row: dict) -> None:
    """消息只传持久记录身份；发布确认代表 broker 接收，不代表任务已完成。"""
    body = {
        "protocolVersion": 1,
        "taskType": "generationStep",
        "jobId": str(row["jobId"]),
        "stepVersion": row["stepVersion"],
        "outboxId": str(row["id"]),
    }
    try:
        message = aio_pika.Message(
            json.dumps(body).encode("utf-8"),
            content_type="application/json",
            delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
            message_id=str(row["id"]),
        )
        confirmation = await exchange.publish(
            message,
            routing_key="generationStep",
            mandatory=True,
            timeout=10,
        )
        confirmed = isinstance(confirmation, Basic.Ack)
    except Exception as error:
        logging.warning("消息发布未确认（%s）", type(error).__name__)
        confirmed = False

    # broker 已接收、但这里写库失败时可能重发；worker 的步骤身份负责去重。
    await asyncio.to_thread(markPublished, engine, row, confirmed)


async def main() -> None:
    config = readConfig()
    if config.brokerUrl is None:
        raise RuntimeError("请先配置 brokerUrl")
    engine = createDatabase(config)
    execution = GenerationExecution(engine, config)
    broker = None
    try:
        await asyncio.to_thread(requireSchema, engine)
        while True:
            try:
                await asyncio.to_thread(execution.reconcileJobs)
                if broker is None or broker.connection.is_closed or broker.channel.is_closed:
                    if broker is not None:
                        await broker.connection.close()
                    broker = await openQueue(config)
                    logging.info("发布器已连接队列")

                rows = await asyncio.to_thread(claimOutbox, engine)
                pendingPublishes = []
                for row in rows:
                    pendingPublishes.append(publishStep(engine, broker.exchange, row))
                # gather 并发等待本批发布；* 把列表展开成多个位置参数。
                await asyncio.gather(*pendingPublishes)
                await asyncio.sleep(1)
            except Exception as error:
                logging.warning("发布器暂缓（%s）", type(error).__name__)
                if broker is not None:
                    await broker.connection.close()
                    broker = None
                await asyncio.sleep(2)
    finally:
        if broker is not None:
            await broker.connection.close()
        await asyncio.to_thread(engine.dispose)
        logging.info("发布器已关闭队列连接与数据库池")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("aio_pika").setLevel(logging.CRITICAL)
    logging.getLogger("aiormq").setLevel(logging.CRITICAL)
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
    except Exception as error:
        raise SystemExit(f"发布器启动失败（{type(error).__name__}），请检查配置与迁移") from None
