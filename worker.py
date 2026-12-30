"""RabbitMQ 消费进程。

阅读顺序：processMessage（单条消息）-> executeStep（执行和续租）
-> performStep（一次外部动作）。main 只管理连接、并发和停机。
"""

import asyncio
import json
import logging

from aio_pika import IncomingMessage
from pydantic import ValidationError

from lingmeng.config import readConfig
from lingmeng.database import createDatabase, requireSchema
from lingmeng.generation.generationExecution import GenerationExecution
from lingmeng.generation.generationState import ClaimedStep, ProblemKind, StepResult
from lingmeng.media.media import ImageProvider, MediaError
from lingmeng.media.videoProvider import VideoProvider
from lingmeng.media.audioProvider import AudioProvider
from lingmeng.media.audioModel import listSpeechModels, speechConnectionId
from lingmeng.media.speechProvider import SpeechProvider
from lingmeng.schemas import StepMessage
from lingmeng.generation.taskOutbox import blockMessage
from lingmeng.generation.taskQueue import openQueue


MediaProvider = ImageProvider | VideoProvider | AudioProvider | SpeechProvider


async def processMessage(
    message: IncomingMessage, execution: GenerationExecution, providers: dict[str, MediaProvider],
) -> None:
    """校验 -> 领取 -> 执行并提交 -> ACK；未知持久结果交给原通道重投。"""
    raw = None
    try:
        try:
            if len(message.body) > 2048 or message.content_type != "application/json":
                raise ValueError("消息外壳无效")
            raw = json.loads(message.body)
            parsed = StepMessage.model_validate(raw)
            if message.message_id != str(parsed.outboxId):
                raise ValueError("消息身份无效")
            step = await asyncio.to_thread(execution.claimStep, parsed)
        except (ValidationError, ValueError, UnicodeError):
            await asyncio.to_thread(blockMessage, execution.engine, raw, message.message_id)
            await message.reject(requeue=False)
            logging.warning("已拒绝无效任务消息")
            return

        if step is not None:
            snapshot = step.job["inputSnapshot"]
            provider = providers[speechConnectionId if "speechText" in snapshot else snapshot["nodeType"]]
            await executeStep(execution, provider, step)

        # 结果已提交，或已确认无需执行，才确认原投递。ACK 失败不能重做供应商调用。
        try:
            await message.ack(multiple=False)
        except Exception as error:
            logging.warning("数据库已提交，原投递 ACK 失败（%s）", type(error).__name__)
    except Exception as error:
        logging.warning("步骤持久结果未确认，关闭原通道等待重投（%s）", type(error).__name__)
        try:
            await message.channel.close()
        except Exception:
            pass


async def executeStep(execution: GenerationExecution, provider: MediaProvider, step: ClaimedStep) -> None:
    """外部动作与续租并行；完成时仍在数据库锁内核对执行权。"""
    async def renew() -> None:
        while True:
            await asyncio.sleep(15)
            if not await asyncio.to_thread(execution.renewLease, step):
                raise RuntimeError("执行租约已丢失")

    renewal = asyncio.create_task(renew())
    work = asyncio.create_task(performStep(provider, step))
    try:
        completed, _ = await asyncio.wait({renewal, work}, return_when=asyncio.FIRST_COMPLETED)
        if renewal in completed:
            await renewal
        result = await work
        await asyncio.to_thread(execution.completeStep, step, result)
    finally:
        renewal.cancel()
        work.cancel()
        await asyncio.gather(renewal, work, return_exceptions=True)


async def performStep(provider: MediaProvider, step: ClaimedStep) -> StepResult:
    """只执行已领取的一步；提交超时需要核实，查询和保存超时可重试。"""
    action = step.action
    timeoutSeconds = 30
    errorKind: ProblemKind = "retry"
    if action == "submit":
        timeoutSeconds = 1860 if isinstance(provider, SpeechProvider) else 120
        errorKind = "verification"
    elif action == "prepare":
        timeoutSeconds = 300
    elif action == "persist":
        timeoutSeconds = 300 if isinstance(provider, (VideoProvider, AudioProvider)) else 180
    try:
        async with asyncio.timeout(timeoutSeconds):
            if isinstance(provider, SpeechProvider):
                if action != "submit":
                    raise MediaError("verification", "speechStepUnsupported", "朗读任务只支持原请求合成")
                return await provider.submit(step.job)
            if action == "prepare":
                return await provider.prepareReferences(step.job)
            if action == "submit":
                return await provider.submit(step.job)
            if action in {"query", "verify"}:
                return await provider.query(step.job)
            return await provider.persist(step.job)
    except MediaError as error:
        return error.result
    except TimeoutError:
        return {"kind": errorKind, "code": "stepTimeout", "message": "本次步骤超时"}
    except Exception as error:
        logging.warning("任务执行异常（%s）", type(error).__name__)
        return {"kind": errorKind, "code": "stepInterrupted", "message": "步骤中断，保留原任务恢复"}


async def main() -> None:
    config = readConfig()
    providers: dict[str, MediaProvider] = {}
    if config.mediaApiKey is not None and config.mediaApiKey.get_secret_value().strip():
        providers.update({
            "remote-imageGenerationNode": ImageProvider(config),
            "remote-videoGenerationNode": VideoProvider(config),
            "remote-audioGenerationNode": AudioProvider(config),
        })
    if listSpeechModels(config):
        providers[speechConnectionId] = SpeechProvider(config)
    if not providers or config.brokerUrl is None:
        raise RuntimeError("请配置 brokerUrl 和至少一个媒体供应商凭据")
    engine = createDatabase(config)
    execution = GenerationExecution(engine, config)
    # 一个信号量跨队列重连共用，限制所有在途投递的总执行数。
    semaphore = asyncio.Semaphore(config.workerConcurrency)
    inFlight: set[asyncio.Task] = set()
    broker = None
    consumerTag = None
    stopping = False

    async def process(message: IncomingMessage) -> None:
        async with semaphore:
            if not stopping:
                await processMessage(message, execution, providers)

    def received(message: IncomingMessage) -> None:
        task = asyncio.create_task(process(message))
        inFlight.add(task)

        def finished(completed: asyncio.Task) -> None:
            inFlight.discard(completed)
            if not completed.cancelled() and completed.exception() is not None:
                logging.warning("投递处理结束但未确认（%s）", type(completed.exception()).__name__)
        task.add_done_callback(finished)

    try:
        await asyncio.to_thread(requireSchema, engine)
        while True:
            try:
                broker = await openQueue(config)
                consumerTag = await broker.queue.consume(received, no_ack=False)
                logging.info("worker 已连接，执行并发上限 %s", config.workerConcurrency)
                while not broker.connection.is_closed and not broker.channel.is_closed:
                    await asyncio.sleep(1)
            except Exception as error:
                logging.warning("消费者暂缓重连（%s）", type(error).__name__)
            if broker is not None:
                await broker.connection.close()
                broker = None
            await asyncio.sleep(2)
    finally:
        stopping = True
        logging.info("worker 停止接收，等待 %s 个在途步骤，宽限 30 秒", len(inFlight))
        if broker is not None and consumerTag is not None and not broker.channel.is_closed:
            try:
                await broker.queue.cancel(consumerTag)
            except Exception:
                pass
        if inFlight:
            # 宽限期后取消剩余步骤；不伪造失败终态，重启后由数据库记录恢复。
            _, pending = await asyncio.wait(inFlight, timeout=30)
            for task in pending:
                task.cancel()
            # *pending 将任务集合展开为 gather 的多个位置参数。
            await asyncio.gather(*pending, return_exceptions=True)
        if broker is not None:
            await broker.connection.close()
        for provider in providers.values():
            if not isinstance(provider, SpeechProvider):
                await provider.close()
        await asyncio.to_thread(engine.dispose)
        logging.info("worker 已关闭队列连接、HTTP 客户端与数据库池")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("aio_pika").setLevel(logging.CRITICAL)
    logging.getLogger("aiormq").setLevel(logging.CRITICAL)
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
    except Exception as error:
        raise SystemExit(f"worker 启动失败（{type(error).__name__}），请检查配置、凭据与迁移") from None
