"""投递记录的数据库操作：登记、领取、确认、阻塞和补投。

接收 Connection 的函数加入调用方事务；接收 Engine 的函数自己完成短事务。
本模块不连接 RabbitMQ，不决定任务的业务状态。
"""

from datetime import datetime, timedelta
from uuid import UUID, uuid4

from sqlalchemy import and_, func, or_, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.engine import Connection, Engine

from lingmeng.generation.generationState import terminalStates
from lingmeng.models import generationJobs, taskOutbox
from lingmeng.schemas import safeInteger


def readDispatch(connection: Connection, job: dict) -> dict | None:
    query = select(
        taskOutbox.c.id, taskOutbox.c.publishStatus,
        taskOutbox.c.errorCode, taskOutbox.c.errorMessage,
    ).where(taskOutbox.c.jobId == job["id"], taskOutbox.c.stepVersion == job["stepVersion"])
    row = connection.execute(query).mappings().first()
    if row is None:
        return None
    return {**dict(row), "id": str(row["id"])}


def lockOutbox(
    connection: Connection, jobId: UUID, stepVersion: int, outboxId: UUID | None = None,
) -> dict | None:
    query = select(taskOutbox).where(
        taskOutbox.c.jobId == jobId, taskOutbox.c.stepVersion == stepVersion,
    )
    if outboxId is not None:
        query = query.where(taskOutbox.c.id == outboxId)
    row = connection.execute(query.with_for_update()).mappings().first()
    return dict(row) if row is not None else None


def addOutbox(connection: Connection, job: dict) -> None:
    """记录待发布动作；事务提交后发布器才会把它发送给 RabbitMQ。"""
    statement = (
        insert(taskOutbox)
        .values(
            id=uuid4(),
            jobId=job["id"],
            stepVersion=job["stepVersion"],
            action=job["nextAction"],
            availableAt=job["nextRunAt"],
            retryAt=job["nextRunAt"],
        )
        .on_conflict_do_nothing()
    )
    connection.execute(statement)


def deferOutbox(connection: Connection, outboxId: UUID, due: datetime) -> None:
    """提前到达的消息按原执行时间再投递，保留已有发布诊断。"""
    connection.execute(update(taskOutbox).where(taskOutbox.c.id == outboxId).values(
        publishStatus="pending", retryAt=due,
    ))


def unblockOutbox(connection: Connection, outboxId: UUID, now: datetime) -> None:
    """业务层已核准人工补投；只解除原记录阻塞，不创建新步骤。"""
    connection.execute(update(taskOutbox).where(taskOutbox.c.id == outboxId).values(
        publishStatus="pending", retryAt=now, publishToken=None, publishLeaseUntil=None,
        errorCode=None, errorMessage=None,
    ))


def recoverOutbox(connection: Connection, job: dict, now: datetime) -> None:
    """业务层已排除有效执行租约；补齐记录，重投超过 30 秒未推进的原步骤。"""
    addOutbox(connection, job)
    connection.execute(update(taskOutbox).where(
        taskOutbox.c.jobId == job["id"],
        taskOutbox.c.stepVersion == job["stepVersion"],
        taskOutbox.c.publishStatus == "published",
        taskOutbox.c.publishedAt < now - timedelta(seconds=30),
    ).values(
        publishStatus="pending", retryAt=now, publishToken=None, publishLeaseUntil=None,
    ))


def claimOutbox(engine: Engine) -> list[dict]:
    """在短事务中领取最多 20 条待发布记录，网络发布发生在事务之外。"""
    with engine.begin() as connection:
        now = connection.scalar(select(func.now()))
        # or_/and_ 构造 SQL 条件，不能替换成 Python 的 or/and。
        publishable = or_(
            taskOutbox.c.publishStatus == "pending",
            and_(
                taskOutbox.c.publishStatus == "publishing",
                taskOutbox.c.publishLeaseUntil <= now,
            ),
        )
        query = (
            select(taskOutbox)
            .join(generationJobs)
            .where(
                generationJobs.c.status.not_in(terminalStates),
                taskOutbox.c.stepVersion == generationJobs.c.stepVersion,
                taskOutbox.c.action == generationJobs.c.nextAction,
                taskOutbox.c.availableAt <= now,
                taskOutbox.c.retryAt <= now,
                publishable,
            )
            .order_by(taskOutbox.c.retryAt)
            .limit(20)
            .with_for_update(of=taskOutbox, skip_locked=True)
        )
        rows = connection.execute(query).mappings().all()
        claimed = []
        for row in rows:
            token = uuid4()
            statement = (
                update(taskOutbox)
                .where(taskOutbox.c.id == row["id"])
                .values(
                    publishStatus="publishing",
                    publishToken=token,
                    publishLeaseUntil=now + timedelta(seconds=30),
                    attempts=taskOutbox.c.attempts + 1,
                    updatedAt=now,
                )
            )
            connection.execute(statement)
            claimedRow = dict(row)
            claimedRow["publishToken"] = token
            claimed.append(claimedRow)
        return claimed


def markPublished(engine: Engine, row: dict, success: bool) -> None:
    """只有仍持有发布租约的发布者才能更新记录；迟到的确认不能覆盖新发布者。"""
    with engine.begin() as connection:
        now = connection.scalar(select(func.now()))
        values = {
            "publishStatus": "pending",
            "publishToken": None,
            "publishLeaseUntil": None,
            "publishedAt": None,
            "retryAt": now + timedelta(seconds=2),
            "updatedAt": now,
            "errorCode": "publishUnconfirmed",
            "errorMessage": "消息未获得肯定发布确认",
        }
        if success:
            values["publishStatus"] = "published"
            values["publishedAt"] = now
            values["errorCode"] = None
            values["errorMessage"] = None
        statement = (
            update(taskOutbox)
            .where(
                taskOutbox.c.id == row["id"],
                taskOutbox.c.publishToken == row["publishToken"],
                taskOutbox.c.publishStatus == "publishing",
                taskOutbox.c.publishLeaseUntil > now,
            )
            .values(**values)
        )
        connection.execute(statement)


def blockMessage(engine: Engine, raw: object, messageId: str | None) -> None:
    """无效消息只有能对应本地身份时才标记阻塞，避免改动无关 outbox。"""
    if not isinstance(raw, dict):
        return
    try:
        outboxId = UUID(raw["outboxId"])
        jobId = UUID(raw["jobId"])
        if (
            messageId != str(outboxId)
            or type(raw["stepVersion"]) is not int
            or not 1 <= raw["stepVersion"] <= safeInteger
        ):
            return
    except (ValueError, TypeError, KeyError, AttributeError):
        return
    with engine.begin() as connection:
        statement = (
            update(taskOutbox)
            .where(
                taskOutbox.c.id == outboxId,
                taskOutbox.c.jobId == jobId,
                taskOutbox.c.stepVersion == raw["stepVersion"],
            )
            .values(
                publishStatus="blocked",
                publishToken=None,
                publishLeaseUntil=None,
                errorCode="invalidMessage",
                errorMessage="消息格式、协议或步骤引用不一致",
            )
        )
        connection.execute(statement)
