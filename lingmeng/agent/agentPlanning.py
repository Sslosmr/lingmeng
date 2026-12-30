"""模型维护的任务清单与进度投影。"""

from typing import Literal
from uuid import UUID, uuid5

from pydantic import Field

from lingmeng.agent.agentTeams import TeamName
from lingmeng.nodes.nodeModels import DataModel, Name


class PlanItem(DataModel):
    stepId: UUID | None = None
    goal: Name
    completionCondition: Name
    status: Literal["pending", "running", "completed"]


class PlanUpdate(DataModel):
    steps: list[PlanItem] = Field(min_length=1, max_length=8)


def updatePlan(previous: list[dict], request: PlanUpdate, identity: UUID) -> list[dict]:
    if sum(step.status == "running" for step in request.steps) > 1:
        raise ValueError("计划最多同时显示一个进行中的步骤")
    existing = {step["stepId"]: step for step in previous}
    seen: set[str] = set()
    plan = []
    for index, step in enumerate(request.steps):
        if step.stepId is None:
            if step.status == "completed":
                raise ValueError("新增步骤请先标为待办或进行中")
            stepId = str(uuid5(identity, str(index)))
        else:
            stepId = str(step.stepId)
            if stepId not in existing:
                raise ValueError("请保留原有步骤的 ID，新增步骤时省略 stepId")
        if stepId in seen:
            raise ValueError("计划中有重复的步骤 ID")
        seen.add(stepId)
        plan.append({**step.model_dump(mode="json"), "stepId": stepId})
    completed = {step["stepId"]: step for step in previous if step["status"] == "completed"}
    if completed != {step["stepId"]: step for step in plan if step["stepId"] in completed}:
        raise ValueError("已完成的步骤须原样保留，可新增修正步骤")
    if plan == previous:
        raise ValueError("计划未发生变化，请继续执行或交付")
    return plan


def initialPlanningState(requestedMode: str, team: TeamName | None = None) -> dict:
    if team:
        requestedMode = "planned"
    mode = "planned" if requestedMode == "planned" else "direct"
    return {
        "requestedMode": requestedMode, "team": team, "mode": mode, "plan": [],
    }


def planningDto(state: dict, status: str) -> dict:
    runningStatus = {"waiting": "waiting", "paused": "paused", "cancelled": "cancelled", "completed": "pending"}.get(status, "running")
    plan = []
    for step in state.get("plan", []):
        item = dict(step)
        if item["status"] == "running":
            item["status"] = runningStatus
        plan.append(item)
    return {
        "mode": state.get("mode", "direct"), "team": state.get("team"),
        "steps": plan,
        "delegationCount": state.get("delegationCount", 0),
        "subTask": delegationDto(state),
    }


def delegationDto(state: dict) -> dict | None:
    task = state.get("subTask")
    if not task:
        return None
    return {"callId": task["callId"], "role": task["request"]["role"],
            "goal": task["request"]["goal"], "status": task["status"],
            "modelCalls": state["modelCalls"], "toolCalls": state["toolCalls"]}
