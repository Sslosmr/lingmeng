"""MiniMax H3 Max 视频协议及本地 MP4 保存。所有输入都来自已持久化快照。"""

import re
from datetime import datetime, timezone
from pathlib import Path

from lingmeng.generation.generationState import AcceptedResult
from lingmeng.media.media import ApimartProvider, MediaError, publishAudioVideo
from lingmeng.nodes.generationReferences import referencesReady
from lingmeng.nodes.videoGenerationNode import TimedVideoReference, VideoGenerationConfig, VideoImageReference


class VideoProvider(ApimartProvider):
    outputField = "videos"
    maxBytes = 104857600

    async def submit(self, job: dict) -> AcceptedResult:
        snapshot = job["inputSnapshot"]
        if not referencesReady(snapshot, job["preparedReferences"], datetime.now(timezone.utc)):
            raise MediaError("retry", "referenceUrlExpired", "参考素材地址已过期，准备原资源后再提交")
        body = videoRequest(snapshot, job["preparedReferences"])
        response = await self.request("POST", "videos/generations", body)
        entries = response.get("data")
        taskId = None
        if isinstance(entries, list) and len(entries) == 1 and isinstance(entries[0], dict):
            taskId = entries[0].get("task_id")
        if not isinstance(taskId, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,200}", taskId):
            raise MediaError("verification", "taskIdMissing", "提交响应没有可用任务身份，禁止自动重新生成")
        return {"kind": "accepted", "taskId": taskId}

    def publishResult(self, temporary: Path, root: Path, job: dict) -> dict:
        return publishAudioVideo(temporary, root, job, "video/mp4", self.config.mediaProbePath)


def videoRequest(snapshot: dict, preparedReferences: list[dict]) -> dict:
    config = VideoGenerationConfig.model_validate(snapshot["config"])
    if config.model is None:
        raise MediaError("failed", "providerModelMissing", "持久输入缺少视频模型")
    body = {
        "model": config.model.modelId,
        "prompt": snapshot["finalPrompt"],
        "duration": config.duration,
        "resolution": config.resolution,
    }
    if config.mode in {"text", "reference", "mixed"}:
        body["aspect_ratio"] = config.ratio
    for value, prepared in zip(snapshot["mediaReferences"], preparedReferences, strict=True):
        if value["sourceHandle"] != "image":
            if config.mode != "mixed":
                raise MediaError("failed", "invalidReference", "音视频参考只能用于混合参考模式")
            item = TimedVideoReference.model_validate(value)
            body.setdefault(f"{item.sourceHandle}_urls", []).append(prepared["url"])
            continue
        reference = VideoImageReference.model_validate(value)
        if reference.role in {"first_frame", "last_frame"}:
            body[f"{reference.role}_image"] = prepared["url"]
        else:
            body.setdefault("image_urls", []).append(prepared["url"])
    return body
