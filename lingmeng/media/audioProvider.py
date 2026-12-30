"""Flow Music 生成、编辑和归档协议。"""

import hashlib
import os
import re
from pathlib import Path
from typing import Annotated
from urllib.parse import urlsplit
from zipfile import BadZipFile, ZipFile

from pydantic import BaseModel, ConfigDict, Field, StrictStr, ValidationError

from lingmeng.generation.generationState import AcceptedResult
from lingmeng.media.media import ApimartProvider, MediaError, publishAudioVideo
from lingmeng.media.mediaInspection import canonicalMime
from lingmeng.nodes.audioGenerationNode import AudioGenerationConfig, MusicConvert, MusicCover, MusicEditConfig, MusicExtend, MusicReplace


class MusicResult(BaseModel):
    # 供应商会返回封面、歌词等额外字段；此处只校验本次需要的输出契约。
    model_config = ConfigDict(extra="ignore", hide_input_in_errors=True)

    clipId: Annotated[StrictStr, Field(alias="clip_id", pattern=r"^[a-zA-Z0-9_-]{1,200}$")]
    audioUrl: Annotated[StrictStr | None, Field(alias="audio_url", max_length=8192)] = None
    wavUrl: Annotated[StrictStr | None, Field(alias="wav_url", max_length=8192)] = None
    fileUrl: Annotated[StrictStr | None, Field(alias="file_url", max_length=8192)] = None
    url: Annotated[StrictStr | None, Field(max_length=8192)] = None
    mimeType: StrictStr | None = Field(default=None, alias="mime_type")


class AudioProvider(ApimartProvider):
    outputField = "music"
    taskPath = "music/tasks"
    maxBytes = 104857600

    async def submit(self, job: dict) -> AcceptedResult:
        snapshot = job["inputSnapshot"]
        if "musicSource" in snapshot:
            config = MusicEditConfig.model_validate(snapshot["config"])
            path, body = musicEditRequest(config, snapshot["musicSource"]["clipId"])
        else:
            path, body = "music/generations", self.generationBody(snapshot)
        response = await self.request("POST", path, body)
        entries = response.get("data")
        taskId = None
        if isinstance(entries, list) and len(entries) == 1 and isinstance(entries[0], dict):
            taskId = entries[0].get("task_id")
        if not isinstance(taskId, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,200}", taskId):
            raise MediaError("verification", "taskIdMissing", "提交响应没有可用任务身份，禁止自动重新生成")
        return {"kind": "accepted", "taskId": taskId}

    def generationBody(self, snapshot: dict) -> dict:
        config = AudioGenerationConfig.model_validate(snapshot["config"])
        if config.model is None:
            raise MediaError("failed", "providerModelMissing", "持久输入缺少音乐模型")
        body = {"model": config.model.modelId, "length": config.length}
        if snapshot["soundPrompt"]:
            body["sound_prompt"] = snapshot["soundPrompt"]
        if snapshot["lyrics"]:
            body["lyrics"] = snapshot["lyrics"]
        if config.title.strip():
            body["title"] = config.title.strip()
        if config.bpm is not None:
            # 官方接口的 BPM 为字符串；界面和业务模型使用整数，传输时才转换。
            body["bpm"] = str(config.bpm)
        if config.seed:
            body["seed"] = config.seed
        return body

    def readResult(self, job: dict, providerResult: object) -> dict:
        if not isinstance(providerResult, dict):
            raise MediaError("retry", "providerOutputMissing", "原音乐任务已完成，等待可保存的结果")
        entries = providerResult.get("music")
        if not isinstance(entries, list) or len(entries) != 1:
            raise MediaError("verification", "providerOutputInvalid", "原音乐任务的产物数量与单曲契约不符")
        try:
            music = MusicResult.model_validate(entries[0])
        except ValidationError:
            raise MediaError("verification", "providerOutputInvalid", "原音乐任务缺少有效 clip 身份或音频字段") from None
        snapshot = job["inputSnapshot"]
        edit = snapshot["config"].get("edit") if "musicSource" in snapshot else None
        if edit and edit["action"] in {"convert", "stems"} and music.clipId != snapshot["musicSource"]["clipId"]:
            raise MediaError("verification", "providerClipChanged", "供应商返回的源曲身份不一致")
        previous = job.get("providerResult")
        if previous and previous.get("clipId") != music.clipId:
            raise MediaError("verification", "providerClipChanged", "查询原任务时音乐 clip 身份发生变化，保留原结果待核实")
        if edit and edit["action"] == "stems":
            url = music.fileUrl or music.url
            if not url:
                raise MediaError("retry", "providerOutputMissing", "分轨结果缺少 ZIP 下载地址")
            return {"url": url, "mimeType": "application/zip", "clipId": music.clipId}
        url = music.audioUrl or music.url
        mimeType = canonicalMime(music.mimeType or "")
        if not url:
            url = music.wavUrl
            mimeType = "audio/wav"
        if not url:
            raise MediaError("retry", "providerOutputMissing", "原任务已完成，但没有可保存的音频地址")
        if not mimeType:
            extension = Path(urlsplit(url).path).suffix.lower()
            mimeType = {".mp3": "audio/mpeg", ".wav": "audio/wav", ".m4a": "audio/mp4"}.get(extension, "audio/mp4")
        if mimeType not in {"audio/mpeg", "audio/wav", "audio/mp4"}:
            raise MediaError("verification", "providerAudioFormatUnsupported", "原任务返回当前未接入的音频格式")
        if edit and edit["action"] == "convert" and mimeType != {"mp3": "audio/mpeg", "wav": "audio/wav"}[edit["format"]]:
            raise MediaError("verification", "providerAudioFormatUnsupported", "转出结果与请求格式不一致")
        return {"url": url, "mimeType": mimeType, "clipId": music.clipId}

    def publishResult(self, temporary: Path, root: Path, job: dict) -> dict:
        if job["providerResult"]["mimeType"] == "application/zip":
            return publishStems(temporary, root, job)
        return publishAudioVideo(temporary, root, job, job["providerResult"]["mimeType"], self.config.mediaProbePath)


def musicEditRequest(config: MusicEditConfig, clipId: str) -> tuple[str, dict]:
    edit = config.edit
    body = {"model": "flowmusic", "clip_id": clipId}
    suffix = {"extend": "extendFlowMusic", "cover": "coverFlowMusic", "replace": "replaceFlowMusic",
              "convert": "downloadAudioFlowMusic", "stems": "stemsFlowMusic"}[edit.action]
    if isinstance(edit, MusicExtend):
        body.update(instruction=edit.instruction.strip(), extend_from_s=edit.start, extend_s=edit.length)
    elif isinstance(edit, MusicCover):
        body.update(instruction=edit.instruction.strip(), strength=edit.strength)
    elif isinstance(edit, MusicReplace):
        body.update(instruction=edit.instruction.strip(), start_s=edit.start, end_s=edit.end)
    elif isinstance(edit, MusicConvert):
        body["format"] = edit.format
    return f"music/generations/{suffix}", body


def publishStems(temporary: Path, root: Path, job: dict) -> dict:
    # 只校验归档目录并原样存档，服务端从不解压供应商文件。
    try:
        with ZipFile(temporary) as archive:
            if not any(not entry.is_dir() and entry.file_size > 0 for entry in archive.infolist()):
                raise BadZipFile("empty")
    except BadZipFile:
        raise MediaError("verification", "providerArchiveInvalid", "供应商分轨结果不是可用 ZIP") from None
    target = temporary.parent / f"{job['plannedAssetId']}.{job['executionToken']}.zip"
    if not target.resolve().is_relative_to(root / str(job["projectId"])):
        raise MediaError("verification", "mediaPathDenied", "分轨归档位置越界")
    with temporary.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    os.link(temporary, target)
    return {"mimeType": "application/zip", "storageKey": target.relative_to(root).as_posix(),
            "byteSize": target.stat().st_size, "sha256": digest}
