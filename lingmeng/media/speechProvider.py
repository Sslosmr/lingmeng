"""DeepSeek 语音合成。收到明确的成功事件后才保存完整 WAV。"""

import asyncio
import json
import os
import shutil
import tempfile
import wave
from pathlib import Path
from urllib.parse import urlencode

from websockets.asyncio.client import connect
from websockets.exceptions import InvalidHandshake, InvalidStatus

from lingmeng.media.audioModel import speechApiKey, speechEndpoint
from lingmeng.config import ApiConfig
from lingmeng.generation.generationState import StoredResult
from lingmeng.media.media import MediaError, publishAudioVideo
from lingmeng.nodes.audioGenerationNode import SpeechConfig


class SpeechProvider:
    def __init__(self, config: ApiConfig) -> None:
        self.config = config

    async def submit(self, job: dict) -> StoredResult:
        key = speechApiKey(self.config)
        if key is None:
            raise MediaError("failed", "providerKeyMissing", "请先配置 DeepSeek TTS 密钥")
        probePath = self.config.mediaProbePath or shutil.which("ffprobe")
        if not probePath or not Path(probePath).is_file():
            raise MediaError("failed", "mediaProbeUnavailable", "请先安装 ffprobe 或配置 mediaProbePath")

        snapshot = job["inputSnapshot"]
        config = SpeechConfig.model_validate(snapshot["config"])
        root = (self.config.dataDirectory / "media").resolve()
        directory = (root / str(job["projectId"]) / str(job["id"])).resolve()
        if not directory.is_relative_to(root):
            raise MediaError("failed", "mediaPathDenied", "语音存储目录越界")
        directory.mkdir(parents=True, exist_ok=True)
        descriptor, filename = tempfile.mkstemp(prefix="pending", dir=directory)
        temporary = Path(filename)
        try:
            with os.fdopen(descriptor, "wb") as output:
                with wave.open(output, "wb") as wav:
                    wav.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
                    await self.writeSpeech(snapshot["speechText"], config.voice, key.get_secret_value(), wav)
                output.flush()
                await asyncio.to_thread(os.fsync, output.fileno())
            try:
                asset = await asyncio.to_thread(publishAudioVideo, temporary, root, job, "audio/wav", Path(probePath))
            except (MediaError, OSError):
                raise MediaError("verification", "speechSaveFailed", "语音合成已结束，保存失败，请核实原请求") from None
            return {"kind": "stored", "asset": asset}
        finally:
            temporary.unlink(missing_ok=True)

    async def writeSpeech(self, text: str, voice: str, apiKey: str, wav: wave.Wave_write) -> None:
        query = urlencode({"voice_id": voice, "format": "pcm", "filter_markdown": "true"})
        sent = False
        try:
            async with connect(f"{speechEndpoint}?{query}", additional_headers={"Authorization": "Bearer " + apiKey},
                               host="api.deepseek.com", proxy=None, max_size=1048576) as socket:
                sent = True
                await socket.send(json.dumps({"event": "text", "text": text}, ensure_ascii=False, separators=(",", ":")))
                await socket.send('{"event":"finish_text"}')
                size = 0
                while True:
                    frame = await asyncio.wait_for(socket.recv(), timeout=90)
                    if isinstance(frame, bytes):
                        size += len(frame)
                        if size > 30 * 60 * 24000 * 2:
                            raise MediaError("verification", "speechOutputTooLong", "语音超过 30 分钟的输出上限")
                        wav.writeframesraw(frame)
                        continue
                    event = json.loads(frame)
                    if not isinstance(event, dict) or event.get("event") != "finish":
                        continue
                    code = event.get("code")
                    if code in {"invalid_input", "content_filter"}:
                        raise MediaError("failed", "speechInputRejected", "DeepSeek 拒绝朗读这段正文，请检查内容")
                    if code != "success" or not size or size % 2:
                        raise MediaError("verification", "speechIncomplete", "DeepSeek 未返回完整语音，请核实原请求")
                    return
        except InvalidStatus as error:
            status = error.response.status_code
            if not sent and status in {429, 503}:
                raise MediaError("retry", "speechBusy", "DeepSeek 语音服务繁忙，等待重试") from None
            raise MediaError("failed", "speechConnectionRejected", "DeepSeek 拒绝连接，请核对密钥及服务状态") from None
        except (OSError, InvalidHandshake, TimeoutError):
            kind = "verification" if sent else "retry"
            raise MediaError(kind, "speechConnectionInterrupted", "DeepSeek 语音连接中断") from None
