"""音视频素材探测：只处理本地暂存文件，不接受前端传入的命令或路径。"""

import json
import math
import shutil
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from lingmeng.apiErrors import ApiError


mediaMimeAliases = {
    "audio/mp3": "audio/mpeg",
    "audio/x-wav": "audio/wav",
    "audio/wave": "audio/wav",
    "audio/vnd.wave": "audio/wav",
    "audio/x-m4a": "audio/mp4",
}
mediaFormats = {
    "video/mp4": "mov",
    "video/webm": "matroska",
    "audio/mpeg": "mp3",
    "audio/wav": "wav",
    "audio/mp4": "mov",
}


@dataclass
class AudioVideoInfo:
    """明确列出持久化字段，阅读者不用猜测探测字典中可能有哪些键。"""

    extension: str
    mediaType: str
    mimeType: str
    width: int | None
    height: int | None
    duration: float
    videoCodec: str | None
    audioCodec: str | None
    sampleRate: int | None
    channels: int | None


def canonicalMime(value: str) -> str:
    return mediaMimeAliases.get(value, value)


def requireContainer(path: Path, mimeType: str) -> None:
    """先匹配容器头，再强制使用对应解封装器，拒绝把播放列表当成本地媒体打开。"""
    with path.open("rb") as source:
        header = source.read(4096)
    valid = False
    if mimeType in {"video/mp4", "audio/mp4"}:
        valid = header[4:8] == b"ftyp"
    elif mimeType == "video/webm":
        valid = header.startswith(b"\x1a\x45\xdf\xa3") and b"\x42\x82\x84webm" in header
    elif mimeType == "audio/wav":
        valid = header.startswith(b"RIFF") and header[8:12] == b"WAVE"
    elif mimeType == "audio/mpeg":
        valid = header.startswith(b"ID3") or len(header) >= 2 and header[0] == 255 and header[1] & 224 == 224
    if not valid:
        raise ApiError(422, "mediaMimeMismatch", "声明的媒体类型与文件实际容器不一致")


def inspectAudioVideo(path: Path, mimeType: str, probePath: Path | None) -> AudioVideoInfo:
    try:
        return readMediaInfo(probeAudioVideo(path, mimeType, probePath), mimeType)
    except (ValueError, TypeError, KeyError):
        raise ApiError(422, "mediaProbeFailed", "文件无法识别为受支持的音视频素材") from None


def probeAudioVideo(path: Path, mimeType: str, probePath: Path | None) -> dict:
    requireContainer(path, mimeType)
    executable = str(probePath) if probePath is not None else shutil.which("ffprobe")
    if not executable:
        raise ApiError(503, "mediaProbeUnavailable", "请安装 ffprobe 或配置 mediaProbePath 后上传音视频")
    arguments = [
        executable, "-v", "error", "-protocol_whitelist", "file",
        "-f", mediaFormats[mimeType],
        "-show_entries",
        "format=format_name,duration:stream=codec_type,codec_name,width,height,sample_rate,channels,duration,avg_frame_rate:stream_disposition=attached_pic",
        "-of", "json", str(path),
    ]
    if mediaFormats[mimeType] == "mov":
        # MP4 的外部轨道引用保持关闭，探测不能打开上传文件之外的内容。
        arguments[1:1] = ["-enable_drefs", "0", "-use_absolute_path", "0"]
    # 不启动 shell；超时会终止子进程，Windows 后台探测也不弹出窗口。
    try:
        result = subprocess.run(
            arguments, capture_output=True, check=True, timeout=20,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if len(result.stdout) > 1048576:
            raise ValueError("探测结果超出限制")
        return json.loads(result.stdout)
    except FileNotFoundError:
        raise ApiError(503, "mediaProbeUnavailable", "ffprobe 不可用，请检查 mediaProbePath") from None
    except (subprocess.SubprocessError, OSError, ValueError, TypeError, KeyError):
        raise ApiError(422, "mediaProbeFailed", "文件无法识别为受支持的音视频素材") from None


def requireReferenceFrameRate(path: Path, probePath: Path | None) -> None:
    result = probeAudioVideo(path, "video/mp4", probePath)
    try:
        video = next(stream for stream in result["streams"] if stream.get("codec_type") == "video" and not stream.get("disposition", {}).get("attached_pic"))
        rate = Fraction(video["avg_frame_rate"])
        if Fraction("23.976") <= rate <= 60:
            return
    except (StopIteration, KeyError, ValueError, TypeError, ZeroDivisionError):
        pass
    raise ApiError(422, "referenceFrameRateInvalid", "参考视频帧率须为 23.976～60 fps")


def readMediaInfo(details: dict, mimeType: str) -> AudioVideoInfo:
    streams = details["streams"]
    if not isinstance(streams, list) or not streams or len(streams) > 8:
        raise ApiError(422, "mediaStreamsInvalid", "媒体轨道数量无效或超过 8 条")
    videos = []
    audios = []
    for stream in streams:
        if stream.get("disposition", {}).get("attached_pic") == 1:
            continue
        if stream.get("codec_type") == "video":
            videos.append(stream)
        elif stream.get("codec_type") == "audio":
            audios.append(stream)
    isVideo = mimeType.startswith("video/")
    if isVideo:
        validTracks = len(videos) == 1 and len(audios) <= 1
    else:
        validTracks = not videos and len(audios) == 1
    if not validTracks:
        raise ApiError(422, "mediaStreamsInvalid", "视频须有一条画面轨和至多一条音轨，音频须只有一条音轨")

    duration = float(details["format"]["duration"])
    if not math.isfinite(duration) or not 0 < duration <= 3600:
        raise ApiError(422, "mediaDurationInvalid", "素材时长须大于 0 且不超过 60 分钟")
    video = videos[0] if videos else None
    audio = audios[0] if audios else None
    videoCodec = video["codec_name"] if video else None
    audioCodec = audio["codec_name"] if audio else None
    allowedVideo = {"video/mp4": {"h264"}, "video/webm": {"vp8", "vp9"}}
    allowedAudio = {
        "video/mp4": {"aac"}, "video/webm": {"opus", "vorbis"},
        "audio/mpeg": {"mp3"}, "audio/mp4": {"aac"},
        "audio/wav": {"pcm_u8", "pcm_s16le", "pcm_s24le", "pcm_s32le", "pcm_f32le"},
    }
    if video is not None and videoCodec not in allowedVideo[mimeType]:
        raise ApiError(422, "mediaCodecUnsupported", "MP4 视频只支持 H.264，WebM 只支持 VP8/VP9")
    if audio is not None and audioCodec not in allowedAudio[mimeType]:
        raise ApiError(422, "mediaCodecUnsupported", "音频编码不在当前浏览器素材支持范围内")
    width = int(video["width"]) if video else None
    height = int(video["height"]) if video else None
    if video is not None and (width <= 0 or height <= 0 or width * height > 40000000):
        raise ApiError(422, "mediaDimensionsInvalid", "视频画面尺寸无效或超过 4000 万像素")
    sampleRate = int(audio["sample_rate"]) if audio else None
    channels = int(audio["channels"]) if audio else None
    if audio is not None and (not 8000 <= sampleRate <= 192000 or not 1 <= channels <= 8):
        raise ApiError(422, "mediaAudioInvalid", "音频须为 8–192 kHz、1–8 声道")
    extensions = {"video/mp4": "mp4", "video/webm": "webm", "audio/mpeg": "mp3", "audio/wav": "wav", "audio/mp4": "m4a"}
    return AudioVideoInfo(
        extension=extensions[mimeType], mediaType="video" if isVideo else "audio", mimeType=mimeType,
        width=width, height=height, duration=duration, videoCodec=videoCodec,
        audioCodec=audioCodec, sampleRate=sampleRate, channels=channels,
    )
