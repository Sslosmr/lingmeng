"""数据库画布的受控 FFmpeg 操作，输入与临时输出均位于本地素材目录。"""

import hashlib
import os
import shutil
import subprocess
from dataclasses import asdict
from pathlib import Path

from lingmeng.apiErrors import ApiError
from lingmeng.config import ApiConfig
from lingmeng.media.mediaInspection import inspectAudioVideo, mediaFormats, requireContainer
from lingmeng.schemas import AudioClipEdit, MediaEdited


mediaEditMaxBytes = 104857600


def sourceMediaPath(root: Path, asset: dict) -> Path:
    projectRoot = root / str(asset["projectId"])
    path = (root / asset["storageKey"]).resolve()
    if not path.is_relative_to(projectRoot) or not path.is_file():
        raise ApiError(404, "resourceNotFound", "原素材文件不可用")
    if path.stat().st_size != asset["byteSize"]:
        raise ApiError(409, "sourceMediaChanged", "原素材文件内容已变化")
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != asset["sha256"]:
            raise ApiError(409, "sourceMediaChanged", "原素材文件内容已变化")
    requireContainer(path, asset["mimeType"])
    return path


def renderMediaEdit(config: ApiConfig, source: Path, asset: dict, request: MediaEdited, directory: Path) -> list[tuple[Path, dict]]:
    executable = str(config.agentFfmpegPath) if config.agentFfmpegPath else shutil.which("ffmpeg")
    if not executable or not (config.mediaProbePath or shutil.which("ffprobe")):
        raise ApiError(424, "mediaToolsUnavailable", "请安装 FFmpeg 和 ffprobe，或检查后端的可执行文件配置")
    edit = request.edit
    duration = asset["duration"]
    if edit.action in {"extractAudio", "separate"} and not asset["audioCodec"]:
        raise ApiError(422, "audioTrackMissing", "该视频没有音轨")
    if edit.action == "trim" and (edit.start >= duration or edit.end > duration + 0.02):
        raise ApiError(422, "mediaRangeInvalid", "视频结束时间不能超过原素材时长")
    if edit.action == "clip" and (any(part.start >= duration or part.end > duration + 0.02 for part in edit.segments)
                                  or sum(part.end - part.start for part in edit.segments) > 3600):
        raise ApiError(422, "mediaRangeInvalid", "截取片段须在原素材时长内，输出不得超过 60 分钟")
    if edit.action == "speed" and duration / edit.speed > 3600:
        raise ApiError(422, "mediaRangeInvalid", "变速后的音频不能超过 60 分钟")

    arguments = [executable, "-hide_banner", "-nostdin", "-loglevel", "error", "-xerror", "-n",
                 "-filter_threads", "2", "-filter_complex_threads", "2", "-protocol_whitelist", "file",
                 "-f", mediaFormats[asset["mimeType"]], "-threads", "2"]
    if mediaFormats[asset["mimeType"]] == "mov":
        arguments += ["-enable_drefs", "0", "-use_absolute_path", "0"]
    if edit.action == "trim":
        arguments += ["-ss", f"{edit.start:.9f}"]
    arguments += ["-i", str(source)]

    outputs: list[tuple[Path, str]] = []
    outputOptions = ["-map_metadata", "-1", "-map_chapters", "-1", "-movflags", "+faststart", "-fs", str(mediaEditMaxBytes)]
    audioOptions = ["-c:a", "aac", "-b:a", "192k"]
    if edit.action in {"trim", "separate"}:
        video = directory / "video.mp4"
        arguments += ["-map", "0:V:0", "-c:v", "libx264", "-threads", "2", "-preset", "fast", "-crf", "18",
                      "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p"]
        if edit.action == "trim":
            arguments += ["-t", f"{min(edit.end, duration) - edit.start:.9f}", "-map", "0:a:0?", *audioOptions]
        else:
            arguments += ["-an"]
        arguments += [*outputOptions, "-f", "mp4", str(video)]
        outputs.append((video, "video/mp4"))
    if edit.action != "trim":
        audio = directory / "audio.m4a"
        if edit.action == "clip":
            arguments += ["-filter_complex", audioSegments(edit, duration), "-map", "[result]"]
        else:
            arguments += ["-map", "0:a:0"]
        if edit.action == "speed":
            arguments += ["-af", audioTempo(edit.speed)]
        arguments += ["-vn", *audioOptions, *outputOptions, "-f", "ipod", str(audio)]
        outputs.append((audio, "audio/mp4"))

    # ACT: 这是有明确上限的本地短操作。长时间渲染需要独立的可恢复任务。
    try:
        subprocess.run(arguments, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       check=True, timeout=75, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except subprocess.TimeoutExpired:
        raise ApiError(408, "mediaEditTimeout", "处理超过 75 秒，请缩短片段后重试") from None
    except OSError:
        raise ApiError(424, "mediaToolsUnavailable", "无法启动 FFmpeg，请检查后端配置") from None
    except subprocess.CalledProcessError:
        raise ApiError(422, "mediaEditFailed", "FFmpeg 处理失败，请检查原素材、所选范围和编码器") from None

    results = []
    for path, mimeType in outputs:
        if not path.is_file() or path.stat().st_size == 0:
            raise ApiError(422, "mediaEditEmpty", "所选区间没有可导出的媒体内容")
        byteSize = path.stat().st_size
        if byteSize >= mediaEditMaxBytes:
            raise ApiError(413, "mediaEditTooLarge", "处理结果达到 100 MiB 上限，请缩短片段")
        info = asdict(inspectAudioVideo(path, mimeType, config.mediaProbePath))
        del info["extension"]
        with path.open("r+b") as output:
            digest = hashlib.file_digest(output, "sha256").hexdigest()
            os.fsync(output.fileno())
        results.append((path, {**info, "byteSize": byteSize, "sha256": digest}))
    return results


def audioSegments(edit: AudioClipEdit, duration: float) -> str:
    count = len(edit.segments)
    inputs = "".join(f"[source{index}]" for index in range(count))
    filters = [f"[0:a:0]asplit={count}{inputs}"] if count > 1 else []
    for index, part in enumerate(edit.segments):
        source = f"source{index}" if count > 1 else "0:a:0"
        target = f"part{index}" if count > 1 else "result"
        filters.append(f"[{source}]atrim=start={part.start:.9f}:end={min(part.end, duration):.9f},asetpts=PTS-STARTPTS[{target}]")
    if count > 1:
        parts = "".join(f"[part{index}]" for index in range(count))
        filters.append(f"{parts}concat=n={count}:v=0:a=1[result]")
    return ";".join(filters)


def audioTempo(speed: float) -> str:
    # atempo 每级限制在 0.5～2 倍，避免高倍加速直接跳过采样。
    filters = []
    while speed < 0.5:
        filters.append("atempo=0.5")
        speed /= 0.5
    while speed > 2:
        filters.append("atempo=2")
        speed /= 2
    return ",".join([*filters, f"atempo={speed:.9f}"])
