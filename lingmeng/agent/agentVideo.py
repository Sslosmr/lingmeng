"""Agent 的本地视频观察：固定采样请求、可取消抽帧与完整清单发布。"""

import asyncio
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import threading
import time
from fractions import Fraction
from pathlib import Path
from uuid import UUID, uuid4, uuid5

from PIL import Image
from sqlalchemy import select
from sqlalchemy.engine import Engine

from lingmeng.agent.agentSchemas import VideoFrameInput
from lingmeng.apiErrors import ApiError, required
from lingmeng.config import ApiConfig
from lingmeng.media.mediaInspection import mediaFormats, readMediaInfo, requireContainer
from lingmeng.models import assets


def checkProgress(stop: threading.Event, deadline: float) -> None:
    if stop.is_set():
        raise ApiError(409, "videoObservationStopped", "视频抽帧已停止")
    if time.monotonic() >= deadline:
        raise ApiError(408, "videoObservationTimeout", "视频观察处理超过 30 秒，已终止解码进程")


def runProcess(arguments: list[str], stop: threading.Event, deadline: float, allowEmptyFrames: bool = False) -> tuple[bytes, bytes]:
    """有界读取两条管道，取消和超时均 kill + wait，不遗留后台进程。"""
    checkProgress(stop, deadline)
    output = bytearray()
    diagnostic = bytearray()
    overflow = threading.Event()

    def collect(pipe, buffer: bytearray) -> None:
        while True:
            chunk = pipe.read(4096)
            if not chunk:
                return
            if len(buffer) + len(chunk) > 65536:
                overflow.set()
                return
            buffer.extend(chunk)

    try:
        process = subprocess.Popen(
            arguments, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except OSError:
        raise ApiError(503, "videoExecutableUnavailable", "ffmpeg/ffprobe 无法启动，请检查后端配置") from None
    readers = [
        threading.Thread(target=collect, args=(process.stdout, output), daemon=True),
        threading.Thread(target=collect, args=(process.stderr, diagnostic), daemon=True),
    ]
    for reader in readers:
        reader.start()
    try:
        while process.poll() is None:
            checkProgress(stop, deadline)
            if overflow.is_set():
                raise ApiError(422, "videoDiagnosticLimit", "视频处理输出超过 64 KiB 限制")
            try:
                process.wait(timeout=0.1)
            except subprocess.TimeoutExpired:
                pass
        for reader in readers:
            reader.join()
        checkProgress(stop, deadline)
        if overflow.is_set():
            raise ApiError(422, "videoDiagnosticLimit", "视频处理输出超过 64 KiB 限制")
        if process.returncode != 0:
            if allowEmptyFrames and b"No filtered frames for output stream" in diagnostic:
                return bytes(output), bytes(diagnostic)
            raise ApiError(422, "videoDecodeFailed", "视频探测或抽帧失败，文件可能损坏或当前 FFmpeg 不支持")
        return bytes(output), bytes(diagnostic)
    finally:
        if process.poll() is None:
            process.kill()
        process.wait()
        for reader in readers:
            reader.join()
        process.stdout.close()
        process.stderr.close()


async def videoOperation(function, *arguments):
    stop = threading.Event()
    work = asyncio.create_task(asyncio.to_thread(function, *arguments, stop, time.monotonic() + 30))
    try:
        return await asyncio.shield(work)
    except asyncio.CancelledError:
        stop.set()
        # 等待所属线程终止、回收进程后，Agent 才能释放执行槽。
        await asyncio.gather(work, return_exceptions=True)
        raise


def executablePath(configured: Path | None, name: str) -> str:
    if configured is not None and configured.is_file():
        return str(configured)
    found = shutil.which(name)
    if not found:
        raise ApiError(503, "videoExecutableUnavailable", f"缺少 {name}，请配置或安装对应程序")
    return found


def executableVersion(path: str, stop: threading.Event, deadline: float) -> str:
    output, _ = runProcess([path, "-version"], stop, deadline)
    return output.decode("utf-8", errors="replace").splitlines()[0]


def videoSource(engine: Engine, config: ApiConfig, projectId: UUID, assetId: UUID, stop: threading.Event, deadline: float) -> tuple[dict, Path]:
    with engine.connect() as connection:
        asset = dict(required(connection.execute(select(assets).where(
            assets.c.id == assetId, assets.c.projectId == projectId,
        )).mappings().first()))
    if asset["mediaType"] != "video" or asset["mimeType"] not in {"video/mp4", "video/webm"}:
        raise ApiError(422, "unsupportedVideo", "视频观察只支持 MP4/WebM 视频资源")
    root = (config.dataDirectory / "media").resolve()
    path = (root / asset["storageKey"]).resolve()
    projectRoot = (root / str(projectId)).resolve()
    if not projectRoot.is_relative_to(root) or not path.is_relative_to(projectRoot) or not path.is_file():
        raise ApiError(404, "videoMissing", f"原视频 {assetId} 不可用")
    if path.stat().st_size != asset["byteSize"] or path.stat().st_size > 104857600:
        raise ApiError(409, "videoChanged", "原视频大小不匹配或超过 100 MiB")
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(65536):
            checkProgress(stop, deadline)
            digest.update(chunk)
    if digest.hexdigest() != asset["sha256"]:
        raise ApiError(409, "videoChanged", "原视频内容校验失败")
    requireContainer(path, asset["mimeType"])
    return asset, path


def inputArguments(mimeType: str) -> list[str]:
    arguments = ["-protocol_whitelist", "file", "-f", mediaFormats[mimeType]]
    if mimeType == "video/mp4":
        arguments.extend(["-enable_drefs", "0", "-use_absolute_path", "0"])
    return arguments


def prepareRequest(engine: Engine, config: ApiConfig, projectId: UUID, arguments: dict, stop: threading.Event, deadline: float) -> dict:
    if not config.agentSupportsImages:
        raise ApiError(422, "visionUnavailable", "视频帧观察需要当前主模型支持图片输入")
    selection = VideoFrameInput.model_validate(arguments)
    asset, path = videoSource(engine, config, projectId, selection.assetId, stop, deadline)
    ffmpeg = executablePath(config.agentFfmpegPath, "ffmpeg")
    ffprobe = executablePath(config.mediaProbePath, "ffprobe")
    ffmpegVersion = executableVersion(ffmpeg, stop, deadline)
    probeVersion = executableVersion(ffprobe, stop, deadline)
    output, _ = runProcess([
        ffprobe, "-v", "error", *inputArguments(asset["mimeType"]),
        "-show_streams", "-show_format", "-of", "json", str(path),
    ], stop, deadline)
    try:
        details = json.loads(output)
        readMediaInfo(details, asset["mimeType"])
        video = next(stream for stream in details["streams"] if stream["codec_type"] == "video" and stream.get("disposition", {}).get("attached_pic") != 1)
        timeBase = Fraction(video["time_base"])
        start = Fraction(video.get("start_time", "0"))
        if video.get("start_pts") is not None:
            start = int(video["start_pts"]) * timeBase
        duration = float(video.get("duration", details["format"]["duration"]))
        if video.get("duration_ts") is not None:
            duration = float(int(video["duration_ts"]) * timeBase)
        if not math.isfinite(duration) or not 0 < duration <= 3600 or timeBase <= 0:
            raise ValueError("视频时间范围无效")
    except (ValueError, TypeError, KeyError, StopIteration, ZeroDivisionError):
        raise ApiError(422, "videoTimingInvalid", "无法确定视频的起点、时长或时间基准") from None
    requested = selection.timestampsSeconds
    sampling = {"mode": "timestamps"}
    if requested is None:
        begin = selection.startSeconds or 0.0
        end = selection.endSeconds
        if end is None:
            end = duration
        if not 0 <= begin < end <= duration:
            raise ApiError(422, "invalidVideoRange", "视频区间必须满足 0 <= start < end <= duration")
        count = selection.count or (3 if selection.referenceAssetId else 4)
        requested = []
        for index in range(count):
            requested.append(begin + (end - begin) * (index + 0.5) / count)
        sampling = {"mode": "range", "startSeconds": begin, "endSeconds": end, "count": count}
    for second in requested:
        if not 0 <= second < duration:
            raise ApiError(422, "invalidVideoTimestamp", "时间点必须满足 0 <= t < duration")
    request = {
        "projectId": str(projectId), "assetId": str(selection.assetId), "sourceHash": asset["sha256"],
        "mimeType": asset["mimeType"], "duration": duration, "streamIndex": video["index"],
        "startTime": str(start), "timestampsSeconds": requested, "sampling": sampling,
        "strategy": "videoFramesV1", "ffmpegVersion": ffmpegVersion, "probeVersion": probeVersion,
        "maxDimension": config.agentImageMaxDimension, "maxBytes": config.agentImageMaxBytes,
    }
    # 帧缓存只依赖视频及采样方案，换参考图不必解码同一批视频帧。
    if selection.strategy:
        request["observationStrategy"] = selection.strategy
    identity = json.dumps(request, sort_keys=True, separators=(",", ":"), allow_nan=False)
    request["frameSetId"] = str(uuid5(selection.assetId, identity))
    return request


def frameDirectory(config: ApiConfig, request: dict) -> Path:
    root = (config.dataDirectory / "videoFrames").resolve()
    directory = (root / str(UUID(request["projectId"])) / ("frameSet" + UUID(request["frameSetId"]).hex)).resolve()
    if not root.is_relative_to(config.dataDirectory.resolve()) or not directory.is_relative_to(root):
        raise ApiError(403, "videoFramePathDenied", "视频帧存储位置越界")
    return directory


def readManifest(config: ApiConfig, request: dict, expectedHash: str | None = None) -> tuple[dict, str]:
    directory = frameDirectory(config, request)
    path = directory / "manifest.json"
    if not path.is_file():
        raise ApiError(404, "videoFramesMissing", "视频帧清单尚未保存或已丢失")
    if not path.resolve().is_relative_to(directory) or path.stat().st_size > 65536:
        raise ApiError(409, "videoFramesChanged", "视频帧清单无效")
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expectedHash and digest != expectedHash:
        raise ApiError(409, "videoFramesChanged", "原视频帧清单校验失败，不能替换观察资料")
    try:
        manifest = json.loads(raw)
        if manifest["request"] != request or not 1 <= len(manifest["frames"]) <= 4:
            raise ValueError("清单身份无效")
        for frame in manifest["frames"]:
            name = frame["frameId"]
            if not re.fullmatch(r"frame[0-3]", name):
                raise ValueError("帧身份无效")
            image = (directory / (name + ".jpg")).resolve()
            if not image.is_relative_to(directory):
                raise ValueError("帧位置越界")
            if not image.is_file():
                raise ApiError(404, "videoFramesMissing", "原视频帧文件已丢失")
            if image.stat().st_size != frame["byteSize"] or image.stat().st_size > request["maxBytes"]:
                raise ValueError("帧大小不一致")
            if hashlib.sha256(image.read_bytes()).hexdigest() != frame["sha256"]:
                raise ValueError("帧内容不一致")
    except (ValueError, TypeError, KeyError):
        raise ApiError(409, "videoFramesChanged", "视频帧清单或内容校验失败") from None
    return manifest, digest


def extractFrame(ffmpeg: str, path: Path, request: dict, second: float, target: Path, stop: threading.Event, deadline: float) -> dict | None:
    absolute = float(Fraction(request["startTime"])) + second
    maximum = request["maxDimension"]
    # FFmpeg 默认应用旋转；再按显示宽高比缩放为方形像素，避免拉伸或超过最长边。
    scale = f"scale=w='max(1,trunc(min(min(iw*sar,{maximum}),{maximum}*dar)))':h='max(1,trunc(min({maximum},ow/dar)))',setsar=1,showinfo"
    # 准确 seek 只确定候选位置；copyts + showinfo 保留真实 PTS，最终时间不使用请求值估算。
    _, diagnostic = runProcess([
        ffmpeg, "-hide_banner", "-nostdin", "-loglevel", "info", "-xerror", "-copyts",
        "-threads", "1", "-filter_threads", "1", "-seek_timestamp", "1", "-ss", f"{absolute:.9f}",
        *inputArguments(request["mimeType"]), "-i", str(path), "-map", f"0:{request['streamIndex']}",
        "-an", "-sn", "-dn", "-vf", scale, "-frames:v", "1", "-fps_mode", "passthrough",
        "-threads", "1", "-q:v", "2", "-update", "1", "-n", str(target),
    ], stop, deadline, allowEmptyFrames=True)
    if not target.is_file() or target.stat().st_size == 0:
        return None
    text = diagnostic.decode("utf-8", errors="replace")
    timeBase = re.search(r"config in time_base:\s*(\d+/\d+)", text)
    pts = re.search(r"\bn:\s*0\s+pts:\s*(-?\d+)", text)
    if timeBase is None or pts is None:
        raise ApiError(422, "videoFrameTimestampMissing", "解码帧没有可靠的 PTS 时间信息")
    actual = int(pts[1]) * Fraction(timeBase[1]) - Fraction(request["startTime"])
    actualSeconds = float(actual)
    if not 0 <= actualSeconds < request["duration"]:
        raise ApiError(422, "videoFrameTimestampInvalid", "解码帧时间超出视频范围")
    if target.stat().st_size > request["maxBytes"]:
        raise ApiError(413, "videoFrameTooLarge", "抽取帧超过图片发送字节限制")
    with Image.open(target) as image:
        width, height = image.size
        if image.format != "JPEG" or max(width, height) > maximum:
            raise ApiError(422, "videoFrameInvalid", "抽取帧格式或尺寸无效")
    with target.open("r+b") as image:
        os.fsync(image.fileno())
        digest = hashlib.sha256(image.read()).hexdigest()
    return {
        "frameId": target.stem, "requestedSeconds": second, "actualSeconds": actualSeconds,
        "pts": int(pts[1]), "timeBase": timeBase[1], "sha256": digest,
        "width": width, "height": height, "byteSize": target.stat().st_size,
    }


def ensureFrameSet(engine: Engine, config: ApiConfig, request: dict, expectedHash: str | None, stop: threading.Event, deadline: float) -> tuple[dict, str]:
    directory = frameDirectory(config, request)
    oldHash = expectedHash
    try:
        return readManifest(config, request, expectedHash)
    except ApiError as error:
        if error.body["data"]["errorCode"] != "videoFramesMissing":
            raise
        manifestPath = directory / "manifest.json"
        if manifestPath.is_file():
            oldHash = hashlib.sha256(manifestPath.read_bytes()).hexdigest()
            if expectedHash and oldHash != expectedHash:
                raise ApiError(409, "videoFramesChanged", "原清单校验失败，不能重建")
    asset, path = videoSource(engine, config, UUID(request["projectId"]), UUID(request["assetId"]), stop, deadline)
    if asset["sha256"] != request["sourceHash"]:
        raise ApiError(409, "videoChanged", "原视频已变化，不能重建观察资料")
    ffmpeg = executablePath(config.agentFfmpegPath, "ffmpeg")
    if executableVersion(ffmpeg, stop, deadline) != request["ffmpegVersion"]:
        raise ApiError(409, "videoDecoderChanged", "FFmpeg 版本已变化，无法保证还原原观察资料")
    directory.parent.mkdir(parents=True, exist_ok=True)
    work = directory.parent / ("pending" + uuid4().hex)
    work.mkdir()
    try:
        frames = []
        missing = []
        duplicates = []
        seen = set()
        for index, second in enumerate(request["timestampsSeconds"]):
            target = work / f"frame{index}.jpg"
            frame = extractFrame(ffmpeg, path, request, second, target, stop, deadline)
            if frame is None:
                missing.append(second)
                continue
            identity = (frame["pts"], frame["timeBase"])
            if identity in seen:
                duplicates.append(second)
                target.unlink()
                continue
            seen.add(identity)
            frames.append(frame)
        if not frames:
            raise ApiError(422, "videoFramesEmpty", "所选时间点未取得有效视频帧，没有返回占位图片")
        manifest = {"request": request, "frames": frames, "unavailableTimestampsSeconds": missing}
        if duplicates:
            manifest["duplicateTimestampsSeconds"] = duplicates
        raw = json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        digest = hashlib.sha256(raw).hexdigest()
        if oldHash and digest != oldHash:
            raise ApiError(409, "videoFramesChanged", "重建结果与原观察 hash 不一致，未替换原帧")
        with (work / "manifest.json").open("xb") as destination:
            destination.write(raw)
            destination.flush()
            os.fsync(destination.fileno())
        checkProgress(stop, deadline)
        if directory.exists():
            # 原清单完全相同时才补回缺失文件，不覆盖任何已有帧。
            for frame in frames:
                name = frame["frameId"] + ".jpg"
                target = directory / name
                if not target.exists():
                    os.link(work / name, target)
            if not (directory / "manifest.json").exists():
                os.link(work / "manifest.json", directory / "manifest.json")
        else:
            try:
                work.rename(directory)
            except FileExistsError:
                pass
        return readManifest(config, request, digest)
    finally:
        if work.exists() and work.resolve().parent == directory.parent.resolve() and work.name.startswith("pending"):
            shutil.rmtree(work)


def frameResult(manifest: dict, digest: str) -> tuple[dict, list[dict]]:
    request = manifest["request"]
    result = {
        "frameSetId": request["frameSetId"], "sourceAssetId": request["assetId"],
        "sourceHash": request["sourceHash"], "durationSeconds": request["duration"],
        "sampling": request["sampling"], "frames": manifest["frames"],
        "strategy": request.get("observationStrategy", "detail"), "maxDimension": request["maxDimension"],
        "unavailableTimestampsSeconds": manifest["unavailableTimestampsSeconds"],
        "duplicateTimestampsSeconds": manifest.get("duplicateTimestampsSeconds", []),
        "requestedCount": len(request["timestampsSeconds"]), "returnedCount": len(manifest["frames"]),
        "selectionRule": "取目标时间或之后的首个可解码帧。相同实际帧只返回一次，无后续帧时列为未取得",
        "coverage": "仅观察所列实际时间点的采样画面，不覆盖完整视频或音轨",
    }
    sampling = request["sampling"]
    if sampling["mode"] == "range":
        outside = [frame["actualSeconds"] for frame in manifest["frames"]
                   if not sampling["startSeconds"] <= frame["actualSeconds"] < sampling["endSeconds"]]
        if outside:
            result["outsideRangeActualSeconds"] = outside
            result["coverage"] += "。区间外的帧不能作为指定区间内的依据"
    views = []
    for frame in manifest["frames"]:
        views.append({
            **frame, "kind": "videoFrame", "assetId": request["assetId"], "sourceHash": request["sourceHash"],
            "frameSetId": request["frameSetId"], "manifestSha256": digest,
            "strategy": request["strategy"], "observationStrategy": result["strategy"], "request": request,
        })
    return result, views


def readFrameImage(config: ApiConfig, view: dict) -> bytes:
    manifest, _ = readManifest(config, view["request"], view["manifestSha256"])
    for frame in manifest["frames"]:
        if frame["frameId"] == view["frameId"] and frame["sha256"] == view["sha256"]:
            return (frameDirectory(config, view["request"]) / (frame["frameId"] + ".jpg")).read_bytes()
    raise ApiError(409, "videoFrameChanged", "原视频帧身份不匹配")
