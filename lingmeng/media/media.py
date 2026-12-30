"""APIMart 共用传输与图片适配。视频专属协议位于 videoProvider.py。

submit/query/persist 只返回本次步骤的结果，由 GenerationExecution.completeStep 决定下一状态。
本模块不直接修改数据库；HTTP 成功也不等于本地任务已经完成。
"""

import asyncio
import hashlib
import json
import ipaddress
import os
import random
import re
import socket
import ssl
import tempfile
import warnings
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import httpx
from PIL import Image, ImageChops, ImageOps, UnidentifiedImageError

from lingmeng.apiErrors import ApiError
from lingmeng.config import ApiConfig
from lingmeng.generation.generationState import AcceptedResult, PreparedResult, ProblemKind, ProblemResult, StepResult, StoredResult
from lingmeng.media.mediaInspection import inspectAudioVideo, requireReferenceFrameRate
from lingmeng.nodes.nodeModels import ImageReference, PreparedReference
from lingmeng.nodes.generationReferences import referencesReady
from lingmeng.nodes.imageGenerationNode import ImageGenerationConfig
from lingmeng.nodes.videoGenerationNode import TimedVideoReference, VideoImageReference


class MediaError(Exception):
    """将外部错误转换成状态机可识别的 retry/verification/failed 结果。"""

    def __init__(self, kind: ProblemKind, code: str, message: str, delay: float = 0, refresh: bool = False):
        self.result: ProblemResult = {
            "kind": kind,
            "code": code,
            "message": message,
            "delay": delay,
            "refresh": refresh,
            "jitter": random.random(),
        }


class DownloadTlsContext(ssl.SSLContext):
    def __new__(cls, hostname: str):
        # SSLContext 在创建对象时需要协议参数，因此这里保留其 __new__ 初始化约定。
        return super().__new__(cls, ssl.PROTOCOL_TLS_CLIENT)

    def __init__(self, hostname: str):
        self.hostname = hostname
        self.load_default_certs()

    def wrap_bio(self, incoming, outgoing, server_side=False, server_hostname=None, session=None):
        # httpcore 1.0.9 的 CONNECT 隧道忽略 sni_hostname 扩展。
        # 固定已验证域名用于 SNI 与原生证书校验，仍连接已校验 IP。
        return super().wrap_bio(
            incoming,
            outgoing,
            server_side=server_side,
            server_hostname=self.hostname,
            session=session,
        )


class ApimartProvider:
    """生成器共用 HTTP、临时素材上传和受控下载，不负责具体模型参数。"""

    outputField: str
    taskPath = "tasks"
    maxBytes: int

    def __init__(self, config: ApiConfig):
        self.config = config
        self.client = httpx.AsyncClient(
            base_url=config.mediaApiBase + "/",
            verify=ssl.create_default_context(),
            headers={"Authorization": "Bearer " + config.mediaApiKey.get_secret_value()},
            timeout=httpx.Timeout(30, connect=10),
            proxy=config.mediaProxyUrl,
            follow_redirects=False,
            trust_env=False,
        )

    async def close(self) -> None:
        await self.client.aclose()

    async def request(self, method: str, path: str, body: dict | None = None) -> dict:
        """请求供应商 JSON；付费提交与只读查询采用不同的失败处理。"""
        submit = method == "POST"
        uncertainResultKind: ProblemKind = "retry"
        if submit:
            # 提交响应丢失时，供应商可能已经扣费受理，不能直接重新提交。
            uncertainResultKind = "verification"

        try:
            async with self.client.stream(method, path, json=body) as response:
                if response.status_code != 200:
                    if response.status_code == 429:
                        retryAfter = response.headers.get("retry-after", "")
                        delay = 0
                        if retryAfter.isdecimal():
                            delay = min(int(retryAfter), 3600)
                        raise MediaError("retry", "providerRateLimited", "供应商限流", delay)
                    if submit and response.status_code in {400, 401, 402, 403, 404, 422}:
                        raise MediaError("failed", "providerRejected", "供应商明确拒绝请求，请核对模型、凭据、余额与参数")
                    raise MediaError(
                        uncertainResultKind, "providerUnavailable",
                        "供应商暂时不可用，提交是否受理须核实",
                    )

                payload = bytearray()
                # 流式累计并限制大小，不允许供应商响应无限占用内存。
                async for chunk in response.aiter_bytes():
                    payload.extend(chunk)
                    if len(payload) > 1048576:
                        raise MediaError(uncertainResultKind, "providerResponseInvalid", "供应商响应超出限制")
                data = json.loads(payload)
                if not isinstance(data, dict) or data.get("code") != 200:
                    raise ValueError("响应外壳无效")
                return data
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout):
            raise MediaError("retry", "providerConnectFailed", "连接供应商失败，尚未发送本次请求") from None
        except (httpx.HTTPError, TimeoutError):
            raise MediaError(
                uncertainResultKind, "providerResultUnknown",
                "供应商响应中断，需查询或核实原任务",
            ) from None
        except (ValueError, TypeError):
            raise MediaError(uncertainResultKind, "providerResponseInvalid", "供应商响应格式无效") from None

    async def prepareReferences(self, job: dict) -> PreparedResult:
        """按原快照顺序上传素材，在生成提交前单独完成。"""
        # ACT: 准备阶段整体重试；部分上传留下的临时文件由供应商到期清理。
        snapshot = job["inputSnapshot"]
        prepared: list[dict] = []
        for value in snapshot["mediaReferences"]:
            referenceModel = ImageReference
            if snapshot["nodeType"] == "remote-videoGenerationNode":
                referenceModel = VideoImageReference if value["sourceHandle"] == "image" else TimedVideoReference
            reference = referenceModel.model_validate(value)
            path = await asyncio.to_thread(self.referencePath, job, reference)
            if reference.sourceHandle == "video":
                try:
                    await asyncio.to_thread(requireReferenceFrameRate, path, self.config.mediaProbePath)
                except ApiError as error:
                    raise MediaError("retry" if error.status == 503 else "failed",
                                     error.body["data"]["errorCode"], error.body["message"]) from None
            prepared.append((await self.uploadReference(path, reference)).model_dump(mode="json"))
        return {"kind": "prepared", "references": prepared}

    def referencePath(self, job: dict, reference: ImageReference | TimedVideoReference) -> Path:
        root = (self.config.dataDirectory / "media").resolve()
        projectRoot = root / str(job["projectId"])
        path = (root / reference.storageKey).resolve()
        if not path.is_relative_to(projectRoot) or not path.is_file():
            raise MediaError("failed", "referenceUnavailable", "原参考素材文件不可用")
        with path.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        if path.stat().st_size != reference.byteSize or digest != reference.sha256:
            raise MediaError("failed", "referenceChanged", "原参考素材内容与输入快照不一致")
        return path

    async def uploadReference(self, path: Path, reference: ImageReference | TimedVideoReference) -> PreparedReference:
        """官方上传响应没有 code/data 外壳，与生成接口分开解析。"""
        startedAt = datetime.now(timezone.utc)
        try:
            with path.open("rb") as source:
                async with self.client.stream(
                    "POST", f"uploads/{reference.sourceHandle}s", params={"retention_days": 3},
                    files={"file": (path.name, source, reference.mimeType)},
                ) as response:
                    if response.status_code in {400, 401, 402, 403, 404, 413, 415, 422}:
                        raise MediaError("failed", "referenceUploadRejected", "供应商拒绝上传参考素材，请核对格式、大小、凭据和额度")
                    if response.status_code != 200:
                        retryAfter = response.headers.get("retry-after", "")
                        delay = min(int(retryAfter), 3600) if retryAfter.isdecimal() else 0
                        raise MediaError("retry", "referenceUploadUnavailable", "参考素材上传暂时失败，尚未提交生成", delay)
                    payload = bytearray()
                    async for chunk in response.aiter_bytes():
                        payload.extend(chunk)
                        if len(payload) > 1048576:
                            raise ValueError("响应超出限制")
                    data = json.loads(payload)
            if not isinstance(data, dict):
                raise ValueError("上传响应格式无效")
            url = data.get("url")
            if not isinstance(url, str) or len(url) > 8192:
                raise ValueError("上传响应没有地址")
            parsed = urlsplit(url)
            if (
                parsed.scheme != "https" or parsed.hostname not in self.config.mediaDownloadHosts.split(",")
                or parsed.username or parsed.password or parsed.port not in {None, 443}
                or not parsed.path or parsed.fragment
            ):
                raise ValueError("上传地址不在供应商 HTTPS 允许列表中")
            expiration = data.get("expires_at")
            if type(expiration) is int:
                expiresAt = datetime.fromtimestamp(expiration, timezone.utc)
            elif expiration is None and reference.sourceHandle == "image":
                # 兼容只返回 url 的旧版图片上传响应。
                expiresAt = startedAt + timedelta(days=3)
            else:
                raise ValueError("上传响应缺少有效期")
            if expiresAt <= datetime.now(timezone.utc) + timedelta(minutes=2):
                raise ValueError("上传地址即将过期")
            return PreparedReference(assetId=reference.assetId, url=url, expiresAt=expiresAt)
        except (httpx.HTTPError, TimeoutError, OSError, ValueError, TypeError, OverflowError):
            raise MediaError("retry", "referenceUploadInterrupted", "参考素材上传中断，尚未提交生成") from None

    async def query(self, job: dict) -> StepResult:
        """查询已有远端任务，完成时返回下载位置，尚不宣布本地保存成功。"""
        taskId = job["providerTaskId"]
        if not taskId or not re.fullmatch(r"[a-zA-Z0-9_-]{1,200}", taskId):
            raise MediaError("verification", "taskIdMissing", "缺少原供应商任务身份")
        response = await self.request("GET", f"{self.taskPath}/{taskId}")
        data = response.get("data")
        if not isinstance(data, dict) or data.get("id") != taskId:
            raise MediaError("verification", "taskIdentityMismatch", "供应商查询任务身份不匹配")

        status = data.get("status")
        if status in {"pending", "processing"}:
            progress = data.get("progress", 0)
            if type(progress) is int:
                progress = max(0, min(100, progress))
            else:
                progress = 0
            return {"kind": "pending", "progress": progress}
        if status in {"failed", "cancelled"}:
            return {"kind": status, "code": "providerTerminal", "message": "供应商已确认任务终态"}
        if status != "completed":
            raise MediaError("retry", "providerStatusInvalid", "供应商返回未知状态")

        return {"kind": "ready", "result": self.readResult(job, data.get("result"))}

    def readResult(self, job: dict, providerResult: object) -> dict:
        # 逐层验证外部 JSON 的结构，不能假定每层一定存在或类型正确。
        outputs = None
        if isinstance(providerResult, dict):
            outputs = providerResult.get(self.outputField)
        output = None
        urls = None
        if isinstance(outputs, list) and len(outputs) == 1:
            output = outputs[0]
            if isinstance(output, dict):
                urls = output.get("url")
        if not isinstance(urls, list) or not urls or not isinstance(urls[0], str) or len(urls[0]) > 8192:
            raise MediaError("retry", "providerOutputMissing", "原任务已完成，但没有可保存的媒体地址")
        return {"url": urls[0], "expiresAt": output.get("expires_at")}

    async def download(self, url: str, temporary: Path) -> None:
        """受控下载原产物；每一次重定向都重新验证来源与解析后的 IP。"""
        for redirect in range(5):
            try:
                parsed = urlsplit(url)
                if (
                    parsed.scheme != "https"
                    or parsed.hostname not in self.config.mediaDownloadHosts.split(",")
                    or parsed.username
                    or parsed.password
                    or parsed.port not in {None, 443}
                    or parsed.fragment
                ):
                    raise ValueError("来源不允许")

                addresses = await asyncio.to_thread(
                    socket.getaddrinfo, parsed.hostname, 443, type=socket.SOCK_STREAM
                )
                ips = []
                seenIps = set()
                for addressInfo in addresses:
                    # getaddrinfo 的第五项是 socket 地址，其第一项是 IP。
                    ip = addressInfo[4][0]
                    if ip not in seenIps:
                        ips.append(ip)
                        seenIps.add(ip)
                if not ips:
                    raise ValueError("来源地址不允许")
                for ip in ips:
                    if not ipaddress.ip_address(ip).is_global:
                        raise ValueError("来源地址不允许")

                # ACT: 固定本次已校验的 DNS 地址，并保留原 Host/SNI，避免检查后再次解析到内网。
                target = httpx.URL(url).copy_with(host=ips[0])
            except (ValueError, TypeError):
                raise MediaError(
                    "verification", "mediaOriginDenied",
                    "媒体来源未在供应商 HTTPS 允许列表中，需核对文档",
                ) from None

            async with httpx.AsyncClient(
                verify=DownloadTlsContext(parsed.hostname),
                proxy=self.config.mediaProxyUrl,
                timeout=httpx.Timeout(30, connect=10),
                follow_redirects=False,
                trust_env=False,
            ) as client:
                async with client.stream(
                    "GET", target,
                    headers={"Host": parsed.hostname},
                    extensions={"sni_hostname": parsed.hostname},
                ) as response:
                    if response.status_code in {301, 302, 303, 307, 308}:
                        url = urljoin(url, response.headers.get("location", ""))
                        continue
                    if response.status_code in {401, 403, 404, 410}:
                        raise MediaError(
                            "retry", "mediaUrlExpired",
                            "媒体链接不可用，重新查询原任务刷新链接",
                            refresh=True,
                        )
                    if response.status_code != 200:
                        raise MediaError("retry", "mediaDownloadFailed", "下载原媒体失败")

                    contentLength = response.headers.get("content-length", "")
                    if contentLength.isdecimal() and int(contentLength) > self.maxBytes:
                        raise MediaError("failed", "mediaTooLarge", "媒体超过当前生成类型的下载上限")

                    size = 0
                    with temporary.open("wb") as output:
                        async for chunk in response.aiter_bytes(65536):
                            size += len(chunk)
                            if size > self.maxBytes:
                                raise MediaError("failed", "mediaTooLarge", "媒体超过当前生成类型的下载上限")
                            await asyncio.to_thread(output.write, chunk)
                        await asyncio.to_thread(output.flush)
                        await asyncio.to_thread(os.fsync, output.fileno())
                    return

        raise MediaError("retry", "mediaRedirectLimit", "媒体重定向次数超出限制")

    async def persist(self, job: dict) -> StoredResult:
        """下载、校验并发布原产物；失败不重新调用生成接口。"""
        root = (self.config.dataDirectory / "media").resolve()
        directory = (root / str(job["projectId"]) / str(job["id"])).resolve()
        if not directory.is_relative_to(root):
            raise MediaError("verification", "mediaPathDenied", "媒体存储目录不合法")
        await asyncio.to_thread(directory.mkdir, parents=True, exist_ok=True)
        if not directory.resolve().is_relative_to(root):
            raise MediaError("verification", "mediaPathDenied", "媒体存储目录越界")

        descriptor, name = await asyncio.to_thread(tempfile.mkstemp, prefix="pending", dir=directory)
        os.close(descriptor)
        temporary = Path(name)
        try:
            await self.download(job["providerResult"]["url"], temporary)
            asset = await asyncio.to_thread(self.publishResult, temporary, root, job)
            return {"kind": "stored", "asset": asset}
        except (httpx.HTTPError, TimeoutError, OSError):
            raise MediaError("retry", "mediaPersistenceFailed", "原媒体下载或保存暂时失败") from None
        finally:
            # 临时文件无论成功失败都删除；发布后的正式文件不在这里删除。
            await asyncio.to_thread(temporary.unlink, missing_ok=True)

    def publishResult(self, temporary: Path, root: Path, job: dict) -> dict:
        # 子类负责解码和元数据校验，共用层只负责文件传输与临时文件清理。
        raise NotImplementedError


class ImageProvider(ApimartProvider):
    outputField = "images"
    maxBytes = 52428800

    def readInpaintMask(self, job: dict) -> Image.Image:
        reference = ImageReference.model_validate(job["inputSnapshot"]["inpaintMask"])
        path = self.referencePath(job, reference)
        with Image.open(path) as image:
            if image.mode != "RGBA" or image.size != (reference.width, reference.height):
                raise MediaError("failed", "invalidInpaintMask", "重绘蒙版必须是与原图同尺寸的 RGBA PNG")
            mask = image.getchannel("A")
        if mask.getbbox() is None:
            raise MediaError("failed", "invalidInpaintMask", "局部重绘蒙版为空，请重新圈选")
        return mask

    async def prepareReferences(self, job: dict) -> PreparedResult:
        if "inpaintMask" in job["inputSnapshot"]:
            await asyncio.to_thread(self.readInpaintMask, job)
        return await super().prepareReferences(job)

    async def submit(self, job: dict) -> AcceptedResult:
        """只使用已持久化的输入快照，返回供应商的原 taskId。"""
        snapshot = job["inputSnapshot"]
        config = ImageGenerationConfig.model_validate(snapshot["config"])
        if config.model is None:
            raise MediaError("failed", "providerModelMissing", "持久输入缺少图片模型")
        body = {
            "model": config.model.modelId,
            "prompt": snapshot["finalPrompt"],
            "aspect_ratio": config.ratio,
            "resolution": config.size,
            "n": 1,
            "output_format": "png",
        }
        if not referencesReady(snapshot, job["preparedReferences"], datetime.now(timezone.utc)):
            # 尚未发送收费请求，可以安全回到准备步骤，不能把过期 URL 交给模型。
            raise MediaError("retry", "referenceUrlExpired", "参考图片地址已过期，准备原资源后再提交")
        if snapshot.get("mediaReferences"):
            body["image_urls"] = [image["url"] for image in job["preparedReferences"]]
        data = await self.request("POST", "images/generations", body)
        entries = data.get("data")
        taskId = None
        if isinstance(entries, list) and len(entries) == 1:
            entry = entries[0]
            if isinstance(entry, dict):
                taskId = entry.get("task_id")
        if not isinstance(taskId, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,200}", taskId):
            raise MediaError("verification", "taskIdMissing", "提交响应没有可用任务身份，禁止自动重新生成")
        return {"kind": "accepted", "taskId": taskId}

    def publishResult(self, temporary: Path, root: Path, job: dict) -> dict:
        snapshot = job["inputSnapshot"]
        if "inpaintMask" in snapshot:
            inspectImage(temporary)
            mask = self.readInpaintMask(job)
            reference = ImageReference.model_validate(snapshot["mediaReferences"][0])
            with Image.open(self.referencePath(job, reference)) as source, Image.open(temporary) as generated:
                original = source.convert("RGBA")
                # ACT: 模型按引导图重绘整张图，发布前用蒙版保留原分辨率及选区外像素。
                patch = ImageOps.exif_transpose(generated).convert("RGBA").resize(original.size, Image.Resampling.LANCZOS)
                patch.putalpha(ImageChops.multiply(patch.getchannel("A"), mask))
                combined = Image.alpha_composite(original, patch)
            with temporary.open("wb") as output:
                combined.save(output, format="PNG")
                output.flush()
                os.fsync(output.fileno())
            if temporary.stat().st_size > self.maxBytes:
                raise MediaError("failed", "mediaTooLarge", "合成后的重绘图片超过 50 MiB")
        return publishImage(temporary, root, job)


def inspectImage(path: Path) -> tuple[str, str, int, int]:
    """上传和生成产物共用真实解码校验，返回扩展名、MIME、宽、高。"""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(path) as image:
                imageFormat = image.format
                width = image.width
                height = image.height
                if imageFormat not in {"PNG", "JPEG", "WEBP"} or width * height > 40000000 or width <= 0 or height <= 0:
                    raise MediaError("failed", "mediaFormatInvalid", "图片类型或像素数超出限制")
                image.verify()
            # verify 后重新打开并完整解码，不能只凭扩展名或文件头接受图片。
            with Image.open(path) as image:
                image.load()
    except (
        UnidentifiedImageError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
        SyntaxError,
        ValueError,
        OSError,
    ):
        raise MediaError("failed", "mediaDecodeFailed", "文件无法完整解码为合法图片") from None

    formatDetails = {
        "PNG": ("png", "image/png"),
        "JPEG": ("jpg", "image/jpeg"),
        "WEBP": ("webp", "image/webp"),
    }
    extension, mimeType = formatDetails[imageFormat]
    return extension, mimeType, width, height


def publishImage(temporary: Path, root: Path, job: dict) -> dict:
    """同步文件操作由 asyncio.to_thread 调用，避免阻塞 worker 的事件循环。"""
    extension, mimeType, width, height = inspectImage(temporary)
    # 文件名含执行 token：旧 worker 即使迟到落盘，也不会覆盖当前执行的文件。
    target = temporary.parent / f"{job['plannedAssetId']}.{job['executionToken']}.{extension}"
    if not target.resolve().is_relative_to(root):
        raise MediaError("verification", "mediaPathDenied", "媒体存储位置越界")
    with temporary.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    size = temporary.stat().st_size

    # 硬链接发布已校验且 fsync 的完整文件；目标存在时失败，不覆盖旧产物。
    os.link(temporary, target)
    return {
        "storageKey": target.relative_to(root).as_posix(),
        "mimeType": mimeType,
        "byteSize": size,
        "sha256": digest,
        "width": width,
        "height": height,
    }


def publishAudioVideo(temporary: Path, root: Path, job: dict, mimeType: str, probePath: Path | None) -> dict:
    """音视频生成共用真实探测和文件发布；每类供应商只选择自己承诺的 MIME。"""
    try:
        info = inspectAudioVideo(temporary, mimeType, probePath)
    except ApiError as error:
        kind = "retry" if error.status == 503 else "verification"
        raise MediaError(kind, error.body["data"]["errorCode"], error.body["message"]) from None
    target = temporary.parent / f"{job['plannedAssetId']}.{job['executionToken']}.{info.extension}"
    if not target.resolve().is_relative_to(root):
        raise MediaError("verification", "mediaPathDenied", "音视频存储位置越界")
    with temporary.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    # asdict 把 AudioVideoInfo 数据类转换成数据库字段字典。
    asset = asdict(info)
    del asset["extension"]
    asset.update({
        "storageKey": target.relative_to(root).as_posix(),
        "sha256": digest,
        "byteSize": temporary.stat().st_size,
    })
    # 执行 token 隔离迟到 worker，硬链接不覆盖已有正式文件。
    os.link(temporary, target)
    return asset
