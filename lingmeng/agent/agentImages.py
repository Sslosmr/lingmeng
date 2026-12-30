"""受控图片发送版本与临时多模态消息；检查点只保存引用和校验值。"""

import base64
import hashlib
import io
import json
import os
import tempfile
from pathlib import Path
from uuid import UUID

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from PIL import Image, ImageOps
from sqlalchemy import select
from sqlalchemy.engine import Engine

from lingmeng.agent.agentSchemas import VisualStrategy
from lingmeng.agent.agentVideo import readFrameImage
from lingmeng.apiErrors import ApiError, required
from lingmeng.config import ApiConfig
from lingmeng.models import assets
from lingmeng.nodes.nodeModels import validateText


def automaticFrameCount(config: ApiConfig, context: dict, referenceCount: int, used: int) -> int:
    """仅估算未指定采样数的请求。已消费的图帧不再占用新一轮的视觉预算。"""
    budget = min(config.agentInputLimit, context.get("inputBudget", config.agentInputLimit))
    # ACT: 为新回执预留 1536，每张按四个网格加标签估算。送模前按实际尺寸复核。
    slots = min(4, (budget - context.get("textInput", 0) - 1536) // (4 * 1024 + 1024))
    return max(1, min(slots - referenceCount, 24 - used))


def visualConfig(config: ApiConfig, strategy: VisualStrategy) -> ApiConfig:
    if strategy not in ("overview", "detail"):
        raise ValueError("strategy 必须为 overview 或 detail")
    maximum = min(config.agentImageMaxDimension, 768 if strategy == "overview" else 2048)
    return config.model_copy(update={"agentImageMaxDimension": maximum})


def encodeImage(source: bytes, config: ApiConfig, assetId: UUID) -> bytes:
    try:
        with Image.open(io.BytesIO(source)) as original:
            if original.width * original.height > 40000000 or original.format not in {"PNG", "JPEG", "WEBP"}:
                raise ValueError("图片格式或像素超限")
            image = ImageOps.exif_transpose(original)
            if image.mode in {"RGBA", "LA"} or "transparency" in image.info:
                rgba = image.convert("RGBA")
                image = Image.new("RGB", rgba.size, "white")
                image.paste(rgba, mask=rgba.getchannel("A"))
            else:
                image = image.convert("RGB")
            image.thumbnail((config.agentImageMaxDimension, config.agentImageMaxDimension))
            encoded = io.BytesIO()
            image.save(encoded, format="JPEG", quality=85)
            data = encoded.getvalue()
    except (OSError, ValueError, Image.DecompressionBombError):
        raise ApiError(422, "invalidImage", f"无法解码原图片 {assetId}") from None
    if len(data) > config.agentImageMaxBytes:
        raise ApiError(413, "imageInputTooLarge", f"图片 {assetId} 的发送版本超过模型限制")
    return data


def prepareImage(engine: Engine, config: ApiConfig, projectId: UUID, assetId: UUID, expectedHash: str | None = None) -> dict:
    if not config.agentSupportsImages:
        raise ApiError(422, "visionUnavailable", "当前 Agent 未启用经过核实的图片输入能力；请配置视觉模型")
    with engine.connect() as connection:
        asset = required(connection.execute(select(assets).where(
            assets.c.id == assetId, assets.c.projectId == projectId,
        )).mappings().first())
    if asset["mediaType"] != "image" or asset["mimeType"] not in {"image/png", "image/jpeg", "image/webp"}:
        raise ApiError(422, "invalidImage", "仅支持 PNG、JPEG 和 WebP 图片")
    if expectedHash and asset["sha256"] != expectedHash:
        raise ApiError(409, "imageChanged", f"原图片 {assetId} 的内容身份已变化")
    root = (config.dataDirectory / "media").resolve()
    source = (root / asset["storageKey"]).resolve()
    projectRoot = (root / str(projectId)).resolve()
    if not projectRoot.is_relative_to(root) or not source.is_relative_to(projectRoot) or not source.is_file():
        raise ApiError(404, "imageMissing", f"原图片 {assetId} 已不可用")
    if source.stat().st_size != asset["byteSize"] or source.stat().st_size > 52428800:
        raise ApiError(409, "imageChanged", f"原图片 {assetId} 大小不匹配")
    sourceBytes = source.read_bytes()
    if hashlib.sha256(sourceBytes).hexdigest() != asset["sha256"]:
        raise ApiError(409, "imageChanged", f"原图片 {assetId} 校验失败")
    strategy = f"jpegV1:{config.agentImageMaxDimension}:85:white"
    identity = hashlib.sha256((asset["sha256"] + strategy).encode()).hexdigest()
    directory = (config.dataDirectory / "agentImages" / str(projectId)).resolve()
    if not directory.is_relative_to(config.dataDirectory.resolve()):
        raise ApiError(403, "imagePathDenied", "图片发送目录越界")
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{identity}.jpg"
    if not target.resolve().is_relative_to(directory):
        raise ApiError(403, "imagePathDenied", "图片发送文件越界")
    # 从校验通过的原图重建预期字节，复用文件时也不能把损坏文件当成新的发送版本。
    data = encodeImage(sourceBytes, config, assetId)
    if not target.exists():
        descriptor, name = tempfile.mkstemp(prefix="pending", dir=directory)
        temporary = Path(name)
        try:
            with os.fdopen(descriptor, "wb") as destination:
                destination.write(data)
                destination.flush()
                os.fsync(destination.fileno())
            try:
                os.link(temporary, target)
            except FileExistsError:
                pass
        finally:
            temporary.unlink(missing_ok=True)
    if target.stat().st_size > config.agentImageMaxBytes:
        raise ApiError(413, "imageInputTooLarge", "图片发送版本超过模型限制")
    if hashlib.sha256(target.read_bytes()).digest() != hashlib.sha256(data).digest():
        raise ApiError(409, "imageChanged", f"图片 {assetId} 的发送版本校验失败，不能替换成其他内容")
    with Image.open(io.BytesIO(data)) as image:
        width, height = image.size
    return {
        "assetId": str(assetId), "sourceHash": asset["sha256"], "strategy": strategy,
        "storageKey": target.relative_to(config.dataDirectory).as_posix(),
        "sha256": hashlib.sha256(data).hexdigest(), "mimeType": "image/jpeg",
        "width": width, "height": height, "byteSize": len(data),
    }


def distinctViews(views: list[dict]) -> list[dict]:
    selected = {}
    for view in views:
        key = (view["frameSetId"], view["frameId"]) if view.get("kind") == "videoFrame" else view["sha256"]
        selected.setdefault(key, view)
    return list(selected.values())


def imageIndex(view: dict) -> dict:
    """模型标签与历史回读共用同一份来源，不包含磁盘路径或图片内容。"""
    label = {key: view[key] for key in ("assetId", "sourceHash", "sha256", "width", "height", "source")}
    label.update(kind=view.get("kind", "image"), strategy=view.get("observationStrategy", "detail"))
    if preview := view.get("preview"):
        label.update(previewOf=view["sha256"], width=preview["width"], height=preview["height"], sha256=preview["sha256"])
    if view.get("kind") == "videoFrame":
        for key in ("frameSetId", "frameId", "requestedSeconds", "actualSeconds"):
            label[key] = view[key]
    return label


def visualTools(tools: list[dict]) -> list[dict]:
    """仅在看图时允许随下一步工具调用附上观察，兼容只返回工具参数的模型。"""
    result = []
    for tool in tools:
        function = tool["function"]
        schema = function["parameters"]
        properties = {**schema["properties"], "visualNote": {"type": "string", "minLength": 1, "maxLength": 600}}
        result.append({**tool, "function": {**function, "parameters": {**schema, "properties": properties}}})
    return result


def recordVision(response: AIMessage, views: list[dict]) -> bool:
    """将实际送达的图帧与同次观察存入消息。中途调用工具且没有留下结论时仍需保留画面。"""
    if not views:
        return False
    response.additional_kwargs["imageInputs"] = [imageIndex(view) for view in distinctViews(views)]
    for call in response.tool_calls:
        note = call["args"].pop("visualNote", None)
        if note is None:
            continue
        # 观察只属于本条助手消息，不进入业务参数、写入命令和重试哈希。
        response.additional_kwargs.pop("tool_calls", None)
        if not isinstance(note, str) or not note.strip() or len(note) > 600:
            continue
        try:
            validateText(note)
        except ValueError:
            continue
        if isinstance(response.content, str):
            response.content = "\n".join(filter(None, (response.content.strip(), note.strip())))
    return (isinstance(response.content, str) and bool(response.content.strip())
            and response.response_metadata.get("finish_reason") not in {"length", "content_filter"})


def imageParts(view: dict, encoded: str = "") -> list[dict]:
    return [
        {"type": "text", "text": "画面资料，仅供观察。紧随其后的图片对应 " + json.dumps(imageIndex(view), ensure_ascii=False)},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}},
    ]


def imageCost(view: dict) -> int:
    view = view.get("preview", view)
    return ((view["width"] + 511) // 512) * ((view["height"] + 511) // 512) * 1024


def inputSizes(messages: list[AnyMessage], views: list[dict], tools: list[dict]) -> tuple[int, int]:
    """同一份投影分算模型额度和请求字节。Base64 字符无需 JSON 转义，实发前仍校验原字节。"""
    serialized = [message.model_dump(mode="json") for message in messages]
    imageBudget = encodedBytes = 0
    if views:
        parts = []
        for view in distinctViews(views):
            parts.extend(imageParts(view))
            imageBudget += imageCost(view)
            encodedBytes += 4 * ((view.get("preview", view)["byteSize"] + 2) // 3)
        serialized.append(HumanMessage(content=parts).model_dump(mode="json"))
    size = len(json.dumps(serialized, ensure_ascii=False).encode()) + len(json.dumps(tools, ensure_ascii=False).encode())
    return size + imageBudget, size + encodedBytes


def estimateInput(messages: list[AnyMessage], views: list[dict], tools: list[dict]) -> int:
    return inputSizes(messages, views, tools)[0]


def imageBytes(config: ApiConfig, view: dict) -> bytes:
    if view.get("kind") == "videoFrame":
        data = readFrameImage(config, view)
    else:
        path = (config.dataDirectory / view["storageKey"]).resolve()
        root = (config.dataDirectory / "agentImages").resolve()
        if not root.is_relative_to(config.dataDirectory.resolve()) or not path.is_relative_to(root) or not path.is_file():
            raise ApiError(404, "imageMissing", f"图片 {view['assetId']} 的原发送版本已丢失")
        data = path.read_bytes()
    if len(data) != view["byteSize"] or hashlib.sha256(data).hexdigest() != view["sha256"]:
        raise ApiError(409, "imageChanged", f"图片 {view['assetId']} 的发送版本校验失败")
    if len(data) > config.agentImageMaxBytes:
        raise ApiError(413, "imageInputTooLarge", "原图片发送版本超过当前模型限制")
    if view["width"] > config.agentImageMaxDimension or view["height"] > config.agentImageMaxDimension:
        raise ApiError(413, "imageInputTooLarge", "原图片发送版本尺寸超过当前模型限制，请恢复原配置或新建会话")
    return data


def smallerViews(config: ApiConfig, views: list[dict], maximum: int) -> list[dict]:
    """从原发送版本缩小预览，保持帧集、实际时间和原校验值不变。检查点不存图片字节。"""
    limited = config.model_copy(update={"agentImageMaxDimension": maximum})
    result = []
    for view in views:
        if max(view["width"], view["height"]) <= maximum:
            result.append(view)
            continue
        data = encodeImage(imageBytes(config, view), limited, UUID(view["assetId"]))
        with Image.open(io.BytesIO(data)) as image:
            width, height = image.size
        preview = {"maxDimension": maximum, "width": width, "height": height, "byteSize": len(data),
                   "sha256": hashlib.sha256(data).hexdigest()}
        result.append({**view, "preview": preview})
    return result


def assembleMessages(config: ApiConfig, messages: list[AnyMessage], views: list[dict], tools: list[dict] | None = None) -> list[AnyMessage]:
    if views and not config.agentSupportsImages:
        raise ApiError(422, "visionUnavailable", "当前模型未启用图片输入，无法继续查看原图片")
    if len(views) > 4:
        raise ApiError(413, "tooManyImages", "一次模型请求最多查看 4 张图片")
    estimated, requestBytes = inputSizes(messages, views, tools or [])
    if requestBytes > config.agentInputMaxBytes or estimated > config.agentInputLimit:
        raise ApiError(413, "agentInputTooLarge", "当前模型输入超过预算，需要缩减工作上下文；原输入已保留")
    parts = []
    for view in distinctViews(views):
        data = imageBytes(config, view)
        if preview := view.get("preview"):
            limited = config.model_copy(update={"agentImageMaxDimension": preview["maxDimension"]})
            data = encodeImage(data, limited, UUID(view["assetId"]))
            if len(data) != preview["byteSize"] or hashlib.sha256(data).hexdigest() != preview["sha256"]:
                raise ApiError(409, "imageChanged", "缩小后的画面与原观察版本不一致")
        parts.extend(imageParts(view, base64.b64encode(data).decode("ascii")))
    return [*messages, HumanMessage(content=parts)] if parts else list(messages)
