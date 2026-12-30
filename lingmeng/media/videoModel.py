"""通过 APIMart 接入的 MiniMax H3 Max 视频能力。"""

from lingmeng.config import ApiConfig


videoModes = ["text", "firstFrame", "lastFrame", "firstLastFrame", "reference", "mixed"]
videoResolutions = ["480P", "768P", "1080P"]
videoRatios = ["21:9", "16:9", "4:3", "1:1", "3:4", "9:16"]


def listModels(config: ApiConfig) -> list[dict]:
    if config.mediaApiKey is None or not config.mediaApiKey.get_secret_value().strip():
        return []
    return [{
        "providerId": "apimart",
        "modelId": "MiniMax-H3-Max",
        "label": "MiniMax H3 Max",
        "configVersion": config.mediaConfigVersion,
        "modes": videoModes,
        "resolutions": videoResolutions,
        "ratios": videoRatios,
        "minDuration": 5,
        "maxDuration": 15,
        "maxReferenceImages": 9,
        "referenceMaxBytes": 20971520,
        "referenceMinDimension": 256,
        "referenceMaxDimension": 5760,
        "referenceMinRatio": 0.4,
        "referenceMaxRatio": 2.5,
        "referenceMimeTypes": ["image/png", "image/jpeg", "image/webp"],
        "maxPromptCharacters": 7000,
        "supportsQuery": True,
        "supportsCancel": False,
        "supportsIdempotency": False,
        "supportsRequestLookup": False,
    }]
