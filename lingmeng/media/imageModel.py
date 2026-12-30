"""当前已接入的图片模型能力目录，供接口展示和生成请求校验共同使用。"""

from lingmeng.config import ApiConfig


imageSizes = ["768sq", "1k", "1.5k", "2k", "4k"]
imageRatios = [
    "21:9", "2:1", "16:9", "3:2", "7:5", "4:3", "5:4", "1:1",
    "4:5", "3:4", "5:7", "2:3", "9:16", "1:2", "9:21", "auto",
]


def listModels(config: ApiConfig) -> list[dict]:
    # 没有配置凭据时不向前端提供可用模型，也不需要向供应商发请求。
    if config.mediaApiKey is None or not config.mediaApiKey.get_secret_value().strip():
        return []

    model = {
        "providerId": "apimart",
        "modelId": "flux-3-image-klein",
        "label": "FLUX 3 Image Klein",
        "configVersion": config.mediaConfigVersion,
        "imageSizes": imageSizes,
        "imageRatios": imageRatios,
        "maxReferenceImages": 10,
        "referenceMaxBytes": 20971520,
        "referenceMaxDimension": 10000,
        "referenceMimeTypes": ["image/png", "image/jpeg", "image/webp"],
        "supportsQuery": True,
        "supportsCancel": False,
        "supportsIdempotency": False,
        "supportsRequestLookup": False,
    }
    return [model]
