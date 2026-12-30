"""音乐生成与语音合成的模型目录。"""

from pydantic import SecretStr

from lingmeng.config import ApiConfig


audioTextMaxBytes = 65536
speechMaxCharacters = 10000
speechEndpoint = "wss://api.deepseek.com/v1/tools/tts"
speechConnectionId = "deepseekTts"
speechConfigVersion = 1


def speechApiKey(config: ApiConfig) -> SecretStr | None:
    if config.agentBaseUrl not in {"https://api.deepseek.com", "https://api.deepseek.com/v1"}:
        return None
    key = config.agentApiKey
    return key if key is not None and key.get_secret_value().strip() else None


def listSpeechModels(config: ApiConfig) -> list[dict]:
    if speechApiKey(config) is None:
        return []
    return [{
        "providerId": "deepseek",
        "modelId": "tts",
        "label": "DeepSeek TTS",
        "configVersion": speechConfigVersion,
        "voices": [{"id": "stella", "label": "Stella · 女声"}, {"id": "tide", "label": "Tide · 男声"}],
        "maxCharacters": speechMaxCharacters,
    }]


def listModels(config: ApiConfig) -> list[dict]:
    if config.mediaApiKey is None or not config.mediaApiKey.get_secret_value().strip():
        return []
    return [{
        "providerId": "apimart",
        "modelId": "flowmusic",
        "label": "Flow Music",
        "configVersion": config.mediaConfigVersion,
        "minDuration": 1,
        "maxDuration": 240,
        "textMaxBytes": audioTextMaxBytes,
        "supportsQuery": True,
        "supportsCancel": False,
        "supportsIdempotency": False,
        "supportsRequestLookup": False,
    }]
