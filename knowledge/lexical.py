"""资料和查询共用同一分词配置，不删除否定词、数字或编号。"""

import re
import threading
import unicodedata

import jieba


tokenizer = jieba.Tokenizer()
tokenizerLock = threading.Lock()
protectedTerm = re.compile(r"[a-z]+(?:-[a-z0-9]+)+|\d+(?:[.:]\d+)+|[a-z0-9]+", re.IGNORECASE)


def lexicalTokens(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", text).lower()
    tokens = []
    position = 0
    with tokenizerLock:
        for match in protectedTerm.finditer(normalized):
            tokens.extend(tokenizer.cut(normalized[position:match.start()], HMM=False))
            tokens.append(match[0])
            position = match.end()
        tokens.extend(tokenizer.cut(normalized[position:], HMM=False))
    return [token for token in tokens if any(character.isalnum() for character in token)]
