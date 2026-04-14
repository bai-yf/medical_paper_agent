# src/intent/__init__.py
from src.utils import load_config

config = load_config()
intent_config = config["intent"]
intent_method = intent_config["method"]

# 根据配置选择意图识别方式
if intent_method == "keyword":
    from .keyword_intent import KeywordIntent
    intent_classifier = KeywordIntent(intent_config.get("keyword", {}))
elif intent_method == "embedding":
    from .embedding_intent import EmbeddingIntent
    intent_classifier = EmbeddingIntent(intent_config.get("embedding", {}))
elif intent_method == "function_calling":
    from .function_calling_intent import FunctionCallingIntent
    intent_classifier = FunctionCallingIntent()
else:
    raise ValueError(f"Unknown intent method: {intent_method}")

__all__ = ["intent_classifier"]