# src/intent/keyword_intent.py
from typing import Dict

class KeywordIntent:
    def __init__(self, config: dict):
        self.config = config
        self.set_topic_keywords = config.get("set_topic", [])
        self.need_suggestions_keywords = config.get("need_suggestions", [])
        self.hot_topics_keywords = config.get("hot_topics", [])
    
    def classify(self, query: str) -> str:
        query_lower = query.lower().strip()
        
        # 检查是否是选择建议（纯数字）
        if query.strip().isdigit() and 1 <= int(query.strip()) <= 9:
            return "select_suggestion"
        
        # 设置研究方向
        for kw in self.set_topic_keywords:
            if query_lower.startswith(kw) or kw in query_lower:
                return "set_topic"
        
        # 热点查询
        for kw in self.hot_topics_keywords:
            if kw in query_lower:
                return "hot_topics"
        
        # 需要建议
        for kw in self.need_suggestions_keywords:
            if kw in query_lower:
                return "need_suggestions"
        
        return "normal"
    
    def extract_topic(self, query: str) -> str:
        """从查询中提取研究方向"""
        for kw in self.set_topic_keywords:
            if query.startswith(kw):
                return query[len(kw):].strip()
        return query