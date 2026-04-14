# src/intent/embedding_intent.py
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

class EmbeddingIntent:
    def __init__(self, config: dict):
        model_name = config.get("model_name", "BAAI/bge-small-en-v1.5")
        self.threshold = config.get("threshold", 0.3)
        
        self.model = SentenceTransformer(model_name)
        
        # 每个意图的示例
        self.intent_examples = {
            "set_topic": ["我想研究癫痫", "我的方向是脑机接口", "关注医学图像"],
            "need_suggestions": ["没思路", "不知道研究什么", "给个方向"],
            "hot_topics": ["最近热门方向", "研究热点", "大家都在研究什么"],
        }
        
        # 计算每个意图的向量
        self.intent_vectors = {}
        for intent, examples in self.intent_examples.items():
            embeddings = self.model.encode(examples, normalize_embeddings=True)
            self.intent_vectors[intent] = np.mean(embeddings, axis=0)
    
    def classify(self, query: str) -> str:
        # 检查数字选择
        if query.strip().isdigit() and 1 <= int(query.strip()) <= 9:
            return "select_suggestion"
        
        query_vec = self.model.encode([query], normalize_embeddings=True)[0]
        
        similarities = {}
        for intent, intent_vec in self.intent_vectors.items():
            sim = cosine_similarity([query_vec], [intent_vec])[0][0]
            similarities[intent] = sim
        
        best_intent = max(similarities, key=similarities.get)
        best_score = similarities[best_intent]
        
        if best_score < self.threshold:
            return "normal"
        return best_intent
    
    def extract_topic(self, query: str) -> str:
        """简单提取，实际可用 NER"""
        for remove in ["我想研究", "我的方向是", "关注"]:
            if query.startswith(remove):
                return query[len(remove):].strip()
        return query