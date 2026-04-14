# src/intent_classifier.py
"""基于 Embedding 的意图分类器"""

from typing import Dict, List, Tuple
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

class IntentClassifier:
    """使用 Embedding 相似度进行意图分类"""
    
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        """
        初始化意图分类器
        
        Args:
            model_name: 使用的 embedding 模型名称
        """
        print(f"🔧 初始化意图分类器，使用模型: {model_name}")
        self.model = SentenceTransformer(model_name)
        
        # 定义每个意图的示例句子（可以随时扩充）
        self.intent_examples = {
            "set_topic": [
                "我想研究癫痫诊断",
                "我的研究方向是脑机接口",
                "关注医学图像分割",
                "打算做阿尔茨海默病预测",
                "研究大语言模型在医疗中的应用",
                "方向是深度学习",
                "我想了解这个领域",
            ],
            "need_suggestions": [
                "没思路",
                "不知道研究什么",
                "给个方向",
                "有什么好方向",
                "我该做什么",
                "没有想法",
                "很迷茫",
                "不知道该干嘛",
                "help",
                "帮助我",
            ],
            "hot_topics": [
                "最近热门方向",
                "研究热点",
                "大家都在研究什么",
                "当前趋势",
                "热门研究领域",
                "什么方向比较火",
                "最新趋势",
            ],
            "paper_query": [
                "推荐几篇论文",
                "有哪些经典文献",
                "相关研究有哪些",
                "给我介绍相关研究",
                "这个领域有什么工作",
                "有哪些重要成果",
                "推荐相关文章",
                "帮我找论文",
            ],
            "normal": [
                "这个模型怎么实现",
                "什么是注意力机制",
                "如何提高准确率",
                "解释一下反向传播",
                "代码怎么写",
            ]
        }
        
        # 计算每个意图的向量（使用所有示例的平均）
        self.intent_vectors = {}
        for intent, examples in self.intent_examples.items():
            self.intent_vectors[intent] = self._average_embedding(examples)
        
        print(f"✅ 意图分类器初始化完成，支持 {len(self.intent_vectors)} 个意图")
    
    def _get_embedding(self, text: str) -> np.ndarray:
        """获取单个文本的 embedding"""
        return self.model.encode(text, normalize_embeddings=True)
    
    def _average_embedding(self, texts: List[str]) -> np.ndarray:
        """获取多个文本的平均 embedding"""
        embeddings = [self._get_embedding(t) for t in texts]
        return np.mean(embeddings, axis=0)
    
    def classify(self, query: str, return_scores: bool = False) -> Tuple[str, Dict]:
        """
        对用户输入进行意图分类
        
        Args:
            query: 用户输入文本
            return_scores: 是否返回所有意图的相似度分数
        
        Returns:
            如果 return_scores=False: 返回意图名称
            如果 return_scores=True: 返回 (意图名称, {意图: 分数})
        """
        query_vec = self._get_embedding(query)
        
        # 计算与每个意图的相似度
        similarities = {}
        for intent, intent_vec in self.intent_vectors.items():
            sim = cosine_similarity([query_vec], [intent_vec])[0][0]
            similarities[intent] = sim
        
        # 找出最相似的意图
        best_intent = max(similarities, key=similarities.get)
        best_score = similarities[best_intent]
        
        # 如果最高分低于阈值，默认作为 normal
        if best_score < 0.3:
            best_intent = "normal"
        
        if return_scores:
            return best_intent, similarities
        return best_intent
    
    def add_example(self, intent: str, example: str):
        """动态添加新的示例句子"""
        if intent not in self.intent_examples:
            self.intent_examples[intent] = []
        self.intent_examples[intent].append(example)
        # 重新计算该意图的向量
        self.intent_vectors[intent] = self._average_embedding(self.intent_examples[intent])
        print(f"✅ 为意图 '{intent}' 添加示例: {example}")
    
    def explain(self, query: str) -> str:
        """解释分类结果"""
        intent, scores = self.classify(query, return_scores=True)
        
        explanation = f"\n📊 意图分类结果:\n"
        explanation += f"   输入: {query}\n"
        explanation += f"   识别意图: {intent}\n"
        explanation += f"   相似度分数:\n"
        
        # 按分数排序
        sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        for intent_name, score in sorted_scores[:3]:  # 只显示前3个
            explanation += f"      - {intent_name}: {score:.4f}\n"
        
        return explanation


# 测试代码
if __name__ == "__main__":
    classifier = IntentClassifier()
    
    # 测试用例
    test_queries = [
        "我想研究癫痫诊断",
        "没思路", 
        "最近有什么热门方向",
        "给我介绍相关研究",
        "这个算法怎么实现",
        "方向: 脑机接口",  # 关键词也会被识别，但可以覆盖
        "推荐几篇论文",
    ]
    
    print("\n" + "=" * 50)
    print("意图分类测试")
    print("=" * 50)
    
    for query in test_queries:
        intent = classifier.classify(query)
        print(f"\n📖 问: {query}")
        print(f"🎯 意图: {intent}")