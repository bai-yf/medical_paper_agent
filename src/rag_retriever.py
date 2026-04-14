# src/rag_retriever.py（添加带分数的检索）

import os
import chromadb
from chromadb.utils import embedding_functions
from src.utils import load_config

config = load_config()

class MedicalRAG:
    def __init__(self):
        vector_db_dir = config["paths"]["vector_db_dir"]
        os.makedirs(vector_db_dir, exist_ok=True)
        
        self.client = chromadb.PersistentClient(path=vector_db_dir)
        self.embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=config["embedding"]["model_name"],
            device=config["embedding"]["device"]
        )
        self.collection = self.client.get_or_create_collection(
            name="medical_papers",
            embedding_function=self.embed_fn
        )
    
    def add_chunks(self, documents, ids, metadatas):
        if documents:
            self.collection.add(documents=documents, ids=ids, metadatas=metadatas)
    
    def retrieve(self, query, top_k=None):
        """返回文档和元数据"""
        if top_k is None:
            top_k = config["retrieval"]["top_k"]
        
        if self.collection.count() == 0:
            return [], []
        
        results = self.collection.query(
            query_texts=[query], 
            n_results=top_k,
            include=["documents", "metadatas"]
        )
        return results["documents"][0], results["metadatas"][0]
    
    def retrieve_with_scores(self, query, top_k=None):
        """返回文档、元数据和距离分数"""
        if top_k is None:
            top_k = config["retrieval"]["top_k"]
        
        if self.collection.count() == 0:
            return [], [], []
        
        results = self.collection.query(
            query_texts=[query], 
            n_results=top_k,
            include=["documents", "metadatas", "distances"]
        )
        return (
            results["documents"][0] if results["documents"] else [],
            results["metadatas"][0] if results["metadatas"] else [],
            results["distances"][0] if results["distances"] else []
        )
    
    def count(self):
        return self.collection.count()