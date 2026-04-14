#!/usr/bin/env python3
import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.rag_retriever import MedicalRAG
from src.utils import load_config

config = load_config()
PROCESSED_FILE = os.path.join(config["paths"]["processed_dir"], "all_chunks.json")

def main():
    if not os.path.exists(PROCESSED_FILE):
        print(f"❌ 请先运行: python scripts/data_processing.py")
        return
    
    with open(PROCESSED_FILE, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    
    if not chunks:
        print("❌ 没有文本块")
        return
    
    print(f"📚 正在构建向量库，共 {len(chunks)} 个文本块...")
    rag = MedicalRAG()
    documents = [c["text"] for c in chunks]
    ids = [f"{c['source']}_{c['chunk_id']}" for c in chunks]
    metadatas = [{"source": c["source"]} for c in chunks]
    rag.add_chunks(documents, ids, metadatas)
    print(f"✅ 向量库构建完成！共 {rag.count()} 个向量")

if __name__ == "__main__":
    main()
