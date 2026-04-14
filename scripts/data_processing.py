#!/usr/bin/env python3
import os
import sys
import hashlib
import json
from tqdm import tqdm
import fitz
from langchain_text_splitters import RecursiveCharacterTextSplitter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.utils import load_config

config = load_config()
PAPERS_DIR = config["paths"]["papers_dir"]
PROCESSED_DIR = config["paths"]["processed_dir"]
os.makedirs(PROCESSED_DIR, exist_ok=True)

def extract_text_from_pdf(pdf_path):
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text()
    doc.close()
    return text

def clean_text(text):
    import re
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def main():
    if not os.path.exists(PAPERS_DIR):
        print(f"❌ 目录不存在: {PAPERS_DIR}")
        return
    
    pdf_files = [f for f in os.listdir(PAPERS_DIR) if f.lower().endswith('.pdf')]
    if not pdf_files:
        print(f"⚠️ 未找到 PDF 文件")
        return
    
    print(f"📁 找到 {len(pdf_files)} 个 PDF 文件")
    all_chunks = []
    seen_hashes = set()
    
    for pdf_file in tqdm(pdf_files, desc="处理 PDF"):
        path = os.path.join(PAPERS_DIR, pdf_file)
        try:
            raw = extract_text_from_pdf(path)
            cleaned = clean_text(raw)
            if len(cleaned) < 100:
                continue
            h = hashlib.md5(cleaned.encode()).hexdigest()
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=config["retrieval"]["chunk_size"],
                chunk_overlap=config["retrieval"]["chunk_overlap"]
            )
            chunks = splitter.split_text(cleaned)
            for idx, chunk in enumerate(chunks):
                all_chunks.append({"source": pdf_file, "chunk_id": idx, "text": chunk})
        except Exception as e:
            print(f"❌ 处理 {pdf_file} 失败: {e}")
    
    out_path = os.path.join(PROCESSED_DIR, "all_chunks.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, indent=2, ensure_ascii=False)
    print(f"✅ 处理完成！共 {len(all_chunks)} 个文本块")

if __name__ == "__main__":
    main()
