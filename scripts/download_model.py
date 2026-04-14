#!/usr/bin/env python3
"""下载千问模型"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.utils import load_config

def download_model():
    config = load_config()
    model_path = config["llm"]["local"]["model_path"]
    model_name = config["llm"]["local"]["model_name"]
    
    if config["llm"]["local"].get("use_quantization", True):
        model_name = "Qwen/Qwen2-7B-Instruct-GPTQ-Int4"
    
    print(f"📥 开始下载模型: {model_name}")
    print(f"📁 保存路径: {model_path}")
    
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        print("正在下载 tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        tokenizer.save_pretrained(model_path)
        print("正在下载模型...")
        model = AutoModelForCausalLM.from_pretrained(
            model_name, trust_remote_code=True,
            device_map="auto", torch_dtype="auto"
        )
        model.save_pretrained(model_path)
        print(f"✅ 模型下载完成！")
    except Exception as e:
        print(f"❌ 下载失败: {e}")

if __name__ == "__main__":
    download_model()
