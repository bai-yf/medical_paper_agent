#!/usr/bin/env python3
"""
一键生成完整的 Medical Paper Agent 项目（使用本地千问模型）
运行方式：python create_full_medical_agent.py
"""

import os

def _write_file(project_path, file_path, content):
    """辅助函数：写入文件"""
    full_path = os.path.join(project_path, file_path)
    os.makedirs(os.path.dirname(full_path), exist_ok=True)
    with open(full_path, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"  ✓ 创建: {file_path}")

def create_project():
    # 项目路径
    DESKTOP = os.path.join(os.path.expanduser("~"), "Desktop")
    PROJECT_NAME = "medical_paper_agent1"
    PROJECT_PATH = os.path.join(DESKTOP, PROJECT_NAME)
    
    # 创建目录
    DIRS = [
        "data/papers", "data/processed", "data/vector_db", "data/memory",
        "scripts", "src", "web/static", "models",
    ]
    
    print(f"📁 正在创建项目到: {PROJECT_PATH}")
    for dir_path in DIRS:
        os.makedirs(os.path.join(PROJECT_PATH, dir_path), exist_ok=True)
        print(f"  ✓ 创建目录: {dir_path}")
    
    # ==================== config.yaml ====================
    _write_file(PROJECT_PATH, "config.yaml", '''# Medical Paper Agent 配置文件
paths:
  papers_dir: "data/papers"
  processed_dir: "data/processed"
  vector_db_dir: "data/vector_db"
  memory_db_path: "data/memory/medical_agent.db"
  models_dir: "models"

llm:
  provider: "local"
  local:
    model_name: "Qwen/Qwen2-7B-Instruct"
    model_path: "models/Qwen2-7B-Instruct"
    device: "cuda"
    use_quantization: true
    max_length: 2048
    temperature: 0.7

embedding:
  model_name: "BAAI/bge-small-en-v1.5"
  device: "cpu"

retrieval:
  top_k: 5
  chunk_size: 500
  chunk_overlap: 50

agent:
  max_iterations: 5
  verbose: true
''')
    
    # ==================== requirements.txt ====================
    _write_file(PROJECT_PATH, "requirements.txt", '''fastapi>=0.110.0
uvicorn[standard]>=0.27.0
pydantic>=2.6.1
pyyaml>=6.0.1
python-dotenv>=1.0.0
langchain>=0.1.0
langchain-community>=0.0.28
chromadb>=0.4.22
sentence-transformers>=2.2.2
pymupdf>=1.24.2
pdfplumber>=0.10.4
torch>=2.2.0
transformers>=4.38.0
accelerate>=0.27.0
tiktoken>=0.6.0
tqdm>=4.66.0
sqlalchemy>=2.0.0
''')
    
    # ==================== run.py ====================
    _write_file(PROJECT_PATH, "run.py", '''#!/usr/bin/env python3
"""命令行交互入口"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.agent import MedicalAgent
from src.memory import init_db

def main():
    print("=" * 50)
    print("Medical Paper Agent 启动")
    print("=" * 50)
    
    init_db()
    
    from src.models import check_model
    if not check_model():
        print("\\n❌ 模型未找到，请先运行: python scripts/download_model.py")
        return
    
    session = input("\\n请输入会话ID（回车使用 default）: ").strip() or "default"
    agent = MedicalAgent(session_id=session)
    print(f"\\n✅ 会话ID: {session}")
    print("💡 提示: 输入 'quit' 退出，输入 'topic: XXX' 设置研究方向\\n")
    
    while True:
        try:
            q = input("📖 问: ").strip()
            if not q:
                continue
            if q.lower() in ("quit", "exit"):
                print("👋 再见！")
                break
            if q.lower().startswith("topic:"):
                topic = q[6:].strip()
                from src.memory import set_research_topic
                set_research_topic(session, topic)
                print(f"✅ 研究方向已设置为: {topic}")
                continue
            
            print("🤖 思考中...")
            ans = agent.run(q)
            print(f"💡 答: {ans}\\n")
        except KeyboardInterrupt:
            print("\\n👋 再见！")
            break
        except Exception as e:
            print(f"❌ 错误: {e}\\n")

if __name__ == "__main__":
    main()
''')
    
    # ==================== src/__init__.py ====================
    _write_file(PROJECT_PATH, "src/__init__.py", "# Medical Paper Agent Core\n")
    
    # ==================== src/utils.py ====================
    _write_file(PROJECT_PATH, "src/utils.py", '''import os
import yaml
from pathlib import Path

def load_config():
    config_path = Path(__file__).parent.parent / "config.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    for key in ["papers_dir", "processed_dir", "vector_db_dir", "models_dir"]:
        if key in config["paths"]:
            os.makedirs(config["paths"][key], exist_ok=True)
    return config
''')
    
    # ==================== src/models.py ====================
    _write_file(PROJECT_PATH, "src/models.py", '''import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from src.utils import load_config

config = load_config()

class LLMClient:
    _instance = None
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        self.config = config["llm"]["local"]
        self.model_path = self.config["model_path"]
        self.device = self.config["device"]
        self.max_length = self.config.get("max_length", 2048)
        self.temperature = self.config.get("temperature", 0.7)
        self.model = None
        self.tokenizer = None
    
    def _load_model(self):
        if self.model is not None:
            return
        print(f"🔄 加载模型: {self.model_path}")
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"模型未找到: {self.model_path}")
        
        quant_config = None
        if self.config.get("use_quantization", True):
            try:
                from transformers import BitsAndBytesConfig
                quant_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4"
                )
                print("✅ 启用4bit量化")
            except ImportError:
                print("⚠️ bitsandbytes未安装")
        
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path, trust_remote_code=True,
            device_map="auto" if self.device == "cuda" else None,
            quantization_config=quant_config,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
        )
        print(f"✅ 模型加载完成")
    
    def chat(self, messages, temperature=None):
        self._load_model()
        temp = temperature or self.temperature
        prompt = ""
        for msg in messages:
            if msg["role"] == "system":
                prompt += f"<|im_start|>system\\n{msg['content']}<|im_end|>\\n"
            elif msg["role"] == "user":
                prompt += f"<|im_start|>user\\n{msg['content']}<|im_end|>\\n"
            elif msg["role"] == "assistant":
                prompt += f"<|im_start|>assistant\\n{msg['content']}<|im_end|>\\n"
        prompt += "<|im_start|>assistant\\n"
        
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            outputs = self.model.generate(**inputs, max_new_tokens=self.max_length,
                                         temperature=temp, do_sample=temp>0, top_p=0.9)
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=False)
        if "<|im_start|>assistant\\n" in response:
            response = response.split("<|im_start|>assistant\\n")[-1]
        if "<|im_end|>" in response:
            response = response.split("<|im_end|>")[0]
        return response.strip()
    
    def check_model_exists(self):
        return os.path.exists(self.model_path) and os.path.exists(os.path.join(self.model_path, "config.json"))

def check_model():
    return LLMClient().check_model_exists()
''')
    
    # ==================== src/memory.py ====================
    _write_file(PROJECT_PATH, "src/memory.py", '''import sqlite3
import os
from datetime import datetime
from src.utils import load_config

config = load_config()
DB_PATH = config["paths"]["memory_db_path"]

def ensure_db_dir():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

def init_db():
    ensure_db_dir()
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(''CREATE TABLE IF NOT EXISTS history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT, role TEXT, content TEXT, timestamp DATETIME)'')
    c.execute(''CREATE TABLE IF NOT EXISTS profile (key TEXT PRIMARY KEY, value TEXT)'')
    conn.commit()
    conn.close()

def add_message(session_id, role, content):
    ensure_db_dir()
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("INSERT INTO history (session_id, role, content, timestamp) VALUES (?,?,?,?)",
              (session_id, role, content, datetime.now()))
    conn.commit()
    conn.close()

def get_recent_messages(session_id, limit=10):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT role, content FROM history WHERE session_id=? ORDER BY timestamp DESC LIMIT ?",
              (session_id, limit))
    rows = c.fetchall()
    conn.close()
    return [(r[0], r[1]) for r in reversed(rows)]

def set_research_topic(session_id, topic):
    ensure_db_dir()
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("REPLACE INTO profile (key, value) VALUES (?, ?)", (f"topic_{session_id}", topic))
    conn.commit()
    conn.close()

def get_research_topic(session_id):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT value FROM profile WHERE key=?", (f"topic_{session_id}",))
    row = c.fetchone()
    conn.close()
    return row[0] if row else None
''')
    
    # ==================== src/rag_retriever.py ====================
    _write_file(PROJECT_PATH, "src/rag_retriever.py", '''import os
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
            name="medical_papers", embedding_function=self.embed_fn
        )
    
    def add_chunks(self, documents, ids, metadatas):
        if documents:
            self.collection.add(documents=documents, ids=ids, metadatas=metadatas)
    
    def retrieve(self, query, top_k=None):
        if top_k is None:
            top_k = config["retrieval"]["top_k"]
        if self.collection.count() == 0:
            return [], []
        results = self.collection.query(query_texts=[query], n_results=top_k)
        return results["documents"][0], results["metadatas"][0]
    
    def count(self):
        return self.collection.count()
''')
    
    # ==================== src/agent.py ====================
    _write_file(PROJECT_PATH, "src/agent.py", '''from src.models import LLMClient
from src.rag_retriever import MedicalRAG
from src.memory import get_recent_messages, add_message, get_research_topic

llm = LLMClient()
rag = MedicalRAG()

class MedicalAgent:
    def __init__(self, session_id="default"):
        self.session_id = session_id
    
    def run(self, user_input):
        history = get_recent_messages(self.session_id)
        topic = get_research_topic(self.session_id)
        retrieved_docs, metas = rag.retrieve(user_input)
        
        if retrieved_docs:
            retrieval_context = "\\n\\n".join([
                f"[文献: {m.get('source', 'unknown')}]\\n{d[:800]}..."
                for d, m in zip(retrieved_docs, metas)
            ])
        else:
            retrieval_context = "（暂无相关文献，请先构建知识库）"
        
        topic_context = f"用户研究方向：{topic}\\n" if topic else ""
        system_prompt = f"""你是医学文献分析专家。请基于以下文献片段回答问题。

{topic_context}
=== 检索到的文献片段 ===
{retrieval_context}
=== 文献片段结束 ===

要求：
1. 优先使用文献中的信息回答
2. 如果文献信息不足，结合你的医学知识补充
3. 回答要准确、专业、简洁
4. 引用文献时标注来源"""
        
        messages = [{"role": "system", "content": system_prompt},
                   {"role": "user", "content": user_input}]
        answer = llm.chat(messages)
        add_message(self.session_id, "user", user_input)
        add_message(self.session_id, "assistant", answer)
        return answer
''')
    
    # ==================== scripts/download_model.py ====================
    _write_file(PROJECT_PATH, "scripts/download_model.py", '''#!/usr/bin/env python3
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
''')
    
    # ==================== scripts/data_processing.py ====================
    _write_file(PROJECT_PATH, "scripts/data_processing.py", '''#!/usr/bin/env python3
import os
import sys
import hashlib
import json
from tqdm import tqdm
import fitz
from langchain.text_splitters import RecursiveCharacterTextSplitter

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
    text = re.sub(r'\\s+', ' ', text)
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
''')
    
    # ==================== scripts/build_vector_db.py ====================
    _write_file(PROJECT_PATH, "scripts/build_vector_db.py", '''#!/usr/bin/env python3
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
''')
    
    # ==================== web/app.py ====================
    _write_file(PROJECT_PATH, "web/app.py", '''from fastapi import FastAPI
from pydantic import BaseModel
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.agent import MedicalAgent
from src.memory import set_research_topic, get_research_topic

app = FastAPI(title="Medical Paper Agent")

class Query(BaseModel):
    session_id: str = "default"
    question: str

class Topic(BaseModel):
    session_id: str
    topic: str

class Response(BaseModel):
    answer: str

@app.post("/ask", response_model=Response)
async def ask(query: Query):
    agent = MedicalAgent(session_id=query.session_id)
    answer = agent.run(query.question)
    return Response(answer=answer)

@app.post("/set_topic")
async def set_topic(topic: Topic):
    set_research_topic(topic.session_id, topic.topic)
    return {"status": "ok", "topic": topic.topic}

@app.get("/get_topic/{session_id}")
async def get_topic(session_id: str):
    topic = get_research_topic(session_id)
    return {"session_id": session_id, "topic": topic}

@app.get("/health")
async def health():
    return {"status": "ok"}
''')
    
    # 完成
    print("\n" + "=" * 50)
    print(f"✅ 项目创建成功！")
    print(f"📁 项目位置: {PROJECT_PATH}")
    print("=" * 50)
    print("\n📋 下一步操作:")
    print(f"  cd {PROJECT_PATH}")
    print("  conda activate agent")
    print("  pip install -r requirements.txt")
    print("  python scripts/download_model.py")
    print("  python run.py")

if __name__ == "__main__":
    create_project()