# src/memory.py - 分层记忆系统（支持 ReAct 并发）

import sqlite3
import os
import json
import numpy as np
import time
import random
from datetime import datetime, timedelta
from typing import List, Tuple, Dict, Any
from src.utils import load_config

config = load_config()
DB_PATH = config["paths"]["memory_db_path"]
EMBEDDING_MODEL = None  # 延迟加载

# ========== 数据库连接管理（解决锁问题）==========

def get_db_connection():
    """获取数据库连接，带重试机制和 WAL 模式"""
    max_retries = 5
    for i in range(max_retries):
        try:
            conn = sqlite3.connect(DB_PATH, timeout=20, isolation_level=None)
            conn.execute("PRAGMA journal_mode=WAL")  # WAL 模式减少锁
            conn.execute("PRAGMA synchronous=NORMAL")  # 平衡性能和安全
            conn.execute("PRAGMA cache_size=-10000")  # 10MB 缓存
            return conn
        except sqlite3.OperationalError as e:
            if "locked" in str(e) and i < max_retries - 1:
                wait_time = random.uniform(0.1, 0.5) * (i + 1)
                time.sleep(wait_time)
                continue
            raise e
    raise sqlite3.OperationalError("数据库连接失败，已达最大重试次数")

def execute_with_retry(func, *args, **kwargs):
    """带重试的函数执行"""
    max_retries = 3
    for i in range(max_retries):
        try:
            return func(*args, **kwargs)
        except sqlite3.OperationalError as e:
            if "locked" in str(e) and i < max_retries - 1:
                time.sleep(0.2 * (i + 1))
                continue
            raise e

def get_embedding_model():
    """延迟加载 embedding 模型"""
    global EMBEDDING_MODEL
    if EMBEDDING_MODEL is None:
        from sentence_transformers import SentenceTransformer
        EMBEDDING_MODEL = SentenceTransformer(config["embedding"]["model_name"])
        print("✅ 记忆 Embedding 模型加载完成")
    return EMBEDDING_MODEL

def ensure_db_dir():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

def init_db():
    ensure_db_dir()
    conn = get_db_connection()
    c = conn.cursor()
    
    # 1. 原始对话历史
    c.execute("""CREATE TABLE IF NOT EXISTS history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT, 
        role TEXT, 
        content TEXT, 
        timestamp DATETIME
    )""")
    
    # 2. 研究方向
    c.execute("""CREATE TABLE IF NOT EXISTS profile (
        key TEXT PRIMARY KEY, 
        value TEXT
    )""")
    
    # 3. 向量记忆表
    c.execute("""CREATE TABLE IF NOT EXISTS vector_memory (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT,
        content TEXT,
        embedding BLOB,
        importance INTEGER DEFAULT 1,
        timestamp DATETIME
    )""")
    
    # 4. 摘要记忆表
    c.execute("""CREATE TABLE IF NOT EXISTS summary_memory (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT,
        summary TEXT,
        key_points TEXT,
        start_time DATETIME,
        end_time DATETIME,
        created_at DATETIME
    )""")
    
    conn.commit()
    conn.close()

# ========== 1. 研究方向（永久记忆）==========

def set_research_topic(session_id, topic):
    ensure_db_dir()
    conn = get_db_connection()
    c = conn.cursor()
    c.execute("REPLACE INTO profile (key, value) VALUES (?, ?)", (f"topic_{session_id}", topic))
    conn.commit()
    conn.close()

def get_research_topic(session_id):
    conn = get_db_connection()
    c = conn.cursor()
    c.execute("SELECT value FROM profile WHERE key=?", (f"topic_{session_id}",))
    row = c.fetchone()
    conn.close()
    return row[0] if row else None

# ========== 2. 短期记忆（向量检索）==========

def add_to_vector_memory(session_id, content, importance=1):
    """将重要对话存入向量记忆"""
    ensure_db_dir()
    
    if len(content) < 10:
        return
    
    model = get_embedding_model()
    embedding = model.encode(content, normalize_embeddings=True)
    
    conn = get_db_connection()
    c = conn.cursor()
    c.execute("""
        INSERT INTO vector_memory (session_id, content, embedding, importance, timestamp)
        VALUES (?, ?, ?, ?, ?)
    """, (session_id, content, embedding.tobytes(), importance, datetime.now()))
    conn.commit()
    conn.close()

def retrieve_similar_memories(session_id, query, top_k=5, min_importance=1) -> List[Tuple[str, float]]:
    """从向量记忆中检索相关记忆"""
    conn = get_db_connection()
    c = conn.cursor()
    
    c.execute("""
        SELECT content, embedding, importance 
        FROM vector_memory 
        WHERE session_id=? AND importance >= ?
        ORDER BY timestamp DESC
        LIMIT 100
    """, (session_id, min_importance))
    rows = c.fetchall()
    conn.close()
    
    if not rows:
        return []
    
    model = get_embedding_model()
    query_vec = model.encode(query, normalize_embeddings=True)
    
    results = []
    for content, emb_bytes, importance in rows:
        emb_vec = np.frombuffer(emb_bytes, dtype=np.float32)
        sim = np.dot(query_vec, emb_vec) / (np.linalg.norm(query_vec) * np.linalg.norm(emb_vec) + 1e-8)
        sim = sim * (1 + 0.1 * importance)
        results.append((content, sim))
    
    results.sort(key=lambda x: x[1], reverse=True)
    return results[:top_k]

# ========== 3. 长期记忆（摘要）==========

def add_summary(session_id, summary, key_points: List[str]):
    """添加对话摘要"""
    ensure_db_dir()
    conn = get_db_connection()
    c = conn.cursor()
    c.execute("""
        INSERT INTO summary_memory (session_id, summary, key_points, start_time, end_time, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (session_id, summary, json.dumps(key_points), datetime.now(), datetime.now(), datetime.now()))
    conn.commit()
    conn.close()

def get_summaries(session_id, limit=3) -> List[Dict]:
    """获取最近的摘要"""
    conn = get_db_connection()
    c = conn.cursor()
    c.execute("""
        SELECT summary, key_points, created_at 
        FROM summary_memory 
        WHERE session_id=? 
        ORDER BY created_at DESC 
        LIMIT ?
    """, (session_id, limit))
    rows = c.fetchall()
    conn.close()
    
    return [
        {"summary": r[0], "key_points": json.loads(r[1]), "created_at": r[2]}
        for r in rows
    ]

def auto_summarize(session_id, force=False):
    """自动生成摘要（每10轮或强制）"""
    from src.models import llm
    
    conn = get_db_connection()
    c = conn.cursor()
    
    # 获取最后一条摘要的 ID
    c.execute("SELECT COALESCE(MAX(id), 0) FROM summary_memory WHERE session_id=?", (session_id,))
    last_summary_id = c.fetchone()[0]
    
    # 获取未摘要的消息
    c.execute("""
        SELECT id, role, content FROM history 
        WHERE session_id=? AND id > ?
        ORDER BY id ASC
    """, (session_id, last_summary_id))
    new_messages = c.fetchall()
    conn.close()
    
    if not force and len(new_messages) < 8:
        return
    
    if len(new_messages) < 2:
        return
    
    conversation = "\n".join([
        f"{'用户' if r[1]=='user' else '助手'}: {r[2][:200]}"
        for r in new_messages
    ])
    
    prompt = f"""请总结以下对话，提取关键信息：

对话内容：
{conversation}

输出格式（JSON）：
{{"summary": "一句话总结", "key_points": ["关键点1", "关键点2", "关键点3"]}}"""

    try:
        response = llm.chat([{"role": "user", "content": prompt}])
        import re
        summary_match = re.search(r'"summary":\s*"([^"]+)"', response)
        key_points_match = re.search(r'"key_points":\s*\[(.*?)\]', response, re.DOTALL)
        
        summary = summary_match.group(1) if summary_match else "对话摘要"
        key_points = []
        if key_points_match:
            key_points = [kp.strip().strip('"') for kp in key_points_match.group(1).split(',')]
        
        add_summary(session_id, summary, key_points)
        print(f"📝 已生成摘要: {summary[:50]}...")
    except Exception as e:
        print(f"⚠️ 摘要生成失败: {e}")

# ========== 4. 添加消息（自动分层）==========

def add_message(session_id, role, content):
    """添加消息到记忆系统（自动分层）"""
    ensure_db_dir()
    conn = get_db_connection()
    c = conn.cursor()
    
    c.execute("INSERT INTO history (session_id, role, content, timestamp) VALUES (?,?,?,?)",
              (session_id, role, content, datetime.now()))
    
    importance = 1
    if role == "user" and len(content) > 20:
        importance = 2
    elif role == "assistant" and "文献" in content:
        importance = 2
    
    c.execute("SELECT COUNT(*) FROM history WHERE session_id=?", (session_id,))
    count = c.fetchone()[0]
    conn.commit()
    conn.close()
    
    if importance >= 1 and len(content) > 30:
        add_to_vector_memory(session_id, content[:500], importance)
    
    if count % 10 == 0:
        auto_summarize(session_id)

# ========== 5. 获取上下文（整合所有记忆）==========

def get_recent_messages(session_id, limit=10):
    """获取最近消息"""
    conn = get_db_connection()
    c = conn.cursor()
    c.execute("SELECT role, content FROM history WHERE session_id=? ORDER BY timestamp DESC LIMIT ?",
              (session_id, limit))
    rows = c.fetchall()
    conn.close()
    return [(r[0], r[1]) for r in reversed(rows)]

def get_full_context(session_id, query: str, max_recent=10, max_vector=5) -> str:
    """获取完整上下文（整合所有记忆层）"""
    context_parts = []
    
    # 1. 研究方向
    topic = get_research_topic(session_id)
    if topic:
        context_parts.append(f"【用户研究方向】\n{topic}")
    
    # 2. 长期摘要记忆
    try:
        summaries = get_summaries(session_id, limit=2)
        if summaries:
            summary_text = "【历史对话摘要】\n"
            for s in summaries:
                summary_text += f"- {s['summary']}\n"
                if s['key_points']:
                    summary_text += f"  关键点: {', '.join(s['key_points'][:3])}\n"
            context_parts.append(summary_text)
    except Exception as e:
        print(f"⚠️ 获取摘要失败: {e}")
    
    # 3. 向量记忆
    if query:
        try:
            similar_memories = retrieve_similar_memories(session_id, query, top_k=max_vector)
            if similar_memories:
                vector_text = "【相关历史记忆】\n"
                for content, score in similar_memories:
                    if score > 0.5:
                        vector_text += f"- {content[:150]}... (相关度: {score:.2f})\n"
                if vector_text != "【相关历史记忆】\n":
                    context_parts.append(vector_text)
        except Exception as e:
            print(f"⚠️ 向量检索失败: {e}")
    
    # 4. 最近对话
    recent = get_recent_messages(session_id, limit=max_recent)
    if recent:
        recent_text = "【最近对话】\n"
        for role, content in recent[-5:]:
            recent_text += f"{'用户' if role=='user' else '助手'}: {content[:200]}\n"
        context_parts.append(recent_text)
    
    return "\n\n".join(context_parts)

# ========== 6. 清理函数 ==========

def cleanup_old_memories(days=30):
    """清理旧记忆"""
    conn = get_db_connection()
    c = conn.cursor()
    
    cutoff = datetime.now() - timedelta(days=days)
    c.execute("DELETE FROM vector_memory WHERE timestamp < ? AND importance < 3", (cutoff,))
    c.execute("DELETE FROM history WHERE timestamp < ?", (cutoff,))
    
    conn.commit()
    conn.close()