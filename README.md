# 🧬 Medical Paper Agent - 医学文献智能体

基于 RAG + ReAct Agent 的医学文献智能问答系统。支持本地 PDF 文献库检索、在线学术论文搜索、B站视频检索、研究方向管理、对话记忆等核心功能。

## 📌 项目背景

科研人员在查阅医学文献时，常面临以下痛点：
- 文献数量庞大，难以快速找到相关内容
- 跨文献信息整合耗时费力
- 缺乏智能化的研究助手

本项目旨在构建一个**本地化、可私有部署**的医学文献智能体，帮助研究人员高效检索文献、获取研究热点、推荐研究方向。

## ✨ 核心功能

| 功能模块 | 说明 |
|---------|------|
| 📚 **文献 RAG 检索** | 基于向量数据库的本地 PDF 全文检索 |
| 🔍 **在线学术搜索** | 通过 Crossref/PubMed API 检索学术论文 |
| 🎬 **B站视频搜索** | 检索 B站医学相关科普视频 |
| 🧠 **研究方向管理** | 设置/修改/查询研究方向，长期记忆 |
| 💡 **研究热点推荐** | 获取当前医学 AI 研究趋势 |
| 💬 **对话记忆** | 分层记忆系统（短期向量+长期摘要） |
| 🔗 **链接跳转** | 返回结果中的 DOI/URL 可直接点击访问 |
| 🌐 **Web 界面** | 基于 React + TailwindCSS 的聊天界面 |


## 🚀 安装与运行
### 1. 克隆项目
git clone https://github.com/你的用户名/medical_paper_agent.git
cd medical_paper_agent

### 2. 创建环境，安装依赖
conda create -n agent python=3.10
conda activate agent
pip install -r requirements.txt
pip install torch==2.2.1 torchvision==0.17.1 --index-url https://download.pytorch.org/whl/cu118

### 3. 构建知识库
准备论文：将您的医学 PDF 论文放入 data/papers/ 目录。
构建知识库：
python scripts/data_processing.py   # 清洗、分块
python scripts/build_vector_db.py   # 构建向量库

### 4. 下载模型
#### 设置镜像环境变量
set HF_ENDPOINT=https://hf-mirror.com
#### 下载 7B 模型
huggingface-cli download Qwen/Qwen2-7B-Instruct --local-dir models/Qwen2-7B-Instruct --local-dir-use-symlinks False
#### 从 HuggingFace 下载 Qwen2-7B GGUF
pip install huggingface-hub
huggingface-cli download Qwen/Qwen2-7B-Instruct-GGUF qwen2-7b-instruct-q4_0.gguf --local-dir models/

### 5. 后端运行
命令行模式：
python run.py
Web 服务：
uvicorn web.app:app --host 0.0.0.0 --port 8000
### 6. 测试 API
python -c "import requests; print(requests.post('http://127.0.0.1:8000/ask', json={'session_id':'test','question':'你好'}).json())"



## 🚀 完整项目启动步骤
### 1. 先启动后端
cd C:\Users\DELL\Desktop\medical_paper_agent
uvicorn web.app:app --host 0.0.0.0 --port 8000 --reload

#### 输出示例
(agent) C:\Users\DELL\Desktop\medical_paper_agent>uvicorn web.app:app --host 127.0.0.1 --port 8000
🔄 加载 GGUF 模型: models/qwen2-7b-instruct-q4_0.gguf
✅ GGUF 模型加载完成
INFO:     Started server process [29644]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)

### 2. 再启动前端
打开新的终端：
git clone https://github.com/bai-yf/research-buddy.git
cd C:\Users\DELL\Desktop\research-buddy
npm install   # 首次运行需要安装依赖
npm run dev

#### 输出示例
  VITE v5.4.19  ready in 163 ms

  ➜  Local:   http://localhost:8080/
  ➜  Network: http://10.19.126.202:8080/
  ➜  press h + enter to show help


### 若前端不在本地运行
#### 1：下载 ngrok
打开浏览器访问：https://ngrok.com/download

选择 Windows 版本下载

解压下载的 ngrok-v3-stable-windows-amd64.zip

把 ngrok.exe 放到桌面或任意文件夹

#### 2：注册并获取 token
访问 https://dashboard.ngrok.com/signup 注册账号（免费）

登录后，在 Dashboard 找到你的 Authtoken

#### 3：在 ngrok 文件夹中运行
(1) 进入 ngrok.exe 所在的文件夹
cd C:\Users\DELL\Desktop
(2)或者直接在你解压的文件夹里打开终端
(3)配置 token（只需一次）
ngrok config add-authtoken 你的token

##### 端1：启动后端
cd C:\Users\DELL\Desktop\medical_paper_agent
conda activate agent
uvicorn web.app:app --host 0.0.0.0 --port 8000

##### 终端2：启动 ngrok（在 ngrok.exe 所在目录）
ngrok http 8000
看到这个输出就成功了：
Forwarding  https://fragrant-name-unmindful.ngrok-free.dev  -> http://localhost:8000
把 https://fragrant-name-unmindful.ngrok-free.dev 复制给 Lovable 前端 api.ts 文件的 baseURL。

#### Python 自带的穿透工具
如果不想下载，可以用 localtunnel：
##### 安装
npm install -g localtunnel
##### 运行
lt --port 8000
这会返回一个公网地址，如 https://xxxx.loca.lt

# 问题：
1.工具可以再多点
2.如果要求生成文档，app什么的，要可以下载
3. 后端太慢，不在本地，ngrok免费版允许响应时间不够，暂不能用



# 数据结构
数据库	用途	存储内容
ChromaDB（向量数据库）	RAG 检索	PDF 论文的向量 + 文本块
SQLite（关系数据库）	对话记忆	聊天历史、研究方向、会话ID

# memory
用户输入
    ↓
┌─────────────────────────────────────────────────────────┐
│                    记忆检索层                            │
├─────────────────────────────────────────────────────────┤
│  短期记忆（向量）    长期记忆（摘要）    研究方向（固定）  │
│  - 最近N轮对话       - 历史对话摘要      - 用户研究领域   │
│  - 语义检索相关      - 按时间压缩        - 始终加载       │
└─────────────────────────────────────────────────────────┘
    ↓
合并 → 构建 Prompt → LLM
