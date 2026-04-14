# web/app.py
from fastapi import FastAPI
from pydantic import BaseModel
from src.agent import MedicalAgent
from src.memory import set_research_topic, get_research_topic, init_db
from fastapi.middleware.cors import CORSMiddleware

init_db()

app = FastAPI()

# 允许跨域（让前端能调用）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class Query(BaseModel):
    session_id: str = "default"
    question: str

class TopicRequest(BaseModel):
    session_id: str
    topic: str

@app.post("/ask")
async def ask(query: Query):
    print(f"📨 收到: session={query.session_id}, question={query.question}")
    agent = MedicalAgent(session_id=query.session_id)
    answer = agent.run(query.question)
    return {"answer": answer}

@app.post("/set_topic")
async def set_topic(req: TopicRequest):
    set_research_topic(req.session_id, req.topic)
    return {"status": "ok", "topic": req.topic}

@app.get("/get_topic/{session_id}")
async def get_topic(session_id: str):
    topic = get_research_topic(session_id)
    return {"session_id": session_id, "topic": topic}

@app.get("/health")
async def health():
    return {"status": "ok"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
    