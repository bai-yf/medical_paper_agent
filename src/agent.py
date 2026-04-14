# src/agent.py
from typing import Dict, List
from src.models import llm
from src.rag_retriever import MedicalRAG
from src.memory import get_recent_messages, add_message, get_research_topic, set_research_topic,get_full_context
from src.intent import intent_classifier
from src.utils import load_config
# 在文件顶部添加
from src.tools.web_tools import search_bilibili, fetch_url, search_academic_papers
config = load_config()
rag = MedicalRAG()

# 工具定义（用于 Function Calling）
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "set_research_topic",
            "description": "设置或修改用户的研究方向",
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {"type": "string", "description": "研究方向名称"}
                },
                "required": ["topic"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_hot_topics",
            "description": "获取当前医学AI领域的研究热点",
            "parameters": {"type": "object", "properties": {}}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "suggest_directions",
            "description": "当用户没思路时推荐研究方向",
            "parameters": {"type": "object", "properties": {}}
        }
    }
]


class MedicalAgent:
    def __init__(self, session_id="default"):
        self.session_id = session_id
        self.last_suggestions = []
        self.max_iterations = config["agent"].get("max_iterations", 5)
        # 获取 Agent 模式配置
        self.agent_mode = config["agent"].get("type", "simple")
        print(f"🎯 Agent 模式: {self.agent_mode}")
    
    def run(self, user_input: str) -> str:
        """主运行函数 - 根据配置选择模式"""
        
        # 快速检查：数字选择建议（所有模式通用）
        if user_input.strip().isdigit() and 1 <= int(user_input.strip()) <= 9:
            index = int(user_input.strip()) - 1
            if 0 <= index < len(self.last_suggestions):
                print(f"📖 您选择了: {self.last_suggestions[index]}")
                return self._normal_query(self.last_suggestions[index])
            return f"❌ 无效选择"
        
        # 根据模式分发
        if self.agent_mode == "react":
            return self._run_react_mode(user_input)
        elif self.agent_mode == "function_calling":
            return self._run_function_calling_mode(user_input)
        else:
            return self._run_simple_mode(user_input)
    
    # ========== Simple 模式（原有的关键词/Embedding） ==========
    
    def _run_simple_mode(self, user_input: str) -> str:
        """Simple 模式：使用关键词或 Embedding 意图识别"""
        intent_method = config["intent"]["method"]
        
        if intent_method == "function_calling":
            # 实际上 simple 模式不应该用 function_calling，但兼容处理
            return self._run_function_calling_mode(user_input)
        else:
            intent_type = intent_classifier.classify(user_input)
            
            if intent_type == "select_suggestion":
                return self._handle_suggestion_selection(user_input)
            elif intent_type == "set_topic":
                topic = intent_classifier.extract_topic(user_input)
                if topic:
                    set_research_topic(self.session_id, topic)
                    return f"✅ 研究方向已设置为「{topic}」"
                return "❌ 请告诉我你想研究什么方向"
            elif intent_type == "hot_topics":
                return self._get_hot_topics()
            elif intent_type == "need_suggestions":
                return self._show_suggestions()
            else:
                return self._normal_query(user_input)
    
    # ========== Function Calling 模式 ==========
    
    def _run_function_calling_mode(self, user_input: str) -> str:
        """Function Calling 模式：让 LLM 决定调用哪个工具"""
        from src.intent.function_calling_intent import FunctionCallingIntent
        fc_intent = FunctionCallingIntent()
        intent_result = fc_intent.classify_with_llm(user_input, llm, TOOLS)
        
        if intent_result["type"] == "set_topic":
            topic = intent_result.get("topic", "")
            if topic:
                set_research_topic(self.session_id, topic)
                return f"✅ 研究方向已设置为「{topic}」"
            return "❌ 请告诉我你想研究什么方向"
        elif intent_result["type"] == "hot_topics":
            return self._get_hot_topics()
        elif intent_result["type"] == "need_suggestions":
            return self._show_suggestions()
        else:
            return self._normal_query(user_input)
    
    # ========== ReAct 模式 ==========
    
    def _run_react_mode(self, user_input: str) -> str:
        """ReAct 模式：思考-行动-观察循环（集成分层记忆）"""
        print("\n" + "=" * 50)
        print("🧠 ReAct 模式启动")
        print("=" * 50)
        
        # ========== 新增：获取分层记忆上下文 ==========
        memory_context = get_full_context(
            session_id=self.session_id,
            query=user_input,
            max_recent=8,
            max_vector=3
        )
        
        topic = get_research_topic(self.session_id)
        
        # 构建包含记忆的提示
        prompt = self._build_react_prompt_with_memory(user_input, memory_context, topic)
        messages = [{"role": "user", "content": prompt}]
        
        for iteration in range(self.max_iterations):
            print(f"\n--- 迭代 {iteration + 1} ---")
            
            response = llm.chat(messages, temperature=0.1)
            print(f"🤖 模型输出:\n{response}")
            
            if "Final Answer:" in response:
                final_answer = response.split("Final Answer:")[-1].strip()
                print(f"\n✅ 最终回答:\n{final_answer}")
                # 保存到记忆
                add_message(self.session_id, "user", user_input)
                add_message(self.session_id, "assistant", final_answer)
                return final_answer
            
            action, action_input = self._parse_react_action(response)
            
            if action:
                print(f"🔧 执行工具: {action}({action_input})")
                observation = self._execute_react_action(action, action_input)
                print(f"📊 真实观察结果: {observation[:200]}...")
                
                messages.append({"role": "assistant", "content": response})
                messages.append({"role": "user", "content": f"Observation: {observation}\n\n请继续。如果信息足够，输出 Final Answer；如果不够，继续输出 Action。"})
            else:
                if len(response) > 50:
                    add_message(self.session_id, "user", user_input)
                    add_message(self.session_id, "assistant", response)
                    return response
                else:
                    messages.append({"role": "assistant", "content": response})
                    messages.append({"role": "user", "content": "请按照格式输出 Action 和 Action Input，或者输出 Final Answer。"})
        
        return "抱歉，无法在限定步骤内完成任务。"
    
    def _build_react_prompt_with_memory(self, user_input: str, memory_context: str, topic: str) -> str:
        """使用分层记忆构建 ReAct 提示词"""
        
        return f"""你是医学研究助手，使用 ReAct 模式。

    【当前研究方向】
    {topic if topic else "未设置"}

    【记忆上下文（包含历史对话摘要和相关记忆）】
    {memory_context}

    【可用工具：只能用这些！】
    1. search_papers(query) - **搜索本地文献库**，获取论文内容作为知识补充，不返回引用格式
    2. search_academic_papers(query) - 在线搜索学术论文（Crossref/PubMed），返回标题、作者、链接
    3. search_bilibili(query) - 搜索B站视频，返回视频标题、作者、播放量、链接
    4. fetch_webpage(url) - 抓取任意网页内容，返回标题、正文摘要、来源链接
    5. get_hot_topics() - 获取医学AI研究热点
    6. suggest_directions() - 推荐研究方向
    7. set_research_topic(topic) - 设置研究方向
    8. explain_term(term) - 解释医学术语

    【重要】
    - 在线搜索结果都会包含来源链接，用户可以直接点击跳转
    - search_papers 的 query 必须具体，不能是"未设置"
    - 需要参考文献/引用出处时，使用 search_academic_papers
    - 需要深入阅读解释时，使用 search_papers
    - Observation 由系统自动返回，你不需要也不能自己写
    - 看到系统返回的 Observation 后，你才能输出 Final Answer

    【格式】
    Thought: 我需要做什么
    Action: 工具名
    Action Input: 参数

    用户问题：{user_input}

    开始："""
    
    def _parse_react_action(self, text: str) -> tuple:
        """解析 ReAct 的 Action"""
        import re
        action_match = re.search(r'Action:\s*(\w+)', text)
        input_match = re.search(r'Action Input:\s*(.+?)(?=\n\w+:|$)', text, re.DOTALL)
        
        if action_match:
            action = action_match.group(1)
            action_input = {}
            if input_match:
                input_str = input_match.group(1).strip().strip('"').strip("'")
                action_input = {"query": input_str} if input_str else {}
            return action, action_input
        return None, None
    
    def _execute_react_action(self, action: str, action_input: dict) -> str:
        """执行 ReAct 工具"""
        if action == "search_papers":
            return self._search_papers_impl(action_input.get("query", ""))
        elif action == "get_hot_topics":
            return self._get_hot_topics()
        elif action == "suggest_directions":
            return self._suggest_directions_impl()
        elif action == "set_research_topic":
            topic = action_input.get("topic", action_input.get("query", ""))
            set_research_topic(self.session_id, topic)
            return f"研究方向已设置为「{topic}」"
        elif action == "explain_term":
            return self._explain_term_impl(action_input.get("query", ""))
        elif action == "get_current_topic":
            topic = get_research_topic(self.session_id)
            return topic if topic else "未设置"
        
        # ========== 新增工具 ==========
        elif action == "search_bilibili":
            from src.tools.web_tools import search_bilibili
            return search_bilibili(action_input.get("query", ""))
        
        elif action == "fetch_webpage":
            from src.tools.web_tools import fetch_url
            result = fetch_url(action_input.get("url", ""))
            if result.get("success"):
                return f"【{result.get('title')}】\n{result.get('content')}\n来源: {result.get('source_url')}"
            return f"抓取失败: {result.get('error')}"
        
        elif action == "search_academic_papers":
            from src.tools.web_tools import search_academic_papers
            return search_academic_papers(action_input.get("query", ""))
        
        else:
            return f"未知工具: {action}"
    
    def _search_papers_impl(self, query: str) -> str:
        """搜索论文实现"""
        topic = get_research_topic(self.session_id)
        enhanced_query = f"{topic} {query}" if topic else query
        
        try:
            results = rag.collection.query(
                query_texts=[enhanced_query],
                n_results=3,
                include=["documents", "metadatas", "distances"]
            )
            docs = results["documents"][0] if results["documents"] else []
            if not docs:
                return "未找到相关论文"
            
            output = f"找到 {len(docs)} 篇相关论文：\n"
            for i, doc in enumerate(docs[:3], 1):
                output += f"\n{i}. {doc[:300]}...\n"
            return output
        except Exception as e:
            return f"搜索失败: {e}"
    
    def _suggest_directions_impl(self) -> str:
        """推荐方向实现"""
        topic = get_research_topic(self.session_id)
        if topic:
            prompt = f"请推荐5个关于「{topic}」的细分研究方向，每个方向一句话说明。"
        else:
            prompt = "请推荐5个当前热门的医学AI研究方向，每个方向一句话说明。"
        
        messages = [{"role": "system", "content": "你是医学研究专家。"}, {"role": "user", "content": prompt}]
        return llm.chat(messages)
    
    def _explain_term_impl(self, term: str) -> str:
        """解释术语实现"""
        messages = [{"role": "system", "content": "你是医学专家。"}, {"role": "user", "content": f"解释：{term}"}]
        return llm.chat(messages)
    
    # ========== 通用方法 ==========
    
    def _normal_query(self, user_input: str) -> str:
        """RAG 查询 + 分层记忆"""
        topic = get_research_topic(self.session_id)
        enhanced_query = f"{topic} {user_input}" if topic else user_input
        print(f"🔍 检索: {enhanced_query[:50]}...")
        
        # ========== 1. 获取分层记忆上下文 ==========
        memory_context = get_full_context(
            session_id=self.session_id,
            query=user_input,
            max_recent=8,      # 最近8条消息
            max_vector=3       # 检索3条相关记忆
        )
        
        try:
            # ========== 2. RAG 检索 ==========
            results = rag.collection.query(
                query_texts=[enhanced_query], 
                n_results=config["retrieval"]["top_k"],
                include=["documents", "metadatas", "distances"]
            )
            
            docs = results["documents"][0] if results["documents"] else []
            metas = results["metadatas"][0] if results["metadatas"] else []
            distances = results["distances"][0] if results["distances"] else []
            
            relevant_docs = []
            for doc, meta, dist in zip(docs, metas, distances):
                similarity = 1 / (1 + dist)
                if similarity >= config["retrieval"].get("similarity_threshold", 0.3):
                    relevant_docs.append(doc)
            
            # ========== 3. 构建文献上下文 ==========
            if relevant_docs:
                paper_context = "\n\n".join([f"[文献]\n{d[:600]}..." for d in relevant_docs[:3]])
                print(f"✅ 找到 {len(relevant_docs)} 篇相关文献")
            else:
                paper_context = "（未找到相关文献）"
                print(f"⚠️ 未找到相关文献")
            
            # ========== 4. 构建完整系统提示（记忆 + 文献 + 研究方向）==========
            system_prompt = f"""你是医学文献分析专家。

    【用户研究方向】
    {topic if topic else "未设置"}

    {memory_context}

    【检索到的文献】
    {paper_context}

    【回答要求】
    1. 优先使用文献中的信息回答，引用时标注来源
    2. 结合历史对话上下文，保持连贯
    3. 如果文献不足，基于你的医学知识回答
    4. 回答要准确、专业、简洁"""

            answer = llm.chat([
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_input}
            ])
            
        except Exception as e:
            print(f"⚠️ RAG 检索失败: {e}")
            # 降级：只用记忆回答
            system_prompt = f"""你是医学文献分析专家。

    【用户研究方向】
    {topic if topic else "未设置"}

    {memory_context}

    请基于以上信息和你的医学知识回答用户问题。"""

            answer = llm.chat([
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_input}
            ])
        
        # ========== 5. 保存到记忆系统 ==========
        add_message(self.session_id, "user", user_input)
        add_message(self.session_id, "assistant", answer)
        
        # 重要：将当前对话存入向量记忆（供未来检索）
        from src.memory import add_to_vector_memory
        add_to_vector_memory(self.session_id, f"用户问: {user_input}", importance=2)
        add_to_vector_memory(self.session_id, f"助手答: {answer[:300]}", importance=1)
        
        return answer
    def _get_hot_topics(self) -> str:
        messages = [{"role": "system", "content": "你是医学AI专家。列出5个最热门的医学AI研究方向。"}, {"role": "user", "content": "研究热点有哪些？"}]
        return llm.chat(messages)
    
    def _show_suggestions(self) -> str:
        topic = get_research_topic(self.session_id)
        if topic:
            self.last_suggestions = [
                f"关于「{topic}」的核心论文有哪些？",
                f"「{topic}」最新的研究进展？",
                f"「{topic}」可以探索哪些细分领域？",
            ]
        else:
            self.last_suggestions = ["设置研究方向（输入：方向: XXX）", "查看研究热点（输入：热点）"]
        
        result = "\n🤖 建议：\n"
        for i, sug in enumerate(self.last_suggestions, 1):
            result += f"\n   {i}. {sug}"
        return result
    
    def _handle_suggestion_selection(self, user_input: str) -> str:
        index = int(user_input.strip()) - 1
        if 0 <= index < len(self.last_suggestions):
            return self._normal_query(self.last_suggestions[index])
        return "❌ 无效选择"