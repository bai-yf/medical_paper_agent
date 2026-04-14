# src/react_agent.py
"""
ReAct Agent - 思考-行动-观察循环
让模型自己规划如何完成用户任务
"""

import re
import json
from typing import Dict, List, Any, Optional
from src.models import llm
from src.rag_retriever import MedicalRAG
from src.memory import get_research_topic, set_research_topic, add_message

rag = MedicalRAG()


class ReActAgent:
    """
    ReAct (Reasoning + Acting) Agent
    模型自己思考 -> 决定行动 -> 观察结果 -> 继续思考 -> 最终回答
    """
    
    def __init__(self, session_id: str = "default", max_iterations: int = 5):
        self.session_id = session_id
        self.max_iterations = max_iterations
        self.tools = self._register_tools()
    
    def _register_tools(self) -> Dict[str, callable]:
        """注册可用工具"""
        return {
            "search_papers": self._search_papers,
            "get_hot_topics": self._get_hot_topics,
            "suggest_directions": self._suggest_directions,
            "set_research_topic": self._set_research_topic,
            "get_current_topic": self._get_current_topic,
            "explain_term": self._explain_term,
        }
    
    # ========== 工具实现 ==========
    
    def _search_papers(self, query: str, top_k: int = 3) -> str:
        """搜索相关论文"""
        print(f"   📚 搜索论文: {query}")
        
        # 获取研究方向增强查询
        topic = get_research_topic(self.session_id)
        if topic:
            enhanced_query = f"{topic} {query}"
        else:
            enhanced_query = query
        
        try:
            results = rag.collection.query(
                query_texts=[enhanced_query],
                n_results=top_k,
                include=["documents", "metadatas", "distances"]
            )
            
            docs = results["documents"][0] if results["documents"] else []
            metas = results["metadatas"][0] if results["metadatas"] else []
            distances = results["distances"][0] if results["distances"] else []
            
            if not docs:
                return "未找到相关论文"
            
            output = f"找到 {len(docs)} 篇相关论文：\n"
            for i, (doc, meta, dist) in enumerate(zip(docs, metas, distances), 1):
                similarity = 1 / (1 + dist)
                output += f"\n{i}. [{meta.get('source', 'unknown')}] (相关度: {similarity:.2f})\n"
                output += f"   {doc[:300]}...\n"
            
            return output
        except Exception as e:
            return f"搜索失败: {e}"
    
    def _get_hot_topics(self) -> str:
        """获取研究热点"""
        print("   🔥 获取研究热点...")
        
        prompt = """请列出当前医学AI领域最热门的5个研究方向，每个方向用一句话说明。
格式：
1. 方向名称：简要说明"""
        
        messages = [
            {"role": "system", "content": "你是医学AI领域专家。"},
            {"role": "user", "content": prompt}
        ]
        
        return llm.chat(messages)
    
    def _suggest_directions(self, topic: str = None) -> str:
        """推荐研究方向"""
        if topic is None:
            topic = get_research_topic(self.session_id)
        
        if topic:
            prompt = f"""用户研究方向是「{topic}」。请推荐5个可以深入探索的细分方向或具体问题。
每个方向用一句话说明研究价值和可行性。"""
        else:
            prompt = """用户还没有设置研究方向。请推荐5个当前热门的医学AI研究方向。
每个方向用一句话说明研究价值和可行性。"""
        
        messages = [
            {"role": "system", "content": "你是医学研究方向和课题设计专家。"},
            {"role": "user", "content": prompt}
        ]
        
        return llm.chat(messages)
    
    def _set_research_topic(self, topic: str) -> str:
        """设置研究方向"""
        print(f"   📌 设置研究方向: {topic}")
        set_research_topic(self.session_id, topic)
        return f"研究方向已设置为「{topic}」"
    
    def _get_current_topic(self) -> str:
        """获取当前研究方向"""
        topic = get_research_topic(self.session_id)
        return topic if topic else "未设置研究方向"
    
    def _explain_term(self, term: str) -> str:
        """解释医学术语"""
        print(f"   📖 解释术语: {term}")
        
        prompt = f"""请用中文解释以下医学术语/缩写，要求简洁易懂：
{term}

如果是缩写，请给出全称。"""
        
        messages = [
            {"role": "system", "content": "你是医学知识专家。"},
            {"role": "user", "content": prompt}
        ]
        
        return llm.chat(messages)
    
    # ========== ReAct 核心循环 ==========
    
#     def _build_react_prompt(self, user_input: str, observations: List[str] = None) -> str:
#         """构建 ReAct 提示词"""
        
#         # 工具描述
#         tools_desc = """
# 可用工具：
# 1. search_papers(query: str) - 搜索相关论文，query是搜索关键词
# 2. get_hot_topics() - 获取当前研究热点
# 3. suggest_directions(topic: str) - 推荐研究方向，topic可选
# 4. set_research_topic(topic: str) - 设置用户的研究方向
# 5. get_current_topic() - 获取当前设置的研究方向
# 6. explain_term(term: str) - 解释医学术语

# 使用格式：
# Thought: 我需要思考下一步做什么
# Action: 工具名称
# Action Input: 工具参数（JSON格式）
# Observation: 工具返回结果
# ... (可以重复多次)
# Final Answer: 最终回答用户
# """
        
#         # 获取当前研究方向
#         current_topic = get_research_topic(self.session_id)
#         topic_context = f"当前研究方向：{current_topic}" if current_topic else "当前研究方向：未设置"
        
#         # 构建完整提示
#         prompt = f"""你是一个医学研究助手，使用 ReAct 模式帮助用户。

# {topic_context}

# {tools_desc}

# 用户问题：{user_input}

# 请开始你的思考-行动循环。每次只能做一个 Action，等待 Observation 后再继续。
# 当你认为已经收集到足够信息，输出 Final Answer。

# 现在开始："""

#         return prompt

    def _build_react_prompt(self, user_input: str) -> str:
        """构建 ReAct 提示词"""
        
        # 工具描述
        tools_desc = """
    可用工具：
    1. search_papers(query) - 搜索相关论文，返回真实文献摘要
    2. get_hot_topics() - 获取当前研究热点
    3. suggest_directions() - 推荐研究方向
    4. set_research_topic(topic) - 设置研究方向
    5. get_current_topic() - 获取当前研究方向
    6. explain_term(term) - 解释医学术语

    【重要规则】
    你只能输出 Thought 和 Action，不能输出 Observation！
    Observation 由系统自动返回，你不需要自己写！

    正确格式：
    Thought: 我需要搜索论文
    Action: search_papers
    Action Input: "癫痫 诊断"

    错误格式（禁止）：
    ❌ Observation: 我找到了几篇论文...
    """
        
        # 获取当前研究方向
        current_topic = get_research_topic(self.session_id)
        topic_context = f"当前研究方向：{current_topic}" if current_topic else "当前研究方向：未设置"
        
        # 构建完整提示
        prompt = f"""你是一个医学研究助手，使用 ReAct 模式。

    {topic_context}

    {tools_desc}

    用户问题：{user_input}

    开始！只输出 Thought 和 Action："""

        return prompt
        
    def _parse_action(self, text: str) -> Optional[tuple]:
        """解析模型输出的 Action"""
        # 匹配 Action: xxx 和 Action Input: xxx
        action_match = re.search(r'Action:\s*(\w+)', text)
        input_match = re.search(r'Action Input:\s*(.+?)(?=\n\w+:|$)', text, re.DOTALL)
        
        if action_match:
            action = action_match.group(1)
            action_input = {}
            if input_match:
                input_str = input_match.group(1).strip()
                # 尝试解析 JSON
                try:
                    # 处理带引号的字符串
                    if input_str.startswith('"') and input_str.endswith('"'):
                        action_input = {"query": input_str.strip('"')}
                    elif input_str.startswith("'") and input_str.endswith("'"):
                        action_input = {"query": input_str.strip("'")}
                    else:
                        action_input = json.loads(input_str)
                except:
                    # 简单字符串
                    action_input = {"query": input_str} if input_str else {}
            return (action, action_input)
        return None
    
    def _execute_action(self, action: str, action_input: dict) -> str:
        """执行工具调用"""
        if action in self.tools:
            try:
                result = self.tools[action](**action_input)
                return result
            except Exception as e:
                return f"工具执行失败: {e}"
        else:
            return f"未知工具: {action}"
    
    def run(self, user_input: str, verbose: bool = True) -> str:
        """
        ReAct Agent 主循环
        
        Args:
            user_input: 用户输入
            verbose: 是否打印思考过程
        
        Returns:
            最终回答
        """
        # 快速处理：纯数字选择（不需要 ReAct）
        if user_input.strip().isdigit() and 1 <= int(user_input.strip()) <= 9:
            return self._handle_number_selection(user_input)
        
        print("\n" + "=" * 60)
        print("🧠 ReAct Agent 启动")
        print("=" * 60)
        
        # 初始化
        prompt = self._build_react_prompt(user_input)
        messages = [{"role": "user", "content": prompt}]
        
        observations = []
        final_answer = None
        
        for iteration in range(self.max_iterations):
            print(f"\n--- 迭代 {iteration + 1}/{self.max_iterations} ---")
            
            # 调用 LLM
            response = llm.chat(messages, temperature=0.3)
            print(f"🤖 模型思考:\n{response[:500]}...")
            
            # 检查是否有 Final Answer
            if "Final Answer:" in response:
                final_answer = response.split("Final Answer:")[-1].strip()
                print(f"\n✅ 最终回答:\n{final_answer}")
                break
            
            # 解析 Action
            parsed = self._parse_action(response)
            if parsed:
                action, action_input = parsed
                print(f"🔧 执行: {action}({action_input})")
                
                # 执行工具
                observation = self._execute_action(action, action_input)
                print(f"📊 观察结果: {observation[:200]}...")
                
                # 继续对话
                messages.append({"role": "assistant", "content": response})
                messages.append({"role": "user", "content": f"Observation: {observation}\n\n请继续。如果已完成，输出 Final Answer。"})
            else:
                # 没有找到 Action，可能已经回答了
                if len(response) > 50:
                    final_answer = response
                    print(f"\n✅ 直接回答:\n{final_answer}")
                    break
                else:
                    # 提示模型继续
                    messages.append({"role": "assistant", "content": response})
                    messages.append({"role": "user", "content": "请按照格式输出 Action 和 Action Input，或者输出 Final Answer。"})
        
        # 达到最大迭代次数
        if final_answer is None:
            final_answer = "抱歉，我无法在限定步骤内完成任务。请简化您的问题或提供更多信息。"
        
        # 保存对话历史
        add_message(self.session_id, "user", user_input)
        add_message(self.session_id, "assistant", final_answer)
        
        return final_answer
    
    def _handle_number_selection(self, user_input: str) -> str:
        """处理数字选择（简化版）"""
        # 这里可以存储上一次的建议列表
        return "请先输入「没思路」获取建议列表，然后输入数字选择。"