# src/intent/function_calling_intent.py
from typing import Dict

class FunctionCallingIntent:
    """使用 LLM 的 Function Calling 能力进行意图识别"""
    
    def __init__(self):
        self.last_tool_call = None
    
    def classify_with_llm(self, user_input: str, llm, tools) -> Dict:
        """
        使用 LLM 进行意图识别
        """
        print(f"🔧 [Intent] 调用 LLM 进行意图识别...")
        
        response = llm.chat_with_tools(user_input, tools)
        print(f"🔧 [Intent] LLM 返回: {response}")
        
        # 检查是否有工具调用
        if response.get("tool_calls"):
            tool_call = response["tool_calls"][0]
            tool_name = tool_call["function"]["name"]
            arguments = tool_call["function"]["arguments"]
            
            print(f"🔧 [Intent] 识别到工具调用: {tool_name}, 参数: {arguments}")
            
            if tool_name == "set_research_topic":
                return {
                    "type": "set_topic",
                    "topic": arguments.get("topic", "")
                }
            elif tool_name == "get_hot_topics":
                return {"type": "hot_topics"}
            elif tool_name == "suggest_directions":
                return {"type": "need_suggestions"}
        
        # 没有工具调用，普通问答
        print(f"🔧 [Intent] 无工具调用，普通问答")
        return {"type": "normal", "query": user_input}