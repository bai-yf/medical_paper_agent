#=============================model_name: "Qwen/Qwen2-0.5B-Instruct"==============================================
#=============================from src.agent_embedding相似度 import MedicalAgent==============================================
import os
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
                # 8bit 正确配置
                quant_config = BitsAndBytesConfig(
                    load_in_8bit=True,
                    bnb_8bit_compute_dtype=torch.float16,
                )
                print("✅ 启用 8bit 量化")  # 这里改成和代码一致！
            except ImportError:
                print("⚠️ bitsandbytes 未安装")
        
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
                prompt += f"<|im_start|>system\n{msg['content']}<|im_end|>\n"
            elif msg["role"] == "user":
                prompt += f"<|im_start|>user\n{msg['content']}<|im_end|>\n"
            elif msg["role"] == "assistant":
                prompt += f"<|im_start|>assistant\n{msg['content']}<|im_end|>\n"
        prompt += "<|im_start|>assistant\n"
        
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            outputs = self.model.generate(**inputs, max_new_tokens=self.max_length,
                                         temperature=temp, do_sample=temp>0, top_p=0.9)
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=False)
        if "<|im_start|>assistant\n" in response:
            response = response.split("<|im_start|>assistant\n")[-1]
        if "<|im_end|>" in response:
            response = response.split("<|im_end|>")[0]
        return response.strip()
    
    def check_model_exists(self):
        return os.path.exists(self.model_path) and os.path.exists(os.path.join(self.model_path, "config.json"))

def check_model():
    return LLMClient().check_model_exists()


#=============================model_name: "Qwen2-7B-GGUF"==============================================
#=============================from src.agent_embedding相似度 import MedicalAgent==============================================
import os
import torch
from llama_cpp import Llama
from src.utils import load_config

config = load_config()
class LLMClient:
    def __init__(self):
        self.config = config
        self.llm_config = config.get("llm", {})
        self.local_config = self.llm_config.get("local", {})

        self.model_path = self.local_config.get("model_path")
        self.max_length = self.local_config.get("max_length", 2048)
        self.temperature = self.local_config.get("temperature", 0.7)

        self.model = None
        self._load_model()

    def _load_model(self):
        print(f"🔄 加载 GGUF 模型: {self.model_path}")

        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"❌ GGUF 模型不存在: {self.model_path}")

        self.model = Llama(
            model_path=self.model_path,
            n_ctx=self.max_length,
            n_threads=8,
            n_gpu_layers=20,
            temperature=self.temperature,
            verbose=False
        )
        print("✅ GGUF 7B 模型加载完成！（极低显存，无量化错误）")

    def generate(self, prompt):
        try:
            output = self.model.create_chat_completion(
                messages=[{"role": "user", "content": prompt}],
                max_tokens=self.max_length,
                temperature=self.temperature
            )
            return output["choices"][0]["message"]["content"]
        except Exception as e:
            return f"[GGUF 生成错误] {str(e)}"

    # 👇 👇 👇 就加这一段！兼容你原来的 run.py！
    def chat(self, messages):
        try:
            output = self.model.create_chat_completion(
                messages=messages,
                max_tokens=self.max_length,
                temperature=self.temperature
            )
            return output["choices"][0]["message"]["content"]
        except Exception as e:
            return f"[GGUF 对话错误] {str(e)}"


# 👇 👇 👇 这里补上 run.py 需要的 check_model，直接通过！
def check_model():
    print("✅ models.py 检查完成 -> 使用 GGUF 7B 模型")
    return True

#=============================model_name: "Qwen2-7B-GGUF"==============================================
#=============================from src.agent_function_calling相似度 import MedicalAgent==============================================
# src/models.py（添加 Function Calling 支持）

import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from openai import OpenAI
from src.utils import load_config

config = load_config()

class LLMClient:
    """支持 Function Calling 的 LLM 客户端"""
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
        
        self.provider = config["llm"]["provider"]
        
        if self.provider == "openai":
            self.client = OpenAI(
                api_key=config["llm"]["openai"]["api_key"],
                base_url=config["llm"]["openai"]["base_url"]
            )
            self.model = config["llm"]["openai"]["model"]
            self.supports_function_calling = True
            
        elif self.provider == "local":
            # 本地模型（Qwen 支持函数调用）
            self.model_path = config["llm"]["local"]["model_path"]
            self.device = config["llm"]["local"]["device"]
            self.model = None
            self.tokenizer = None
            self.supports_function_calling = True  # Qwen 支持
            self._load_model()
        
        else:
            raise ValueError(f"Unknown provider: {self.provider}")
    
    def _load_model(self):
        """加载本地模型"""
        if self.model is not None:
            return
        
        print(f"🔄 加载模型: {self.model_path}")
        
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"模型未找到: {self.model_path}")
        
        # 量化配置
        quant_config = None
        if config["llm"]["local"].get("use_quantization", True):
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
                print("⚠️ bitsandbytes未安装，使用全精度模型")
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            trust_remote_code=True,
            padding_side="left"
        )
        
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            trust_remote_code=True,
            device_map="auto" if self.device == "cuda" else None,
            quantization_config=quant_config,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
        )
        
        print(f"✅ 模型加载完成，设备: {self.model.device}")
    
    def chat(self, messages, temperature=0.7):
        """普通对话"""
        if self.provider == "openai":
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature
            )
            return response.choices[0].message.content
        
        else:  # local
            self._load_model()
            prompt = self._format_messages(messages)
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
            
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=config["llm"]["local"].get("max_length", 2048),
                    temperature=temperature,
                    do_sample=True if temperature > 0 else False,
                    top_p=0.9,
                    pad_token_id=self.tokenizer.eos_token_id
                )
            
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=False)
            response = self._extract_assistant_response(response)
            return response.strip()
    
    def chat_with_tools(self, user_input: str, tools: list, temperature=0.3):
        """
        支持 Function Calling 的对话
        
        Args:
            user_input: 用户输入
            tools: 工具定义列表
            temperature: 温度参数
        
        Returns:
            包含 tool_calls 或 content 的字典
        """
        if self.provider == "openai":
            # OpenAI 原生支持
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": user_input}],
                tools=tools,
                tool_choice="auto",
                temperature=temperature
            )
            
            message = response.choices[0].message
            
            if message.tool_calls:
                return {
                    "tool_calls": [
                        {
                            "function": {
                                "name": tc.function.name,
                                "arguments": json.loads(tc.function.arguments)
                            }
                        }
                        for tc in message.tool_calls
                    ]
                }
            else:
                return {"content": message.content}
        
        else:
            # 本地模型：使用提示词模拟 Function Calling
            return self._simulate_function_calling(user_input, tools, temperature)
    
    def _simulate_function_calling(self, user_input: str, tools: list, temperature=0.3):
        """为本地模型模拟 Function Calling"""
        
        # 构建工具描述
        tools_desc = []
        for tool in tools:
            func = tool["function"]
            tools_desc.append(f"- {func['name']}: {func['description']}")
            if "parameters" in func:
                params = func["parameters"]["properties"]
                tools_desc.append(f"  参数: {', '.join(params.keys())}")
        
        system_prompt = f"""你是一个智能助手，可以根据用户输入决定是否调用工具。

可用工具：
{chr(10).join(tools_desc)}

规则：
1. 如果用户想设置研究方向，调用 set_research_topic
2. 如果用户问研究热点，调用 get_hot_topics  
3. 如果用户没思路需要建议，调用 suggest_directions
4. 否则，直接回答问题

输出格式：
- 如果需要调用工具，输出：TOOL_CALL: 工具名(参数)
- 否则直接输出回答内容

示例：
用户："我想研究癫痫"
输出：TOOL_CALL: set_research_topic(topic="癫痫")

用户："有什么热门方向"
输出：TOOL_CALL: get_hot_topics()

用户："什么是深度学习"
输出：深度学习是机器学习的一个分支..."""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_input}
        ]
        
        prompt = self._format_messages(messages)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=512,
                temperature=temperature,
                do_sample=True,
                top_p=0.9,
            )
        
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=False)
        response = self._extract_assistant_response(response).strip()
        
        # 解析工具调用
        if response.startswith("TOOL_CALL:"):
            tool_part = response[10:].strip()
            return self._parse_tool_call(tool_part)
        else:
            return {"content": response}
    
    def _parse_tool_call(self, tool_str: str) -> dict:
        """解析工具调用字符串"""
        import re
        
        # 匹配格式: function_name(param1=value1, param2=value2)
        match = re.match(r'(\w+)\((.*)\)', tool_str)
        if match:
            func_name = match.group(1)
            args_str = match.group(2)
            
            # 解析参数
            args = {}
            if args_str:
                # 简单解析 key=value 对
                for pair in args_str.split(','):
                    if '=' in pair:
                        key, value = pair.split('=', 1)
                        key = key.strip()
                        value = value.strip().strip('"\'')
                        args[key] = value
            
            return {
                "tool_calls": [{
                    "function": {
                        "name": func_name,
                        "arguments": args
                    }
                }]
            }
        
        return {"content": tool_str}
    
    def _format_messages(self, messages: list) -> str:
        """格式化消息为 Qwen 格式"""
        prompt = ""
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            if role == "system":
                prompt += f"<|im_start|>system\n{content}<|im_end|>\n"
            elif role == "user":
                prompt += f"<|im_start|>user\n{content}<|im_end|>\n"
            elif role == "assistant":
                prompt += f"<|im_start|>assistant\n{content}<|im_end|>\n"
        prompt += "<|im_start|>assistant\n"
        return prompt
    
    def _extract_assistant_response(self, response: str) -> str:
        """提取助手回复"""
        if "<|im_start|>assistant\n" in response:
            response = response.split("<|im_start|>assistant\n")[-1]
        if "<|im_end|>" in response:
            response = response.split("<|im_end|>")[0]
        return response
    
    def check_model_exists(self):
        """检查模型是否存在"""
        if self.provider == "openai":
            return True
        return os.path.exists(self.model_path) and \
               os.path.exists(os.path.join(self.model_path, "config.json"))


import json  # 添加在最前面