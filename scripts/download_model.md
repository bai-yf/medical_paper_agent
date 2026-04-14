# 设置镜像环境变量
set HF_ENDPOINT=https://hf-mirror.com

# 下载 7B 模型
huggingface-cli download Qwen/Qwen2-7B-Instruct --local-dir models/Qwen2-7B-Instruct --local-dir-use-symlinks False