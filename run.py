# #!/usr/bin/env python3
# """命令行交互入口 - 增强版"""
# import sys
# import os
# sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# from src.agent_关键词匹配 import MedicalAgent
# from src.memory import init_db, get_research_topic

# def print_welcome():
#     """打印欢迎信息"""
#     print("=" * 60)
#     print("🤖 Medical Paper Agent - 你的医学研究助手")
#     print("=" * 60)
#     print("\n我可以帮你：")
#     print("  📚 基于 RAG 检索医学文献并回答问题")
#     print("  💡 推荐研究方向和思路")
#     print("  🔥 了解最新研究热点")
#     print("\n💡 使用技巧：")
#     print("  • 输入「方向: 脑机接口」设置研究领域")
#     print("  • 输入「没思路」获取研究方向建议")
#     print("  • 输入「热点」查看当前研究趋势")
#     print("  • 输入「quit」退出程序")
#     print("=" * 60)

# def main():
#     print_welcome()
    
#     init_db()
    
#     from src.models import check_model
#     if not check_model():
#         print("\n❌ 模型未找到，请先运行: python scripts/download_model.py")
#         print("⚠️  将使用基础模式（部分功能可能受限）\n")
    
#     session = input("\n📝 请输入会话ID（回车使用 default）: ").strip() or "default"
#     agent = MedicalAgent(session_id=session)
    
#     print(f"\n✅ 会话ID: {session}")
    
#     # 检查是否已有研究方向
#     existing_topic = get_research_topic(session)
#     if existing_topic:
#         print(f"📌 当前研究方向: {existing_topic}")
#         change = input("是否修改研究方向？(y/n): ").strip().lower()
#         if change == 'y':
#             new_topic = input("请输入新的研究方向: ").strip()
#             if new_topic:
#                 print(agent.run(f"方向: {new_topic}"))
#     else:
#         set_topic = input("\n是否设置研究方向？(y/n): ").strip().lower()
#         if set_topic == 'y':
#             topic = input("请输入研究方向（如: 脑机接口、医学图像、大语言模型等）: ").strip()
#             if topic:
#                 print(agent.run(f"方向: {topic}"))
    
#     print("\n" + "=" * 60)
#     print("💬 开始对话！输入「help」查看所有命令\n")
    
#     while True:
#         try:
#             q = input("📖 问: ").strip()
#             if not q:
#                 continue
            
#             if q.lower() in ("quit", "exit", "q"):
#                 print("👋 再见！祝你研究顺利！")
#                 break
            
#             if q.lower() == "help":
#                 print("""
# 📚 可用命令：
#   • 方向: XXX     - 设置研究方向
#   • 没思路        - 获取研究方向建议
#   • 热点          - 查看研究热点
#   • help         - 显示帮助
#   • quit/exit    - 退出程序

# 💡 你也可以直接输入任何问题，我会基于文献检索回答~
#                 """)
#                 continue
            
#             print("🤖 思考中...")
#             ans = agent.run(q)
#             print(f"💡 答: {ans}\n")
            
#         except KeyboardInterrupt:
#             print("\n👋 再见！")
#             break
#         except Exception as e:
#             print(f"❌ 错误: {e}\n")

# if __name__ == "__main__":
#     main()


#!/usr/bin/env python3
"""命令行交互入口 - 自动管理会话"""
import sys
import os
import sqlite3
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.agent import MedicalAgent  # 改回正确的导入名
from src.memory import init_db, set_research_topic, get_research_topic, DB_PATH

def get_session_display(session_id):
    """获取会话显示信息"""
    topic = get_research_topic(session_id)
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT COUNT(*) FROM history WHERE session_id=?", (session_id,))
    msg_count = c.fetchone()[0]
    conn.close()
    return {
        'topic': topic if topic else '未设置',
        'msg_count': msg_count
    }

def main():
    print("=" * 60)
    print("🤖 Medical Paper Agent - 医学文献智能体")
    print("=" * 60)
    
    init_db()
    
    # ========== 智能会话管理 ==========
    print("\n📋 会话管理")
    print("-" * 40)
    
    # 存储上次会话的文件
    last_session_file = os.path.join(os.path.dirname(__file__), ".last_session")
    
    last_session = None
    if os.path.exists(last_session_file):
        with open(last_session_file, "r") as f:
            last_session = f.read().strip()
    
    session_id = None
    
    if last_session:
        # 检查上次会话是否还有效（有历史记录）
        existing_topic = get_research_topic(last_session)
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute("SELECT COUNT(*) FROM history WHERE session_id=?", (last_session,))
        msg_count = c.fetchone()[0]
        conn.close()
        
        if msg_count > 0 or existing_topic:
            print(f"🔄 检测到上次会话: {last_session}")
            if existing_topic:
                print(f"   📌 研究方向: {existing_topic}")
                print(f"   💬 历史消息: {msg_count}条")
            use_last = input("\n是否继续上次会话？(Y/n): ").strip().lower()
            if use_last != 'n':
                session_id = last_session
                print(f"✅ 继续会话: {session_id}")
    
    # 如果没有恢复上次会话，让用户选择或创建新会话
    if session_id is None:
        # 获取所有历史会话（修复SQL聚合函数问题）
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        # 修复：使用子查询或分开查询
        c.execute("""
            SELECT DISTINCT session_id 
            FROM history 
            ORDER BY (
                SELECT MAX(timestamp) 
                FROM history h2 
                WHERE h2.session_id = history.session_id
            ) DESC
            LIMIT 10
        """)
        sessions = [row[0] for row in c.fetchall()]
        conn.close()
        
        if sessions:
            print("\n📋 已有历史会话：")
            for i, sid in enumerate(sessions, 1):
                info = get_session_display(sid)
                print(f"  {i}. {sid}")
                print(f"     📌 {info['topic']} | 💬 {info['msg_count']}条消息")
            
            print("\n  0. 创建新会话")
            choice = input(f"\n请选择 (0-{len(sessions)}，回车创建新会话): ").strip()
            
            if choice.isdigit() and 1 <= int(choice) <= len(sessions):
                session_id = sessions[int(choice) - 1]
                print(f"✅ 已选择会话: {session_id}")
            else:
                # 创建新会话
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                session_id = f"session_{timestamp}"
                print(f"\n✨ 已自动创建新会话: {session_id}")
        else:
            # 没有历史会话，直接创建新会话
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            session_id = f"session_{timestamp}"
            print(f"\n✨ 已自动创建新会话: {session_id}")
    
    # 保存本次会话ID
    with open(last_session_file, "w") as f:
        f.write(session_id)
    
    # ========== 研究方向设置 ==========
    print("\n" + "=" * 60)
    print(f"📌 当前会话: {session_id}")
    
    existing_topic = get_research_topic(session_id)
    if existing_topic:
        print(f"📖 研究方向: {existing_topic}")
        change = input("\n是否修改研究方向？(y/N): ").strip().lower()
        if change == 'y':
            new_topic = input("请输入新的研究方向: ").strip()
            if new_topic:
                set_research_topic(session_id, new_topic)
                print(f"✅ 研究方向已更新为: {new_topic}")
    else:
        print("📖 研究方向: 未设置")
        set_topic = input("\n是否设置研究方向？(Y/n): ").strip().lower()
        if set_topic != 'n':
            topic = input("请输入研究方向（如：癫痫诊断、脑机接口、阿尔茨海默病等）: ").strip()
            if topic:
                set_research_topic(session_id, topic)
                print(f"✅ 研究方向已设置为: {topic}")
    
    # ========== 启动对话 ==========
    current_topic = get_research_topic(session_id)
    
    print("\n" + "=" * 60)
    print("💬 开始对话！")
    print(f"🆔 会话ID: {session_id}")
    print(f"📌 研究方向: {current_topic if current_topic else '未设置'}")
    print("-" * 60)
    print("命令说明：")
    print("  • 输入「方向: XXX」修改研究方向")
    print("  • 输入「方向？」查看当前方向")
    print("  • 输入「没思路」获取研究方向建议")
    print("  • 输入「热点」查看当前研究趋势")
    print("  • 输入「quit」退出程序")
    print("=" * 60 + "\n")
    
    agent = MedicalAgent(session_id=session_id)
    
    while True:
        try:
            q = input("📖 问: ").strip()
            if not q:
                continue
            
            if q.lower() in ("quit", "exit"):
                print("\n👋 再见！")
                print(f"💡 提示：下次运行会自动恢复会话 {session_id}")
                break
            
            # 修改研究方向
            if q.lower().startswith("方向:"):
                new_topic = q[3:].strip()
                if new_topic:
                    set_research_topic(session_id, new_topic)
                    print(f"✅ 研究方向已更新为: {new_topic}")
                    agent = MedicalAgent(session_id=session_id)
                continue
            
            # 查看当前方向
            if q.lower() in ("方向？", "方向"):
                current = get_research_topic(session_id)
                print(f"📌 当前研究方向: {current if current else '未设置'}")
                continue
            
            print("🤖 思考中...")
            ans = agent.run(q)
            print(f"💡 答: {ans}\n")
            
        except KeyboardInterrupt:
            print("\n👋 再见！")
            break
        except Exception as e:
            print(f"❌ 错误: {e}\n")

if __name__ == "__main__":
    main()