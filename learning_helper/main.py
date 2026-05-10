import streamlit as st
import os
import json
import RAG as rag
from openai import OpenAI
from dotenv import load_dotenv
from weak_points import get_weak_points_manager, extract_and_store_weak_points

# ================================================= #
# 1. 环境配置与 Agent 初始化
# ================================================= #
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, 'model.env'), override=True)

# 页面配置
st.set_page_config(page_title="D2L 智能学伴", page_icon="🤖", layout="wide")

# 安全加载环境变量并初始化客户端
@st.cache_resource
def get_openai_client():
    base_url = os.getenv('BASE_URL')
    api_key = os.getenv('API_KEY')
    if not base_url or not api_key:
        st.error("错误：请在 model.env 中配置 BASE_URL 和 API_KEY")
        st.stop()
    return OpenAI(base_url=base_url, api_key=api_key)

client = get_openai_client()

# ================================================= #
# 2. 核心后端逻辑适配 (从 main.py 移植)
# ================================================= #
SYSTEM_PROMPT = r"""你是一个基于RAG的智能学伴，学习内容为深度学习基础，你的任务包括：
第一，知识问答。学生提问后，系统能够给出较准确、结构化（例如“定义—原理—示例—易错点”）、可理解的回答，你需要解释、举例、总结，而不是只给出碎片化答案。 
第二，学习诊断。你应根据学生的提问、错题记录、测验结果或学习日志，识别其薄弱知识点，形成简单的学习画像。 
第三，个性化练习。系统应支持围绕某个知识点生成练习题，题型可以是选择题、填空题、简答题或编程题（答案先不展示）。输出时请只输出题干，不要输出任何其他的东西。学生完
成后，应该首先根据错题调用工具存储薄弱点，然后一定马上输出答案判定、错误分析与改进建议。  
第四，学习规划。系统能够结合学生当前基础和目标，给出阶段性复习建议或学习计划。
"""

RAG_TOP_K = 5
MAX_ITERATIONS = 10  # 防止 Agent 死循环的最大迭代次数

TOOLS = [
    {
        'type': 'function',
        'function': {
            'name': 'RAG',
            'description': '检索知识库内容来回答用户问题',
            'parameters': {
                'type': 'object',
                'properties': {
                    'prompt': {'type': 'string'}
                },
                'required': ['prompt'],
            }
        }
    },
    {
        'type': 'function',
        'function': {
            'name': 'personalized_practice',
            'description': '围绕某个知识点生成个性化练习题（选择题、填空题、简答题或编程题，答案先不展示）',
            'parameters': {
                'type': 'object',
                'properties': {
                    'knowledge_point': {'type': 'string', 'description': '要生成练习题的知识点'},
                    'question_type': {'type': 'string', 'description': '题目类型，可选：选择题、填空题、简答题、编程题、混合', 'default': '混合'},
                    'num_questions': {'type': 'integer', 'description': '生成题目的数量', 'default': 3}
                },
                'required': ['knowledge_point'],
            }
        }
    },
    {
        'type': 'function',
        'function': {
            'name': 'extract_and_store_weak_points',
            'description': '用于在问答或做题过程中发现学生的错题或薄弱知识点时自动调用，提炼并存储薄弱知识点到本地JSON文件中',
            'parameters': {
                'type': 'object',
                'properties': {
                    'user_content': {'type': 'string', 'description': '用户输入内容'},
                    'assistant_content': {'type': 'string', 'description': '助手回答内容（可选）'},
                    'context_type': {'type': 'string', 'description': '上下文类型：问答/错题/其他', 'default': '问答'}
                },
                'required': ['user_content'],
            }
        }
    },
    {
        'type': 'function',
        'function': {
            'name': 'get_weak_points',
            'description': '获取学生的薄弱知识点列表，用于生成个性化习题和学习计划',
            'parameters': {
                'type': 'object',
                'properties': {
                    'limit': {'type': 'integer', 'description': '获取的薄弱知识点数量限制', 'default': 10}
                },
                'required': [],
            }
        }
    }
]

def build_rag_system_prompt(prompt: str) -> str:
    # 直接调用你 RAG.py 里的函数
    content = rag.build_context(client, prompt, top_k=RAG_TOP_K)
    if not content.strip():
        return "抱歉，没有找到相关的知识库内容。"
    return r"以下是相关的知识库内容，请严格按照以下内容回答用户问题：\n" + f"{content}"

# 个性化练习 Tool 实现
def build_personalized_practice(knowledge_point: str, question_type: str = '混合', num_questions: int = 3) -> str:
    """
    调用大模型生成个性化练习题，支持指定题型。
    :param knowledge_point: 知识点
    :param question_type: 题目类型（选择题/填空题/简答题/编程题/混合）
    :param num_questions: 生成题目数量
    """
    # 验证题型
    valid_types = ['选择题', '填空题', '简答题', '编程题', '混合']
    if question_type not in valid_types:
        question_type = '混合'
    
    prompt = f"请围绕知识点\"{knowledge_point}\"为深度学习初学者生成{num_questions}道{question_type}练习题，暂不展示答案。题目需有编号，内容简明清晰。只输出题干，不要有废话。"
    response = client.chat.completions.create(
        model='qwen3.5-plus',
        messages=[
            {"role": "system", "content": "你是一个深度学习智能学伴，善于为学生生成针对性的练习题。"},
            {"role": "user", "content": prompt}
        ]
    )
    return response.choices[0].message.content.strip()

# 提炼并存储薄弱知识点 Tool 实现
def build_extract_and_store_weak_points(user_content: str, assistant_content: str = '', context_type: str = '问答') -> str:
    """
    用于模型在问答或做题后自动调用，提炼并存储薄弱知识点。
    :param user_content: 用户输入内容
    :param assistant_content: 助手回答内容（可选）
    :param context_type: 上下文类型（问答/错题/其他）
    """
    result = extract_and_store_weak_points(client, user_content, assistant_content, context_type)
    # 更新侧边栏摘要
    manager = get_weak_points_manager()
    st.session_state.weak_points_summary = manager.get_weak_points_summary()
    st.session_state.needs_rerun = True
    return result

# 获取薄弱知识点 Tool 实现
def build_get_weak_points(limit: int = 10) -> str:
    """
    获取学生的薄弱知识点列表，用于生成个性化习题和学习计划
    :param limit: 获取的薄弱知识点数量限制
    :return: 格式化的薄弱知识点信息
    """
    manager = get_weak_points_manager()
    weak_points = manager.get_weak_points(limit)
    
    if not weak_points:
        return "暂无薄弱知识点记录。"
    
    # 格式化输出
    result = "当前薄弱知识点（按出现频率排序）：\n"
    for i, point in enumerate(weak_points, 1):
        # 简化时间显示，只显示日期部分
        last_seen = point.get('last_seen', '')
        if last_seen and 'T' in last_seen:
            last_seen = last_seen.split('T')[0]
        
        result += f"{i}. {point['name']}（出现{point['count']}次"
        if last_seen:
            result += f"，最后出现时间：{last_seen}"
        result += "）\n"
        
        # 添加上下文信息（如果有）
        context = point.get('context', '')
        if context and len(context) > 0:
            result += f"   上下文：{context[:50]}...\n"
    
    result += f"\n共 {len(weak_points)} 个薄弱知识点。"
    return result

tools_implementations = {'RAG': build_rag_system_prompt,
                         'personalized_practice': build_personalized_practice,
                         'extract_and_store_weak_points': build_extract_and_store_weak_points,
                         'get_weak_points': build_get_weak_points
                        }

# ================================================= #
# 3. Streamlit 会话状态初始化
# ================================================= #
if "messages" not in st.session_state:
    st.session_state.messages = []
if "weak_points_summary" not in st.session_state:
    # 薄弱知识点摘要
    st.session_state.weak_points_summary = "暂无薄弱知识点记录"
if "needs_rerun" not in st.session_state:
    st.session_state.needs_rerun = False

# ================================================= #
# 4. 前端 UI 布局
# ================================================= #

# 侧边栏
with st.sidebar:
    st.image("https://zh-v2.d2l.ai/_static/logo-with-text.png", width=180)
    st.title("学习看板")
    
    # 显示薄弱知识点
    st.subheader("薄弱知识点")
    st.info(st.session_state.weak_points_summary)
    
    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        if st.button("清空对话"):
            st.session_state.messages = []
            st.rerun()
    with col2:
        if st.button("清空薄弱点"):
            weak_manager = get_weak_points_manager()
            weak_manager.clear_weak_points()
            st.session_state.weak_points_summary = "暂无薄弱知识点记录"
            st.rerun()

# 主界面
st.title("D2L 智能学伴：动手学深度学习")
st.caption("基于 RAG 技术的深度学习辅助系统")

# 渲染历史消息
for msg in st.session_state.messages:
    if msg['role'] != 'system' and 'tool_calls' not in msg:
        with st.chat_message(msg['role']):
            st.markdown(msg['content'])

# 用户输入处理
if user_query := st.chat_input("输入你的问题，例如：什么是多层感知机？"):
    # 1. 立即显示用户输入
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    # 2. 在问答前首先提炼薄弱知识点
    weak_manager = get_weak_points_manager()
    weak_points = weak_manager.extract_weak_points(client, user_query, "问答")
    
    weak_points_updated = False
    if weak_points:
        weak_manager.add_weak_points_batch(weak_points, user_query, "问答")
        # 更新侧边栏摘要
        st.session_state.weak_points_summary = weak_manager.get_weak_points_summary()
        print(f"已提炼薄弱知识点：{', '.join(weak_points)}")
        weak_points_updated = True
    else:
        print("未识别出明显的薄弱知识点。")

    # 3. 运行 Agent 循环
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""
        
        # 构造当前对话的消息上下文
        current_context = [{"role": "system", "content": SYSTEM_PROMPT}] + st.session_state.messages
        
        # Agent 迭代（带防死循环保险）
        iteration_count = 0
        while iteration_count < MAX_ITERATIONS:
            iteration_count += 1
            with st.spinner("正在检索知识库或思考中..."):
                response = client.chat.completions.create(
                    model='qwen3.5-plus',
                    messages=current_context,
                    tools=TOOLS,
                    tool_choice='auto'
                )
            
            msg_obj = response.choices[0].message
            
            if msg_obj.tool_calls:
                current_context.append(msg_obj)
                for tool_call in msg_obj.tool_calls:
                    t_name = tool_call.function.name
                    t_args = json.loads(tool_call.function.arguments)
                    
                    if t_name in tools_implementations:
                        # 执行 RAG 检索
                        t_result = tools_implementations[t_name](**t_args)
                        current_context.append({
                            'role': 'tool', 
                            "tool_call_id": tool_call.id, 
                            'name': t_name, 
                            'content': t_result
                        })
                        # 仅在后台打印，不干扰前端 UI
                        print(f"Tool Executed: {t_name}")
            else:
                # 最终回答
                full_response = msg_obj.content or ""
                message_placeholder.markdown(full_response)
                break
        
        # 检查是否达到迭代上限
        if iteration_count >= MAX_ITERATIONS:
            warning_msg = f"⚠️ 已达到最大迭代次数（{MAX_ITERATIONS}）。为防止 Token 浪费，已强制停止。请重新尝试或联系管理员。"
            message_placeholder.markdown(warning_msg)
            full_response = warning_msg
        
        # 4. 保存助手的回答
        st.session_state.messages.append({"role": "assistant", "content": full_response})
        
        # 5. 如果薄弱知识点已更新，刷新页面以更新侧边栏
        if weak_points_updated or st.session_state.needs_rerun:
            # 重置标志位，防止死循环
            st.session_state.needs_rerun = False 
            st.rerun()