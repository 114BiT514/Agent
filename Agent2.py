import os
import json
from typing import Any
import rag_library as rag
from openai import OpenAI
from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE_DIR)

load_dotenv(os.path.join(BASE_DIR, 'model.env'), override=True)

if os.getenv('BASE_URL') and os.getenv('API_KEY'):
    client = OpenAI(
        base_url=os.getenv('BASE_URL'),
        api_key=os.getenv('API_KEY')
    )
else:
    raise EnvironmentError("BASE_URL and API_KEY must be set in the environment variables.")

SYSTEM_PROMPT = "你是一个基于RAG的智能助手，可以通过检索知识库来回答问题。"
RAG_TOP_K = 5

TOOLS = []

tools_implementations = {}

def build_rag_system_prompt(messages: list[dict[str, Any]]) -> str:
    latest_query = ''
    for message in reversed(messages):  #倒序遍历
        if message.get('role') == 'user':   #找到最近的用户输入
            latest_query = str(message.get('content', ''))
            break
    if not latest_query.strip():
        return SYSTEM_PROMPT
    content = rag.build_context(client, latest_query, top_k=RAG_TOP_K)
    prompt = f"""你是一个信息检索助手。给定一个问题和若干文本片段，
                请按相关性选择出最相关的文本片段并排序,不要输出任何解释或多余内容。
                    问题：
                    {latest_query}
                    文本：
                    {content}
                    """
    response = client.chat.completions.create(
        model='qwen-plus',
        messages=[{"role": "user", "content": prompt}],
    )
    content = response.choices[0].message.content
    if not content.strip():
        return SYSTEM_PROMPT
    return SYSTEM_PROMPT + "\n\n" + "以下是相关的知识库内容，请严格按照以下内容回答用户问题：\n" + f"{content}"


def agent_loop(messages : list):
    while True:
        response = client.chat.completions.create(
            model='qwen-plus',
            messages= [{'role': 'system', 'content': build_rag_system_prompt(messages)}] + messages,
            tools=TOOLS,
            tool_choice='auto'
        )
        message = response.choices[0].message

        if message.tool_calls:
            messages.append(message)
            for tool_call in message.tool_calls:
                tool_name = tool_call.function.name
                tool_args = json.loads(tool_call.function.arguments)
                if tool_name in tools_implementations:
                    tool_result = tools_implementations[tool_name](**tool_args)
                    print(f"工具调用：{tool_name}，参数：{tool_args}，结果：{tool_result}")
                    messages.append({'role': 'tool', "tool_call_id": tool_call.id, 'name': tool_name, 'content': tool_result})
                else:
                    messages.append({'role': 'tool', "tool_call_id": tool_call.id, 'name': tool_name, 'content': f"未找到工具{tool_name}的实现"})
        else:
            assistant_turn = {'role': 'assistant', 'content': message.content or ''}
            messages.append(assistant_turn)
            print(assistant_turn['content'])
            break

if __name__ == '__main__':
    history = []
    while True:
        try:
            query = input("请输入你的问题（输入'exit'退出）：")
            if query.lower() == 'exit':
                break
        except (EOFError, KeyboardInterrupt):
            print("未检测到输入，程序已退出。")
            break
        history.append({'role': 'user', 'content': query})
        agent_loop(history)

