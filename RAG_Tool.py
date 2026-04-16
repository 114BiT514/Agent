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

TOOLS = [
    {
        'type': 'function',
        'function':{
            'name': 'RAG',
            'description': '检索知识库内容来回答用户问题',
            'parameters': {
                'type': 'object',
                'properties': {
                    'prompt': {
                        'type': 'string',
                    }
                },
                'required': ['prompt'],
            }
        }
    }
]

def build_rag_system_prompt(prompt: str) -> str:
    content = rag.build_context(client, prompt, top_k=RAG_TOP_K)
    if not content.strip():
        return "抱歉，没有找到相关的知识库内容。"
    return "以下是相关的知识库内容，请严格按照以下内容回答用户问题：\n" + f"{content}"

tools_implementations = {
    'RAG': build_rag_system_prompt
}

def agent_loop(messages : list):
    while True:
        response = client.chat.completions.create(
            model='qwen-plus',
            messages= [{'role': 'system', 'content': SYSTEM_PROMPT}] + messages,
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
                    #print(f"工具调用：{tool_name}，参数：{tool_args}，结果：{tool_result}")
                    print(f"工具调用：{tool_name}，参数：{tool_args}")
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

