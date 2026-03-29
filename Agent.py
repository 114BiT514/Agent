import os
import json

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

SYSTEM_PROMPT = "你是一个会调用工具的智能助手。"

TOOLS = [
    {
        'type': 'function',
        'function':{
            'name': 'get_current_weather',
            'description': '获取指定城市的当前天气信息',
            'parameters': {
                'type': 'object',
                'properties': {
                    'city': {
                        'type': 'string',
                    }
                },
                'required': ['city'],
            }
        }
    }
]

def get_current_weather(city : str) -> str:
    import random
    conditions = ['晴朗', '多云', '雨天', '雪天']
    condition = random.choice(conditions)
    temperature = random.randint(-10, 35)
    return f"{city}的当前天气是{condition}，温度是{temperature}°C。"

tools_implementations = {
    'get_current_weather': get_current_weather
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

