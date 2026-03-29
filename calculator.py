import os
import json
import math
from openai import OpenAI
from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, 'model.env'), override=True)

if os.getenv('BASE_URL') and os.getenv('API_KEY'):
    client = OpenAI(
        base_url=os.getenv('BASE_URL'),
        api_key=os.getenv('API_KEY')
    )
else:
    raise EnvironmentError("BASE_URL and API_KEY must be set in the environment variables.")

SYSTEM_PROMPT = "你是一个会调用工具的智能计算器。"

TOOLS = [
    {
        'type': 'function',
        'function': {
            'name': 'asmd_calculate',
            'description': '计算两个数的四则运算',
            'parameters': {
                'type': 'object',
                'properties': {
                    'a': {'type': 'number', 'description': '第一个数'}, 
                    'b': {'type': 'number', 'description': '第二个数'},
                    'operation': {'type': 'string', 'description': '运算类型，可以是add、subtract、multiply或divide'}
                },
                'required': ['a', 'b', 'operation']
            }
        }
    },
    {
        'type': 'function',
        'function': {
            'name': 'power_calculate',
            'description': '计算一个数的幂',
            'parameters': {
                'type': 'object',
                'properties': {
                    'base': {'type': 'number', 'description': '底数'}, 
                    'exponent': {'type': 'number', 'description': '指数'}
                },
                'required': ['base', 'exponent']
            }
        }
    },
    {
        'type': 'function',
        'function': {
            'name': 'trigonometric_calculate',
            'description': '计算一个数的三角函数',
            'parameters': {
                'type': 'object',
                'properties': {
                    'number': {'type': 'number', 'description': '要计算三角函数的数,以弧度为单位'},
                    'function': {'type': 'string', 'description': '要计算的三角函数，可以是sin、cos或tan'}
                },
                'required': ['number', 'function']
            }
        }
    },
    {
        'type': 'function',
        'function': {
            'name': 'log_calculate',
            'description': '计算一个数的对数',
            'parameters': {
                'type': 'object',
                'properties': {
                    'number': {'type': 'number', 'description': '要计算对数的数'},
                    'base': {'type': 'number', 'description': '对数的底数'}
                },
                'required': ['number', 'base']
            }
        }
    },
]

def asmd_calculate(a, b, operation):
    if operation == 'add':
        return a + b
    elif operation == 'subtract':
        return a - b
    elif operation == 'multiply':
        return a * b
    elif operation == 'divide':
        if b != 0:
            return a / b
        else:
            return "除数不能为零"
    
def power_calculate(base, exponent):
    return base ** exponent

def trigonometric_calculate(number, function):
    if function == 'sin':
        return math.sin(number)
    elif function == 'cos':
        return math.cos(number)
    elif function == 'tan':
        return math.tan(number)

def log_calculate(number, base):
    if base > 0 and base != 1 and number > 0:
        return math.log(number, base)
    else:
        return "底数必须大于0且不等于1，且被计算数必须大于0"

tools_implementations = {
    'asmd_calculate': asmd_calculate,
    'power_calculate': power_calculate,
    'trigonometric_calculate': trigonometric_calculate,
    'log_calculate': log_calculate
}

def agent_loop(messages : list):
    while True:
        response = client.chat.completions.create(
            model='qwen-plus',
            messages=messages,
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
                    messages.append({'role': 'tool', "tool_call_id": tool_call.id, 'name': tool_name, 'content': str(tool_result)})
                else:
                    messages.append({'role': 'tool', "tool_call_id": tool_call.id, 'name': tool_name, 'content': f"未找到工具{tool_name}的实现"})
        else:
            assistant_turn = {'role': 'assistant', 'content': message.content or ''}
            messages.append(assistant_turn)
            print(assistant_turn['content'])
            break

if __name__ == '__main__':
    history = []
    print("欢迎使用智能计算器,支持四则运算、幂运算、三角函数和对数计算。\n")
    history.append({'role': 'system', 'content': SYSTEM_PROMPT})
    while True:
        try:
            query = input("请输入你要计算的问题（输入'exit'退出）：")
            if query.lower() == 'exit':
                break
        except (EOFError, KeyboardInterrupt):
            print("未检测到输入，程序已退出。")
            break
        history.append({'role': 'user', 'content': query})
        agent_loop(history)
