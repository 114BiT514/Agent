import os
import json
import subprocess
from openai import OpenAI
from dotenv import load_dotenv

def run_terminal_command(command: str):
    full_command = f'chcp 65001 > nul && {command}'
    forbidden_words = ['del ', 'rd ', 'format', 'shutdown', 'nuke']
    if any(word in full_command.lower() for word in forbidden_words):
        return "错误：由于安全原因，禁止执行包含敏感词的命令。"
    try:
        result = subprocess.run(full_command, shell=True, capture_output=True, timeout=15)
        raw_output = result.stdout
        try:
            output_text = raw_output.decode('utf-8')
        except UnicodeDecodeError:
            output_text = raw_output.decode('gbk', errors='replace')

        if result.returncode == 0:
            # 如果输出为空，可能是命令运行了但没结果
            return output_text if output_text.strip() else "命令执行成功，但没有返回结果。"
        else:
            return f"执行返回错误码 {result.returncode}，错误信息：{output_text}"
    except Exception as e:
        return f"系统异常: {str(e)}"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, 'model.env'), override=True)

if os.getenv('BASE_URL') and os.getenv('API_KEY'):
    client = OpenAI(
        base_url=os.getenv('BASE_URL'),
        api_key=os.getenv('API_KEY')
    )
else:
    raise EnvironmentError("BASE_URL and API_KEY must be set in the environment variables.")

SYSTEM_PROMPT = "你是一个会调用终端工具的智能终端助手。"

TOOLS = [
    {
        'type': 'function',
        'function': {
            'name': 'list_directory',
            'description': '列出指定目录下的文件和文件夹清单。',
            'parameters': {
                'type': 'object',
                'properties': {
                    'target_path': {'type': 'string', 'description': '目标路径，默认为当前目录'}
                }
            }
        }
    },
    {
        'type': 'function',
        'function': {
            'name': 'read_file_content',
            'description': '读取并显示文本文件的内容。',
            'parameters': {
                'type': 'object',
                'properties': {
                    'file_path': {'type': 'string', 'description': '文件完整路径'}
                },
                'required': ['file_path']
            }
        }
    },
    {
        'type': 'function',
        'function': {
            'name': 'write_file',
            'description': '创建新文件或覆盖已有文件，并写入内容。',
            'parameters': {
                'type': 'object',
                'properties': {
                    'file_path': {'type': 'string', 'description': '目标文件路径'},
                    'content': {'type': 'string', 'description': '要写入的文本内容'}
                },
                'required': ['file_path', 'content']
            }
        }
    },
    {
        'type': 'function',
        'function': {
            'name': 'create_folder',
            'description': '在指定位置创建一个新的文件夹。',
            'parameters': {
                'type': 'object',
                'properties': {
                    'folder_path': {'type': 'string', 'description': '文件夹路径'}
                },
                'required': ['folder_path']
            }
        }
    }
]

# 列出目录内容
def list_directory(target_path="."):
    target_path = os.path.normpath(target_path)
    return run_terminal_command(f'dir "{target_path}"')

# 读取文件内容
def read_file_content(file_path):
    file_path = os.path.normpath(file_path)
    if not os.path.isfile(file_path):
        return f"错误：{file_path} 不是一个有效的文件。"
    return run_terminal_command(f'type "{file_path}"')

# 写入/覆盖文件内容
def write_file(file_path, content):
    file_path = os.path.normpath(file_path)
    try:
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(content)
        return f"成功：已写入内容到 {file_path}"
    except Exception as e:
        return f"写入失败: {str(e)}"
    
# 创建文件夹
def create_folder(folder_path):
    folder_path = os.path.normpath(folder_path)
    return run_terminal_command(f'mkdir "{folder_path}"')
    
tools_implementations = {
    'list_directory': list_directory,
    'read_file_content': read_file_content,
    'write_file': write_file,
    'create_folder': create_folder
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
    print("欢迎使用智能终端助手\n")
    history.append({'role': 'system', 'content': SYSTEM_PROMPT})
    while True:
        try:
            query = input("请输入你要使用的功能（输入'exit'退出）：")
            if query.lower() == 'exit':
                break
        except (EOFError, KeyboardInterrupt):
            print("未检测到输入，程序已退出。")
            break
        history.append({'role': 'user', 'content': query})
        agent_loop(history)