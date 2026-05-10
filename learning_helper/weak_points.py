import json
import os
from pathlib import Path
from datetime import datetime
from typing import List, Dict
from openai import OpenAI

# 薄弱知识点存储文件
WEAK_POINTS_FILE = Path(__file__).parent / "weak_points.json"

class WeakPointsManager:
    """管理薄弱知识点的存储和提取"""
    
    def __init__(self):
        self.file_path = WEAK_POINTS_FILE
        self.weak_points = self._load_weak_points()
    
    def _load_weak_points(self) -> Dict:
        """从本地加载薄弱知识点"""
        if self.file_path.exists():
            try:
                with open(self.file_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception as e:
                print(f"加载薄弱知识点失败: {e}")
                return {"points": []}
        return {"points": []}
    
    def _save_weak_points(self) -> None:
        """保存薄弱知识点到本地"""
        try:
            with open(self.file_path, 'w', encoding='utf-8') as f:
                json.dump(self.weak_points, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"保存薄弱知识点失败: {e}")
    
    def extract_weak_points(self, client: OpenAI, content: str, context_type: str = "问答") -> List[str]:
        """
        从用户的问题、错题或学习内容中提炼薄弱知识点
        :param client: OpenAI客户端
        :param content: 用户内容（问题、错题、作答等）
        :param context_type: 上下文类型（问答/错题/其他）
        :return: 提炼出的薄弱知识点列表
        """
        prompt = f"""请从以下{context_type}内容中提炼出学生的薄弱知识点。
要求：
1. 仅列出核心知识点，每个点控制在5-10个字以内
2. 多个知识点用逗号分隔
3. 如果没有明显的薄弱点，返回"无"

内容：
{content}

薄弱知识点："""
        
        response = client.chat.completions.create(
            model='qwen3.5-plus',
            messages=[
                {"role": "system", "content": "你是一个深度学习教学专家，擅长识别学生的薄弱知识点。"},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3  # 降低温度以获得更稳定的结果
        )
        
        result = response.choices[0].message.content.strip()
        if result == "无" or "无" in result:
            return []
        
        # 解析返回的知识点
        points = [p.strip() for p in result.split('，') if p.strip()]
        # 英文逗号也支持
        if not points:
            points = [p.strip() for p in result.split(',') if p.strip()]
        
        # 过滤掉包含"无"的知识点
        filtered_points = []
        for point in points:
            # 移除"薄弱知识点："前缀（如果存在）
            if point.startswith("薄弱知识点："):
                point = point.replace("薄弱知识点：", "")
            # 过滤掉包含"无"或为空的知识点
            if point and "无" not in point:
                filtered_points.append(point)
        
        return filtered_points
    
    def _normalize_point_name(self, point: str) -> str:
        """
        标准化知识点名称，移除常见停用词和标点符号
        :param point: 原始知识点名称
        :return: 标准化后的知识点名称
        """
        # 常见停用词
        stop_words = ["的", "基本", "概念", "操作", "运算", "原理", "基础", "核心", "关键"]
        normalized = point
        for word in stop_words:
            normalized = normalized.replace(word, "")
        # 移除标点符号和空白字符
        normalized = normalized.strip().replace("：", "").replace(":", "")
        return normalized
    
    def add_weak_point(self, point: str, context: str = "", context_type: str = "问答") -> None:
        """
        添加一个薄弱知识点
        :param point: 知识点名称
        :param context: 出现的上下文（可选）
        :param context_type: 上下文类型（问答/错题/其他）
        """
        # 标准化知识点名称用于相似度比较
        normalized_point = self._normalize_point_name(point)
        
        # 检查是否已存在相似的知识点
        for p in self.weak_points["points"]:
            normalized_existing = self._normalize_point_name(p["name"])
            # 如果标准化后的名称相似（一个包含另一个），则认为是相同知识点
            if (normalized_point in normalized_existing or 
                normalized_existing in normalized_point or
                normalized_point == normalized_existing):
                # 更新访问计数和最后访问时间
                p["count"] += 1
                p["last_seen"] = datetime.now().isoformat()
                # 如果新知识点名称更完整，可以更新名称
                if len(point) > len(p["name"]) and "无" not in point:
                    p["name"] = point
                self._save_weak_points()
                return
        
        # 添加新的知识点
        new_point = {
            "name": point,
            "count": 1,
            "context_type": context_type,
            "context": context[:100] if context else "",  # 保存前100个字的上下文
            "added_time": datetime.now().isoformat(),
            "last_seen": datetime.now().isoformat()
        }
        self.weak_points["points"].append(new_point)
        self._save_weak_points()
    
    def add_weak_points_batch(self, points: List[str], context: str = "", context_type: str = "问答") -> None:
        """批量添加薄弱知识点"""
        for point in points:
            if point and point != "无":
                self.add_weak_point(point, context, context_type)
    
    def get_weak_points(self, limit: int = 10) -> List[Dict]:
        """获取薄弱知识点列表（按出现次数排序）"""
        # 按出现次数降序排列
        sorted_points = sorted(self.weak_points["points"], key=lambda x: x["count"], reverse=True)
        return sorted_points[:limit]
    
    def get_weak_points_summary(self) -> str:
        """获取薄弱知识点的文本摘要"""
        points = self.get_weak_points(5)
        if not points:
            return "暂无薄弱知识点记录"
        
        summary = "主要薄弱知识点："
        for i, p in enumerate(points, 1):
            summary += f"\n{i}. {p['name']}（遇见{p['count']}次）"
        
        return summary
    
    def clear_weak_points(self) -> None:
        """清空所有薄弱知识点"""
        self.weak_points = {"points": []}
        self._save_weak_points()


# 全局单例
_manager = None

def get_weak_points_manager() -> WeakPointsManager:
    """获取薄弱知识点管理器单例"""
    global _manager
    if _manager is None:
        _manager = WeakPointsManager()
    return _manager


def extract_and_store_weak_points(client, user_content: str, assistant_content: str = '', context_type: str = '问答') -> str:
    """
    用于模型在问答或做题后自动调用，提炼并存储薄弱知识点。
    :param client: OpenAI客户端
    :param user_content: 用户输入内容
    :param assistant_content: 助手回答内容（可选）
    :param context_type: 上下文类型（问答/错题/其他）
    :return: 结果描述字符串
    """
    # 获取薄弱知识点管理器
    manager = get_weak_points_manager()
    
    # 组合内容用于提取薄弱知识点
    content = user_content
    if assistant_content:
        content = f"用户提问：{user_content}\n助手回答：{assistant_content}"
    
    # 提取薄弱知识点
    weak_points = manager.extract_weak_points(client, content, context_type)
    
    # 存储薄弱知识点
    if weak_points:
        manager.add_weak_points_batch(weak_points, content, context_type)
        result = f"已提炼并存储薄弱知识点：{', '.join(weak_points)}"
    else:
        result = "未识别出明显的薄弱知识点。"
    
    return result
