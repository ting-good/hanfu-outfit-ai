import json
import os
from pathlib import Path
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any, Tuple
from zai import ZhipuAiClient as ZhipuAI
from dotenv import load_dotenv
import warnings

warnings.filterwarnings('ignore')
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

BASE_DIR = Path(__file__).resolve().parent
VECTOR_DB_PATH = os.getenv("FASHION_VECTOR_DB_PATH", str(BASE_DIR / "vector_db"))
ZHIPU_API_KEY = os.getenv("ZHIPU_API_KEY", "")
ZHIPU_MODEL = os.getenv("ZHIPU_MODEL", "glm-4.7-flash")
EMBEDDING_MODEL_PATH = os.getenv(
    "EMBEDDING_MODEL_PATH",
    str(BASE_DIR / "paraphrase-multilingual-MiniLM-L12-v2")
)

# ==================== 天气代码转换函数 ====================
def weather_code_to_description(weather_code: float) -> str:
    """将weather_code转换为天气描述"""
    code = int(weather_code)
    weather_map = {
        0: "晴朗天气，天空万里无云", 1: "大部分晴朗，仅有少量云朵", 2: "部分多云，云量适中",
        3: "阴天，天空完全被云层覆盖", 45: "薄雾天气，能见度降低", 48: "浓雾天气，能见度较差，伴有霜雾",
        51: "细雨绵绵，降雨强度较弱", 53: "中等降雨，雨势适中", 55: "强降雨，雨势较大",
        56: "轻度冻雨，雨滴接触地面时结冰", 57: "强烈冻雨，道路结冰风险较高",
        61: "小雨，降雨强度较小", 63: "中雨，降雨强度适中", 65: "大雨，降雨强度较大",
        66: "轻度冻雨，可能造成路面湿滑", 67: "强烈冻雨，路面结冰风险高",
        71: "小雪，降雪强度较弱", 73: "中雪，降雪强度适中", 75: "大雪，降雪强度较大", 77: "雪粒，细小的冰雪颗粒",
        80: "轻微阵雨，降雨短暂", 81: "中等阵雨，降雨强度适中", 82: "强阵雨，降雨强度大且突然", 
        85: "轻微阵雪，降雪短暂", 86: "强阵雪，降雪强度大",
        95: "雷暴天气，伴有闪电和雷声", 96: "轻微雷暴伴有冰雹", 99: "强烈雷暴伴有冰雹"
    }
    return weather_map.get(code, "未知天气")

def get_weather_season(temperature_min: float) -> str:
    """根据最低温度判断季节"""
    if temperature_min < 5:
        return "冬季"
    elif temperature_min < 15:
        return "春秋季"
    elif temperature_min < 25:
        return "春秋季" if temperature_min < 20 else "夏季"
    else:
        return "夏季"

# ==================== 向量数据库类 ====================
class FashionVectorDatabase:
    def __init__(self, model_name: str = EMBEDDING_MODEL_PATH):
        self.model = SentenceTransformer(model_name)
        self.dimension = self.model.get_sentence_embedding_dimension()
        self.index = None
        self.rules_data = []
        self.is_loaded = False
    
    def load_vector_db(self, vector_db_path: str) -> bool:
        """加载向量数据库"""
        self.index = faiss.read_index(f"{vector_db_path}/fashion_index.faiss")
        with open(f"{vector_db_path}/rules_data.json", 'r', encoding='utf-8') as f:
            self.rules_data = json.load(f)
        self.is_loaded = True
        return True
    
    def preprocess_query(self, user_ask: str, weather_info: Dict) -> str:
        """预处理查询文本"""
        weather_desc = weather_code_to_description(weather_info.get('weather_code', 0))
        temperature_min = weather_info.get('temperature_2m_min', 15)
        season = get_weather_season(temperature_min)
        weather_keywords = weather_desc.split('，')[0]
        query_text = f"{season}，{weather_keywords}，{user_ask}"
        return query_text
    
    def search(self, query_text: str, top_k: int = 3) -> List[Dict]:
        """向量化检索"""
        if not self.is_loaded:
            raise ValueError("向量数据库未加载")
        
        query_vector = self.model.encode([query_text], convert_to_numpy=True)
        faiss.normalize_L2(query_vector)
        distances, indices = self.index.search(query_vector, min(top_k, self.index.ntotal))
        
        results = []
        for idx, score in zip(indices[0], distances[0]):
            if idx < len(self.rules_data):
                rule = self.rules_data[idx]
                results.append({
                    'chunk_id': rule['chunk_id'],
                    'content': rule['content'],
                    'conditions': rule['conditions'],
                    'similarity_score': float(score)
                })
        
        results.sort(key=lambda x: x['similarity_score'], reverse=True)
        return results

# ==================== LLM决策类 ====================
class FashionLLMAdvisor:
    def __init__(self, api_key: str, model: str = "glm-4.7-flash"):
        if not api_key:
            raise RuntimeError("请先设置环境变量 ZHIPU_API_KEY")
        self.client = ZhipuAI(api_key=api_key)
        self.model = model
    
    def generate_initial_recommendation(self, user_query: str, weather_info: Dict, 
                                      retrieved_rules: List[Dict], user_closet: List[Dict]) -> Dict:
        """生成初始推荐"""
        system_prompt = """你是一位精通中国传统文化和现代时尚的资深穿搭顾问，擅长将传统中式元素与现代审美相结合。
            请根据用户需求、天气信息、穿搭规则和衣橱物品，生成一套完整的中式穿搭建议。
            你必须以以下JSON格式返回：
            {
            "title": "整体穿搭标题",
            "description": "整体穿搭的详细描述",
            "explanation": "详细说明理由",
            "item_links": ["衣服ID数组"],
            "heritage_content": "穿搭中蕴含的汉服文化内容",
            "tags": ["穿搭风格的年代", 例如"唐代"，“明代”]
            }
            请确保JSON格式完全正确，不要返回任何其他内容。"""
        
        weather_desc = weather_code_to_description(weather_info.get('weather_code', 0))
        season = get_weather_season(weather_info.get('temperature_2m_min', 15))
        
        formatted_rules = ""
        for i, rule in enumerate(retrieved_rules):
            formatted_rules += f"\n【规则{i+1}】相似度{rule['similarity_score']:.3f}\n"
            formatted_rules += f"适用条件：{rule['conditions']['season']}季 | {rule['conditions']['occasion']}场合 | {rule['conditions']['style']}风格\n"
            formatted_rules += f"详细建议：{rule['content']}\n"
        
        formatted_closet = "用户衣橱物品清单：\n"
        if user_closet:
            for item in user_closet:
                formatted_closet += f"\n- {item.get('name', '未命名衣物')} (ID: {item.get('item_id', '无')})\n"
                formatted_closet += f"  类别：{item.get('category', '未知')}"
                if item.get('sub_category'):
                    formatted_closet += f" - {item.get('sub_category')}"
                formatted_closet += f"\n  色彩：{', '.join(item.get('color', []))}\n"
        
        user_message = f"""
            ## 用户需求
            {user_query}

            ## 天气与季节信息
            - 季节：{season}
            - 天气：{weather_desc}
            - 温度：最低 {weather_info.get('temperature_2m_min', '未知')}°C
            - 降水：{weather_info.get('rain_sum', 0)} mm

            ## 检索到的穿搭规则（共{len(retrieved_rules)}条）
            {formatted_rules}

            ## 用户衣橱详情
            {formatted_closet}

            请综合考虑以上信息提供合适穿搭建议"""
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message}
            ],
            temperature=0.7,
            max_tokens=2000,
            response_format={"type": "json_object"}
        )
        
        if response.choices:
            suggestion_data = json.loads(response.choices[0].message.content)
            return suggestion_data
        
        return {
            "title": "中式典雅穿搭方案",
            "description": "基于您衣橱物品的搭配建议",
            "explanation": "考虑到天气和场合需求，选择了适合的搭配",
            "item_links": [],
            "heritage_content": "融合传统中式元素与现代审美",
            "tags": ["新中式", "现代改良"]
        }
    
    def continue_conversation(self, history: List[Dict],weather_info: Dict, 
                                       user_closet: List[Dict]) -> str:
        """继续对话，结合历史对话数据"""
        weather_desc = weather_code_to_description(weather_info.get('weather_code', 0))
        season = get_weather_season(weather_info.get('temperature_2m_min', 15))
        
        formatted_closet = "用户衣橱物品清单：\n"
        if user_closet:
            for item in user_closet:
                formatted_closet += f"\n- {item.get('name', '未命名衣物')} (ID: {item.get('item_id', '无')})\n"
                formatted_closet += f"  类别：{item.get('category', '未知')}"
                if item.get('sub_category'):
                    formatted_closet += f" - {item.get('sub_category')}"
                formatted_closet += f"\n  色彩：{', '.join(item.get('color', []))}\n"
        
        user_message = f"""
            ## 天气与季节信息
            - 季节：{season}
            - 天气：{weather_desc}
            - 温度：最低 {weather_info.get('temperature_2m_min', '未知')}°C
            - 降水：{weather_info.get('rain_sum', 0)} mm

            ## 用户衣橱详情
            {formatted_closet}
            """

        # 添加系统提示，强调结合历史对话
        system_prompt = f"""你是一位精通中国传统文化和现代时尚的资深穿搭顾问。
            已知天气信息、穿搭规则和衣橱物品如下：
            ## 天气与季节信息
            - 季节：{season}
            - 天气：{weather_desc}
            - 温度：最低 {weather_info.get('temperature_2m_min', '未知')}°C
            - 降水：{weather_info.get('rain_sum', 0)} mm

            ## 用户衣橱详情
            {formatted_closet}
            首先，请仔细阅读之前的对话历史并深入理解，继续为用户提供专业的穿搭建议和解答；
            其次，请认真阅读用户需求，结合历史对话内容，给出专业的建议。回答前请先判断用户是否需要给出新的穿搭推荐，如果用户
            需要给出新的穿搭建议，请根据天气与季节信息、衣橱物品等信息，按照下面的格式重新生成一套新的穿搭推荐：
            {{
            "type": "SUGGESTION",（必须为"SUGGESTION"）
            "suggestion": {{
                "title": "整体穿搭标题",
                "description": "整体穿搭的详细描述",
                "explanation": "详细说明理由",
                "item_links": ["衣服ID数组"],
                "heritage_content": "穿搭中蕴含的汉服文化内容",
                "tags": ["穿搭风格的年代", 例如"明代"，"唐代"]
                }}
            }}
            如果用户不需要给出新的穿搭建议，请按下面的格式回复：
            {{
            "type": "TEXT", （必须为"TEXT"）
            "text": "你不需要给出新的穿搭建议，请给出合理的回答即可"
            }}
            都是按照json格式返回，请确保格式正确，不需要其他内容
            最后，请注意保持对话的专业化，请确保回答与之前的建议保持一致性，并基于历史对话内容进行回应。
            """
        
        # 在历史对话前添加系统提示
        messages = [{"role": "system", "content": system_prompt}] + history
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.7,
            max_tokens=2000,
            response_format={"type": "json_object"}
        )
        ans = json.loads(response.choices[0].message.content)
        return ans

# ==================== 主系统类 ====================
class FashionAdvisorySystem:
    def __init__(self, vector_db_path: str, api_key: str, model: str = "glm-4.7-flash"):
        print("🎎 中式穿搭智能推荐系统初始化")
        
        self.vector_db = FashionVectorDatabase()
        if not self.vector_db.load_vector_db(vector_db_path):
            raise ValueError(f"无法加载向量数据库: {vector_db_path}")
        
        self.llm_advisor = FashionLLMAdvisor(api_key, model)
        print("✓ 系统初始化完成")
    
    def start_new_conversation(self, user_query: str, weather_info: Dict, user_closet: List[Dict]):
        """开始新的对话"""
        
        # 1. 预处理查询
        query_text = self.vector_db.preprocess_query(user_query, weather_info)
        
        # 2. RAG检索
        retrieved_rules = self.vector_db.search(query_text, top_k=3)
        
        if not retrieved_rules:
            return {
                "type": "error",
                "message": "未找到相关穿搭规则",
                "round": 1
            }

        # 3. LLM生成推荐
        suggestion = self.llm_advisor.generate_initial_recommendation(
            user_query, weather_info, retrieved_rules, user_closet
        )
        
        # 组织结果
        result = {
            "type": "SUGGESTION",
            "suggestion": suggestion,
        }
        
        return result
    
    def continue_conversation(self, history: List[Dict], weather_info: Dict, user_closet: List[Dict]) :
        """继续对话"""
        ai_response = self.llm_advisor.continue_conversation(history, weather_info, user_closet)
        return ai_response
    
#使用示例
def dialog(history: List[Dict], weather_data: dict, user_closet: List[Dict]):

    system = FashionAdvisorySystem(vector_db_path=VECTOR_DB_PATH,
                                   api_key=ZHIPU_API_KEY,
                                   model=ZHIPU_MODEL)
    new_conversation = True
    while True:
        user_input = input("请输入：")
        if user_input == "quit":
            return {}
        if new_conversation:
            result = system.start_new_conversation(user_query=user_input, weather_info=weather_data, user_closet=user_closet)
            new_conversation = False
        else:
            result = system.continue_conversation(history, weather_data, user_closet)
    return result
