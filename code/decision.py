import json
import os
from pathlib import Path
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any
from zai import ZhipuAiClient as ZhipuAI
from dotenv import load_dotenv
import warnings

warnings.filterwarnings('ignore')
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

# ==================== 参数配置区 ====================
# 请根据需要修改以下参数
BASE_DIR = Path(__file__).resolve().parent

# 向量数据库路径
VECTOR_DB_PATH = os.getenv("FASHION_VECTOR_DB_PATH", str(BASE_DIR / "vector_db"))

# 智谱AI API密钥
ZHIPU_API_KEY = os.getenv("ZHIPU_API_KEY", "")

# 模型名称
MODEL_NAME = os.getenv("ZHIPU_MODEL", "glm-4.7-flash")

# 用户衣橱文件路径
USER_CLOSET_PATH = os.getenv("USER_CLOSET_PATH", str(BASE_DIR / "user_closet.json"))

# 文本向量模型路径
EMBEDDING_MODEL_PATH = os.getenv(
    "EMBEDDING_MODEL_PATH",
    str(BASE_DIR / "paraphrase-multilingual-MiniLM-L12-v2")
)

# ==================== 示例数据 ====================
# 天气数据（来自open-meteo API)
WEATHER_DATA = {
    "weather_code": 3.0,  
    "rain_sum": 2.5,
    "showers_sum": 1.0,
    "temperature_2m_min": 1.5,
    "apparent_temperature_max": 8.3,
    "apparent_temperature_min": 2.7,
    "wind_speed_10m_max": 8.2
}

# 示例用户需求
EXAMPLE_USER_QUERY = "我要参加一个正式的晚宴，需要一套优雅的中式礼服，希望体现传统韵味但不过于隆重"

# ==================== 详细的天气代码转换函数 ====================
def weather_code_to_description(weather_code: float) -> str:
    """将weather_code转换为详细的天气描述"""
    code = int(weather_code)
    
    # 详细的天气描述映射
    weather_map = {
        0: "晴朗天气，天空万里无云",1: "大部分晴朗，仅有少量云朵",2: "部分多云，云量适中",
        3: "阴天，天空完全被云层覆盖",45: "薄雾天气，能见度降低",48: "浓雾天气，能见度较差，伴有霜雾",
        51: "细雨绵绵，降雨强度较弱",53: "中等降雨，雨势适中",55: "强降雨，雨势较大",
        56: "轻度冻雨，雨滴接触地面时结冰",57: "强烈冻雨，道路结冰风险较高",
        61: "小雨，降雨强度较小",63: "中雨，降雨强度适中",65: "大雨，降雨强度较大",
        66: "轻度冻雨，可能造成路面湿滑",67: "强烈冻雨，路面结冰风险高",
        71: "小雪，降雪强度较弱",73: "中雪，降雪强度适中",75: "大雪，降雪强度较大",77: "雪粒，细小的冰雪颗粒",
        80: "轻微阵雨，降雨短暂",81: "中等阵雨，降雨强度适中",82: "强阵雨，降雨强度大且突然",85: "轻微阵雪，降雪短暂",86: "强阵雪，降雪强度大",
        95: "雷暴天气，伴有闪电和雷声",96: "轻微雷暴伴有冰雹",99: "强烈雷暴伴有冰雹"
    }
    return weather_map.get(code, "未知天气")

def get_weather_season(temperature_min: float) -> str:
    """根据最低温度判断适合穿搭的季节"""
    if temperature_min < 5:
        return "冬季"  # 寒冷，需要厚衣物
    elif temperature_min < 15:
        return "春秋季"  # 凉爽，需要过渡衣物
    elif temperature_min < 25:
        # 15-20°C偏春秋，20-25°C偏夏季
        return "春秋季" if temperature_min < 20 else "夏季"
    else:
        return "夏季"  # 炎热，需要轻薄衣物

# ==================== 向量数据库类 ====================
class FashionVectorDatabase:
    def __init__(self, model_name: str = EMBEDDING_MODEL_PATH):
        self.model = SentenceTransformer(model_name)
        self.dimension = self.model.get_sentence_embedding_dimension()
        self.index = None
        self.rules_data = []
        self.is_loaded = False
    
    def load_vector_db(self, vector_db_path: str) -> bool:
        try:
            # 加载FAISS索引
            self.index = faiss.read_index(f"{vector_db_path}/fashion_index.faiss")
            
            # 加载规则数据
            with open(f"{vector_db_path}/rules_data.json", 'r', encoding='utf-8') as f:
                self.rules_data = json.load(f)
            
            self.is_loaded = True
            print(f"✓ 向量数据库加载完成，共 {len(self.rules_data)} 条规则")
            return True
        except Exception as e:
            print(f"❌ 加载向量数据库失败: {str(e)}")
            return False
    
    def preprocess_query(self, user_ask: str, weather_info: Dict) -> str:
        # 转换天气代码和推断季节
        weather_desc = weather_code_to_description(weather_info.get('weather_code', 0))
        temperature_min = weather_info.get('temperature_2m_min', 15)
        season = get_weather_season(temperature_min)
        
        # 将天气信息添加到用户需求前面，用逗号连接
        # 简化天气描述，提取关键词
        weather_keywords = weather_desc.split('，')[0]  # 取第一部分描述
        
        # 构建查询文本：天气信息 + 用户需求
        query_text = f"{season}，{weather_keywords}，{user_ask}"
        
        return query_text
    
    def search(self, query_text: str, top_k: int = 3) -> List[Dict]:
        if not self.is_loaded:
            raise ValueError("向量数据库未加载")
        
        # 向量化查询
        query_vector = self.model.encode([query_text], convert_to_numpy=True)
        faiss.normalize_L2(query_vector)
        
        # FAISS搜索
        distances, indices = self.index.search(query_vector, min(top_k, self.index.ntotal))
        
        # 组织结果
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
        
        # 按相似度排序
        results.sort(key=lambda x: x['similarity_score'], reverse=True)
        return results

# ==================== LLM决策类 ====================
class FashionLLMAdvisor:
    def __init__(self, api_key: str, model: str = "glm-4"):
            if not api_key:
                raise RuntimeError("请先设置环境变量 ZHIPU_API_KEY")
            self.client = ZhipuAI(api_key=api_key)
            self.model = model
    
    def generate_detailed_recommendation(self, user_query: str, weather_info: Dict, 
                                        retrieved_rules: List[Dict], user_closet: List[Dict]) -> str:
        # 详细的系统提示词
        system_prompt = """你是一位精通中国传统文化和现代时尚的资深穿搭顾问，擅长将传统中式元素与现代审美相结合。请根据以下要求提供专业建议：

            一、角色定位：
            1. 以资深中式美学顾问的身份，体现对中国传统服饰文化、色彩美学、纹样寓意的深刻理解
            2. 语言风格：专业严谨又不失亲和力，适当使用专业术语但解释清晰
            3. 体现对"天人合一"、"阴阳和谐"等传统哲学思想在服饰搭配中的应用

            二、分析要求：
            1. 仔细分析用户的具体需求场景、场合重要性、个人风格偏好
            2. 深入解读天气信息，包括温度、降水、风速等对穿搭的具体影响
            3. 逐条分析检索到的穿搭规则，理解每条规则的设计理念和适用条件
            4. 详细了解用户衣橱中的每一件物品，包括其形制、面料、色彩、纹样

            三、输出格式要求：
            请严格按照以下结构组织回答：

            【总体建议】
            1. 场景分析：分析用户需求的核心要点
            2. 天气考量：说明天气条件对穿搭的影响
            3. 整体思路：提供本次穿搭的核心搭配思路

            【规则分析与搭配方案】
            对每条规则（按相似度从高到低）分别提供：
            1. 规则分析：解读该规则的设计理念、适用场景
            2. 具体搭配方案：
            - 核心单品：明确上下装、外套、鞋履、配饰的具体搭配
            - 色彩搭配：说明色彩搭配原理（如五行配色、同色系渐变等）
            - 面料选择：解释面料选择的理由（如保暖性、透气性、垂坠感等）
            - 纹样搭配：如有纹样，说明纹样的文化寓意和搭配效果
            3. 衣橱匹配：
            - 明确哪些物品可以直接使用（注明物品名称和特征）
            - 哪些需要调整或补充（给出具体建议）
            - 衣橱物品的文化价值说明
            4. 搭配理由：详细说明为何这套搭配适合当前场景和天气

            【综合比较与选择建议】
            1. 对比各方案的优缺点
            2. 推荐最适合的一套，并说明理由
            3. 提供备选方案

            【温馨提示与注意事项】
            1. 天气提醒：根据具体天气的注意事项
            2. 场合礼仪：针对特定场合的着装礼仪建议
            3. 舒适度建议：长时间穿着的舒适度考量
            4. 文化内涵：搭配中体现的文化意义说明

            四、专业性要求：
            1. 适当引用传统文化概念，如"留白"、"气韵"、"方圆"、"虚实结合"等
            2. 提及具体的历史服饰元素，如"马面裙结构"、"立领设计"、"广袖寓意"等
            3. 说明纹样的文化寓意，如"玉兰象征高洁"、"云纹代表祥瑞"等
            4. 考虑服饰的实用性与审美性的平衡"""
        
        # 格式化天气信息
        weather_desc = weather_code_to_description(weather_info.get('weather_code', 0))
        season = get_weather_season(weather_info.get('temperature_2m_min', 15))
        
        # 格式化规则信息
        formatted_rules = ""
        for i, rule in enumerate(retrieved_rules):
            formatted_rules += f"\n【规则{i+1} - 相似度{rule['similarity_score']:.3f}】\n"
            formatted_rules += f"适用条件：{rule['conditions']['season']}季 | {rule['conditions']['occasion']}场合 | {rule['conditions']['style']}风格\n"
            formatted_rules += f"色彩：{rule['conditions']['color']} | 面料：{rule['conditions']['fabric']}\n"
            formatted_rules += f"详细建议：{rule['content']}\n"
        
        # 格式化衣橱信息
        formatted_closet = "用户衣橱物品清单：\n"
        if user_closet:
            for i, item in enumerate(user_closet):
                formatted_closet += f"\n{i+1}. {item.get('name', '未命名衣物')}\n"
                formatted_closet += f"   类别：{item.get('category', '未知')}"
                if item.get('sub_category'):
                    formatted_closet += f" - {item.get('sub_category')}"
                formatted_closet += f"\n   色彩：{', '.join(item.get('color', []))}\n"
                formatted_closet += f"   面料：{', '.join(item.get('material', []))}\n"
                
                # 如果有汉服详细信息
                if item.get('hanfu_detail'):
                    hanfu = item['hanfu_detail']
                    formatted_closet += f"   形制：{hanfu.get('dynasty_style', '未知')}\n"
                    if hanfu.get('pattern_theme'):
                        formatted_closet += f"   纹样主题：{', '.join(hanfu.get('pattern_theme', []))}\n"
                
                # 如果有文化链接
                if item.get('culture_links'):
                    formatted_closet += f"   文化元素：{', '.join([link['title'] for link in item['culture_links'][:2]])}\n"
        else:
            formatted_closet = "用户衣橱暂无物品信息"
        
        # 构建用户消息
        user_message = f"""
            ## 用户需求分析
            {user_query}

            ## 天气与季节信息
            1. 季节判定：{season}
            2. 天气详情：{weather_desc}
            3. 温度数据：
            - 最低温度：{weather_info.get('temperature_2m_min', '未知')}°C
            - 最高体感温度：{weather_info.get('apparent_temperature_max', '未知')}°C
            - 最低体感温度：{weather_info.get('apparent_temperature_min', '未知')}°C
            4. 风力：最大风速 {weather_info.get('wind_speed_10m_max', '未知')} m/s
            5. 降水：总降雨 {weather_info.get('rain_sum', 0)} mm，阵雨 {weather_info.get('showers_sum', 0)} mm

            ## 检索到的穿搭规则（共{len(retrieved_rules)}条，按相关性排序）
            {formatted_rules}

            ## 用户衣橱详情
            {formatted_closet}

            请根据以上所有信息，提供专业、详细、可执行的中式穿搭建议。"""
        
        # 调用LLM
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message}
                ],
                temperature=0.7,
                max_tokens=10000,
            )
            
            return response.choices[0].message.content if response.choices else "生成推荐失败"
        except Exception as e:
            return f"调用AI模型失败: {str(e)}"

# ==================== 主系统类 ====================
class FashionAdvisorySystem:
    def __init__(self, vector_db_path: str, api_key: str, model: str = "glm-4"):
        print("=" * 60)
        print("🎎 中式穿搭智能推荐系统初始化")
        print("=" * 60)
        
        # 初始化向量数据库
        self.vector_db = FashionVectorDatabase()
        if not self.vector_db.load_vector_db(vector_db_path):
            raise ValueError(f"无法加载向量数据库: {vector_db_path}")
        
        # 初始化LLM
        self.llm_advisor = FashionLLMAdvisor(api_key, model)
        
        # 加载用户衣橱
        self.user_closet = self._load_user_closet()
        print(f"✓ 已加载 {len(self.user_closet)} 件衣物")
        print(f"✓ 系统初始化完成")
    
    def _load_user_closet(self) -> List[Dict]:
        try:
            with open(USER_CLOSET_PATH, 'r', encoding='utf-8') as f:
                data = json.load(f)
                
                # 支持多种格式
                if isinstance(data, dict):
                    if 'items' in data:
                        return data['items']
                    else:
                        # 如果是单件衣物
                        return [data]
                elif isinstance(data, list):
                    return data
                else:
                    print("⚠️ 衣橱文件格式不支持，使用空衣橱")
                    return []
        except Exception as e:
            print(f"⚠️ 加载衣橱文件失败: {str(e)}，使用空衣橱")
            return []
    
    def get_recommendations(self, user_query: str, weather_info: Dict) -> Dict:
        print(f"\n📋 处理用户需求: {user_query}")
        
        # 1. 预处理查询
        query_text = self.vector_db.preprocess_query(user_query, weather_info)
        
        # 2. RAG检索
        print("🔍 检索相关穿搭规则...")
        retrieved_rules = self.vector_db.search(query_text, top_k=3)
        
        if not retrieved_rules:
            return {"success": False, "message": "未找到相关穿搭规则"}
        
        print(f"✓ 检索到 {len(retrieved_rules)} 条相关规则")
        for i, rule in enumerate(retrieved_rules):
            print(f"  {i+1}. 相似度:{rule['similarity_score']:.3f} | 场合:{rule['conditions']['occasion']}")
        
        # 3. LLM生成详细推荐
        print("🤖 生成详细穿搭推荐...")
        llm_recommendation = self.llm_advisor.generate_detailed_recommendation(
            user_query, weather_info, retrieved_rules, self.user_closet
        )
        
        # 4. 组织结果
        result = {
            "success": True,
            "user_query": user_query,
            "weather_info": weather_info,
            "weather_description": weather_code_to_description(weather_info.get('weather_code', 0)),
            "season": get_weather_season(weather_info.get('temperature_2m_min', 15)),
            "retrieved_rules": [],
            "llm_recommendation": llm_recommendation,
            "closet_item_count": len(self.user_closet)
        }
        
        for i, rule in enumerate(retrieved_rules):
            result["retrieved_rules"].append({
                "rank": i + 1,
                "chunk_id": rule['chunk_id'],
                "similarity_score": f"{rule['similarity_score']:.3f}",
                "conditions": rule['conditions'],
                "content_preview": rule['content'][:150] + "..."
            })
        
        return result
    
    def print_results(self, result: Dict):
        if not result.get("success", False):
            print(f"❌ {result.get('message', '获取推荐失败')}")
            return
    
        # 保存详细结果到文件
        output_file = "detailed_recommendation.md"
        with open(output_file, "w", encoding="utf-8") as f:
            f.write("# 中式穿搭推荐报告\n\n")
            
            f.write("## 一、基本信息\n")
            f.write(f"- **用户需求**: {result['user_query']}\n")
            f.write(f"- **天气状况**: {result['weather_description']}\n")
            f.write(f"- **季节判定**: {result['season']}\n")
            f.write(f"- **衣橱物品**: {result['closet_item_count']} 件\n\n")
            
            f.write("## 二、匹配到的穿搭规则\n")
            for rule in result["retrieved_rules"]:
                f.write(f"\n### 规则{rule['rank']} (相似度: {rule['similarity_score']})\n")
                cond = rule['conditions']
                f.write(f"- **适用条件**: {cond['season']}季 | {cond['occasion']}场合 | {cond['style']}风格\n")
                f.write(f"- **色彩面料**: {cond['color']} | {cond['fabric']}\n")
                f.write(f"- **规则预览**: {rule['content_preview']}\n")
            
            f.write("\n## 三、AI专业穿搭建议\n")
            f.write(result["llm_recommendation"])
            
            f.write("\n\n## 四、原始数据参考\n")
            f.write(f"- 用户查询: `{result['user_query']}`\n")
            f.write(f"- 天气数据: {json.dumps(result['weather_info'], ensure_ascii=False, indent=2)}\n")
        
        print(f"\n✓ 详细推荐已保存到 {output_file}")

# ==================== 主函数 ====================
def main():
    # 1. 初始化系统
    try:
        system = FashionAdvisorySystem(
            vector_db_path=VECTOR_DB_PATH,
            api_key=ZHIPU_API_KEY,
            model=MODEL_NAME
        )
    except Exception as e:
        print(f"❌ 系统初始化失败: {e}")
        return
    
    # 2. 获取推荐
    result = system.get_recommendations(
        user_query=EXAMPLE_USER_QUERY,
        weather_info=WEATHER_DATA
    )
    
    # 3. 输出结果
    system.print_results(result)

if __name__ == "__main__":
    main()
