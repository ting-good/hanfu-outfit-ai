import json
import re
import time
import os
import http.client
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

# ==================== 1. 配置部分 ====================
CONFIG = {
    "api_key": os.getenv("OPENAI_COMPAT_API_KEY", ""),
    "api_host": os.getenv("OPENAI_COMPAT_API_HOST", "api.chatanywhere.tech"),
    "api_endpoint": os.getenv("OPENAI_COMPAT_API_ENDPOINT", "/v1/chat/completions"),
    "model": os.getenv("OPENAI_COMPAT_MODEL", "gpt-3.5-turbo"),
    "data_file": os.getenv("KNOWLEDGE_SOURCE_FILE", "test_data.txt"),
    "output_file": os.getenv("KNOWLEDGE_OUTPUT_FILE", "test_rules.json"),
    "delay_between_requests": float(os.getenv("API_DELAY_SECONDS", "1.0")),  # 请求间隔(秒)
}

# ==================== 2. 文本处理模块 ====================
def split_text_into_chunks(text):
    """将文本分割成适合处理的块"""
    chunks = []
    # 先按空行分割段落
    paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
    
    for paragraph in paragraphs:
        # 如果段落太长，按句子分割
        if len(paragraph) > 300:
            # 简单的句子分割（按标点符号）
            sentences = re.split(r'[。！？；]', paragraph)
            sentences = [s.strip() for s in sentences if s.strip()]
            chunks.extend(sentences)
        else:
            chunks.append(paragraph)
    
    return chunks

# ==================== 3. HTTP API处理模块 ====================
def call_deepseek_api(text_chunk):
    """使用http.client调用API提取结构化信息"""
    if not CONFIG["api_key"]:
        raise RuntimeError("请先设置环境变量 OPENAI_COMPAT_API_KEY")
    
    system_prompt = """
    你是一个专业的时尚分析师，请从用户的穿搭建议中提取结构化信息。有些信息可能无法显式提取，还请你根据文本进行理解和总结。例如：“跨年夜”就表示是冬天
    要求：第一，对于穿搭风格，请不要空白，根据具体描述，自己思考后给出结果，常见的穿搭风格有：经典、淑女、浪漫、民族、前卫、轻快、学院、休闲、中性、田园、朋克、街头、简约、运动、优雅、未来
    第二，如果某个信息无法提取，返回空白
    第三，对于适用场景的描述，还请稍微详细一点。

    请提取以下信息，并以JSON格式返回：
    1. content: 原始穿搭建议文本
    2. conditions: 包含以下字段的对象：
       - season: 季节（春季、夏季、秋季、冬季）
       - fabric: 主要面料（如真丝、亚麻、棉麻等）
       - occasion: 适用场合（如踏青、茶会、职场、晚宴等）
       - style: 风格（如新中式、国风、禅意、复古等）
       - color: 主要颜色搭配
       - type: 服装类型组合（如上衣+下装+鞋子）
    
    注意：
    - 尽量提取具体信息，不要概括
    - 颜色提取主色调，用逗号分隔多个颜色
    - 服装类型提取具体单品名称
    
    请只返回JSON格式的结果，不要有其他文本。
    """
    
    try:
        # 创建HTTPS连接
        conn = http.client.HTTPSConnection(CONFIG["api_host"])
        
        # 准备请求数据
        payload = json.dumps({
            "model": CONFIG["model"],
            "messages": [
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": text_chunk
                }
            ],
            "temperature": 0.2,
            "max_tokens": 500
        })
        
        # 准备请求头
        headers = {
            'Authorization': f'Bearer {CONFIG["api_key"]}',
            'Content-Type': 'application/json'
        }
        
        # 发送请求
        conn.request("POST", CONFIG["api_endpoint"], payload, headers)
        
        # 获取响应
        res = conn.getresponse()
        data = res.read()
        response_text = data.decode("utf-8")
        
        # 关闭连接
        conn.close()
        
        # 解析响应
        response_json = json.loads(response_text)
        
        # 提取消息内容
        if "choices" in response_json and len(response_json["choices"]) > 0:
            content = response_json["choices"][0]["message"]["content"]
            
            # 清理响应文本，尝试提取JSON部分
            content = content.strip()
            
            # 尝试找到JSON开始和结束的位置
            json_start = content.find('{')
            json_end = content.rfind('}') + 1
            
            if json_start >= 0 and json_end > json_start:
                json_str = content[json_start:json_end]
                try:
                    result = json.loads(json_str)
                except json.JSONDecodeError:
                    # 如果JSON解析失败，返回默认结构
                    print(f"JSON解析失败，返回默认结构")
                    result = create_default_result(text_chunk)
            else:
                # 如果没有找到JSON，尝试直接解析整个内容
                try:
                    result = json.loads(content)
                except json.JSONDecodeError:
                    print(f"响应内容不是JSON格式: {content[:100]}...")
                    result = create_default_result(text_chunk)
        else:
            print(f"API响应格式错误: {response_text}")
            result = create_default_result(text_chunk)
        
        return result
    
    except json.JSONDecodeError as e:
        print(f"JSON解析错误: {e}")
        print(f"响应内容: {response_text if 'response_text' in locals() else '无响应'}")
        return create_default_result(text_chunk)
    except Exception as e:
        print(f"API调用出错: {e}")
        print(f"出错文本: {text_chunk[:100]}...")
        return create_default_result(text_chunk)

def create_default_result(text_chunk):
    """创建默认的返回结果"""
    return {
        "content": text_chunk,
        "conditions": {
            "season": "", "fabric": "", "occasion": "", 
            "style": "", "color": "", "type": ""
        }
    }

# ==================== 4. 主程序 ====================
def build_knowledge_base():
    """主函数：构建知识库"""
    print("开始构建知识库...")
    
    # 2. 读取数据文件
    print("读取数据文件...")
    try:
        with open(CONFIG['data_file'], 'r', encoding='utf-8') as f:
            text = f.read()
        print(f"读取成功，文本长度: {len(text)} 字符")
    except FileNotFoundError:
        print(f"错误：找不到数据文件 {CONFIG['data_file']}")
    
    # 3. 分割文本
    print("分割文本...")
    chunks = split_text_into_chunks(text)
    print(f"共分割为 {len(chunks)} 个文本块")
    
    # 显示前几个文本块
    for i, chunk in enumerate(chunks[:3]):
        print(f"文本块 {i+1} (前100字符): {chunk[:100]}...")
    
    # 4. 调用API处理每个块
    print("调用API处理文本...")
    rules = []
    
    for i, chunk in enumerate(chunks):
        print(f"处理第 {i+1}/{len(chunks)} 块...")
        print(f"文本内容: {chunk[:50]}...")
        
        # 调用API
        rule = call_deepseek_api(chunk)
        
        # 添加唯一ID
        rule["chunk_id"] = f"rule_{i+1:03d}"
        rules.append(rule)
        
        # 显示提取结果
        print(f"提取结果: 季节={rule['conditions']['season']}, 风格={rule['conditions']['style']}")
        
        # 延迟避免API限制
        time.sleep(CONFIG['delay_between_requests'])
    
    # 5. 构建知识库结构
    knowledge_base = {
        "metadata": {
            "name": "中式穿搭规则知识库",
            "total_rules": len(rules),
            "created_time": time.strftime("%Y-%m-%d %H:%M:%S")
        },
        "rules": rules
    }
    
    # 6. 保存为JSON文件
    print("保存知识库...")
    with open(CONFIG['output_file'], 'w', encoding='utf-8') as f:
        json.dump(knowledge_base, f, ensure_ascii=False, indent=2)
    
    print(f"知识库构建完成！保存到: {CONFIG['output_file']}")
    print(f"共生成 {len(rules)} 条穿搭规则")
    
    # 7. 显示简单统计
    show_statistics(knowledge_base)

def show_statistics(knowledge_base):
    """显示知识库统计信息"""
    rules = knowledge_base["rules"]
    
    # 统计季节分布
    season_count = {}
    for rule in rules:
        season = rule.get("conditions", {}).get("season", "")
        if season:
            season_count[season] = season_count.get(season, 0) + 1
    
    print("\n=== 知识库统计 ===")
    print("季节分布:")
    for season, count in season_count.items():
        print(f"  {season}: {count}条")
    
    # 统计风格（取前5个）
    style_count = {}
    for rule in rules:
        style = rule.get("conditions", {}).get("style", "")
        if style:
            style_count[style] = style_count.get(style, 0) + 1
    
    print("\n热门风格:")
    sorted_styles = sorted(style_count.items(), key=lambda x: x[1], reverse=True)[:5]
    for style, count in sorted_styles:
        print(f"  {style}: {count}条")


# ==================== 6. 运行程序 ====================
if __name__ == "__main__":
    build_knowledge_base()
