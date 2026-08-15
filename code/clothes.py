import os
import base64
import json
from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY")
DASHSCOPE_BASE_URL = os.getenv(
    "DASHSCOPE_BASE_URL",
    "https://dashscope.aliyuncs.com/compatible-mode/v1"
)


def get_dashscope_client():
    """Create the DashScope-compatible OpenAI client from environment variables."""
    if not DASHSCOPE_API_KEY:
        raise RuntimeError("请先设置环境变量 DASHSCOPE_API_KEY")
    return OpenAI(api_key=DASHSCOPE_API_KEY, base_url=DASHSCOPE_BASE_URL)

def image_to_base64(image_path):
    """将本地图片转换为base64编码"""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

def analyze_clothing(image_data, is_base64=True, notes=""):
    """
    分析衣物图片并提取新中式风格相关信息
    
    Args:
        image_data: 图片数据，可以是base64字符串或URL
        is_base64: 是否为base64格式，False则为URL
        notes: 可选备注信息
    """
    
    # 构建消息内容
    messages_content = []
    
    # 添加图片数据
    if is_base64:
        messages_content.append({
            "type": "image_url",
            "image_url": {
                "url": f"data:image/jpeg;base64,{image_data}"
            }
        })
    else:
        messages_content.append({
            "type": "image_url",
            "image_url": {"url": image_data}
        })
    
    # 添加文本提示
    messages_content.append({
        "type": "text",
        "text": """请仔细分析图像中的衣物，判断是否为汉服或新中式风格服装，并提取详细的属性信息。
        
        输出要求：
        1. 必须以严格的JSON格式输出，且仅输出JSON，不要有任何额外解释
        2. 根据衣物的实际类型，只填充对应的detail字段（上衣填top_detail，裙子填dress_detail等）
        3. 如果不是汉服或新中式风格，is_hanfu设为False
        4. 不确定的属性可以留空或设为null，但尽量填写

        请按照以下JSON格式输出：

        {
        "item_id": "自动生成一个唯一ID，格式如c_001",
        "name": "根据衣物特征给一个合适的名称",
        "is_hanfu": "布尔值，true表示是汉服或新中式风格，false表示不是",
        "category": "衣物的主类别：上衣、下装、外套、连衣裙、配饰",
        "sub_category": "衣物的具体子类型，例如：上襦、马面裙、披风、交领襦裙、比甲",
        "color": ["主要颜色列表", "次要颜色"],
        "material": ["主要材质列表"],
        "image_url": "如果是网络图片可填原URL，否则为空",
        "describe": "对衣物的详细描述，包括风格、特征等",
        "top_detail": {
            "neckline": "领型：交领、圆领、立领、对襟、坦领",
            "sleeve_type": "袖型：广袖、直袖、箭袖、琵琶袖、短袖",
            "length": "长度：短款、中长、长款",
            "fit": "合身度：宽松、合身、修身"
        },
        "bottom_detail": {
            "bottom_type": "裙或裤",
            "waist_type": "腰型：高腰、中腰、低腰",
            "length": "长度：及踝、及膝、短款",
            "skirt_structure": "裙型结构：马面、百褶、破裙、筒裙"
        },
        "outer_detail": {
            "outer_type": "外套类型：披风、大袖衫、褙子、半臂",
            "collar_type": "领型：立领、交领、圆领",
            "thickness": "厚度：薄、中等、厚",
            "closure": "闭合方式：系带、扣子、拉链"
        },
        "dress_detail": {
            "neckline": "领型",
            "sleeve_type": "袖型",
            "waist_type": "腰型：高腰、收腰、直筒",
            "skirt_structure": "裙型：A字、H型、马面",
            "length": "长度"
        },
        "hanfu_detail": {
            "dynasty_style": "朝代风格：唐、宋、明、魏晋、现代新中式",
            "fabric_craft": "面料工艺：提花、刺绣、扎染、印花",
            "pattern_theme": "图案主题：云纹、花卉、龙凤、几何、山水"
        },
        "culture_links": [
            {
            "title": "文化元素名称",
            "summary": "简要说明"
            }
        ]
        }

        注意：
        1. 根据衣物实际类型，只填充对应的detail字段（如上衣只填充top_detail，其他detail设为null）
        2. 如果不是汉服，hanfu_detail设为null
        3. culture_links数组可以包含0个或多个文化元素
        4. 所有字段都必须存在，没有值可以设为null或空数组
        """
    })
    
    # 如果有备注信息，添加到提示词中
    if notes:
        messages_content.append({
            "type": "text",
            "text": f"备注信息：{notes}"
        })
    
    # 调用API
    client = get_dashscope_client()
    completion = client.chat.completions.create(
        model="qwen3-vl-plus",
        messages=[
            {
                "role": "user",
                "content": messages_content
            }
        ],
        max_tokens=2048,  # 增加token限制以容纳复杂JSON
        temperature=0.1,  # 低温度确保输出稳定
        response_format={"type": "json_object"}  # 确保返回JSON格式
    )
    
    # 解析返回的JSON
    try:
        result = json.loads(completion.choices[0].message.content)
        return result
    except json.JSONDecodeError:
        print("返回的不是有效JSON，原始内容：")
        print(completion.choices[0].message.content)
        return None

def process_clothing_image(image_path=None, image_url=None, notes=""):
    """
    处理衣物图片的主函数
    
    Args:
        image_path: 本地图片路径
        image_url: 网络图片URL
        notes: 备注信息
    """
    if image_path and os.path.exists(image_path):
        # 处理本地图片
        print(f"处理本地图片: {image_path}")
        image_base64 = image_to_base64(image_path)
        result = analyze_clothing(image_base64, is_base64=True, notes=notes)
    elif image_url:
        # 处理网络图片
        print(f"处理网络图片: {image_url}")
        result = analyze_clothing(image_url, is_base64=False, notes=notes)
    else:
        print("请提供图片路径或URL")
        return None
    
    return result

# 使用示例
if __name__ == "__main__":
    # 处理网络图片
    image_url = "https://c-ssl.duitang.com/uploads/blog/202110/26/20211026201341_fa755.jpeg"
    result = process_clothing_image(image_url=image_url, notes="这是一件汉服图片")
    
    if result:
        print("\n分析结果:")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        
        # 保存结果到文件
        with open("clothing2.json", "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print("\n结果已保存到 clothing2.json")
