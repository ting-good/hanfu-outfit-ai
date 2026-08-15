# 灵衿智鉴 AI 算法模块

本仓库整理的是“灵衿智鉴 / Aura Raiment - 基于场景感知的智慧穿搭与数字形制系统”项目中的 AI 算法模块。项目面向汉服与新中式穿搭场景，通过衣物图像理解、天气与场景感知、RAG 知识检索和大语言模型推理，为用户生成符合衣橱条件、环境约束和传统服饰文化规范的穿搭建议。

## 我的负责内容

我在项目中负责 AI 算法模块的设计与实现，主要包括：

- 服装图片理解：调用 Qwen VL 多模态模型，将用户上传的汉服/新中式服装图片解析为结构化衣物标签。
- 环境信息获取：接入 Open-Meteo API，根据经纬度获取天气、温度、降水、风速等穿搭约束。
- 知识库构建：将中式/汉服穿搭规则文本结构化为 JSON 规则，沉淀为本地知识库。
- RAG 检索：使用 sentence-transformers 生成文本向量，并基于 FAISS 建立本地向量索引。
- LLM 决策：结合用户需求、天气、衣橱标签和检索规则，调用 GLM 模型生成可解释的穿搭推荐。
- AI 接口约定：整理 AI 造型顾问、衣橱识别和推荐输出的数据格式，便于后端/客户端对接。

## 模块架构

```text
用户图片/衣橱数据
    -> clothes.py                 # 图像理解，生成衣物结构化标签

经纬度/日期
    -> weather.py                 # 获取实时天气与环境数据

穿搭规则文本
    -> knowledge_base.py          # LLM 抽取结构化规则
    -> vectorize_konwledge.py     # 向量化规则，生成 FAISS 索引

用户需求 + 天气 + 衣橱 + 规则检索结果
    -> decision.py                # 单轮推荐报告
    -> decision_dialog.py         # 对话式推荐接口
```

核心策略是“规则优先的 RAG + LLM 决策”：先从本地知识库检索与场景、季节、风格、面料等条件相关的穿搭规则，再将规则、天气和衣橱标签共同输入大模型，生成推荐方案与文化解释。

## 目录说明

```text
.
├── README.md
├── .env.example
├── .gitignore
└── code/
    ├── clothes.py                    # 服装图片识别与结构化标签生成
    ├── weather.py                    # Open-Meteo 天气数据获取
    ├── knowledge_base.py             # 规则文本结构化
    ├── vectorize_konwledge.py         # 知识库向量化与 FAISS 索引构建
    ├── decision.py                   # RAG + LLM 单轮穿搭推荐
    ├── decision_dialog.py            # 多轮对话式推荐
    ├── requirements.txt              # Python 依赖
    ├── API_DOCUMENTATION.md          # AI 造型顾问后端 API 约定
    ├── 智能穿搭推荐系统.md            # AI 模块设计说明
    ├── 服装api.md                    # 衣橱/服装识别接口草案
    └── decision输出格式.md            # 推荐输出格式说明
```

## 建议上传到 GitHub 的文件

建议上传：

- `README.md`
- `.gitignore`
- `.env.example`
- `code/requirements.txt`
- `code/clothes.py`
- `code/weather.py`
- `code/knowledge_base.py`
- `code/vectorize_konwledge.py`
- `code/decision.py`
- `code/decision_dialog.py`
- `code/API_DOCUMENTATION.md`
- `code/智能穿搭推荐系统.md`
- `code/服装api.md`
- `code/decision输出格式.md`
- `code/user_closet.json`、`code/clothing1.json`、`code/clothing2.json` 等脱敏示例数据
- `code/test_data.txt`、`code/test_rules.json`、`code/fashion_rules.json` 等可公开的数据样例

不建议上传：

- `.env` 或任何真实 API Key
- `code/paraphrase-multilingual-MiniLM-L12-v2/` 本地模型权重
- `code/vector_db/` 生成的 FAISS 向量库
- `code/.cache.sqlite`、`.cache/` 等缓存
- `code/detailed_recommendation.md`、`code/weather_data_today.json`、`code/clothing_analysis_result.json` 等运行输出
- `code/decision_dialog(4).py` 等本地备份文件
- 比赛计划书、技术报告模板等 `.docx` 材料

如果 `data.txt`、`fashion_rules.json` 或其他规则数据来自第三方文章、平台内容或未授权资料，上传公开仓库前应先确认版权来源；无法确认时建议只保留少量自造样例数据。

## 环境准备

建议使用 Python 3.10+。

```bash
cd code
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

复制环境变量模板并填写自己的密钥：

```bash
copy ..\.env.example ..\.env
```

关键环境变量：

- `DASHSCOPE_API_KEY`：用于 `clothes.py` 调用 Qwen VL。
- `ZHIPU_API_KEY`：用于 `decision.py` / `decision_dialog.py` 调用 GLM。
- `OPENAI_COMPAT_API_KEY`：用于 `knowledge_base.py` 抽取规则。
- `EMBEDDING_MODEL_PATH`：本地 sentence-transformers 模型路径，也可改为 Hugging Face 模型名。
- `FASHION_VECTOR_DB_PATH`：FAISS 向量库路径。

## 基本运行流程

1. 构建规则知识库：

```bash
python knowledge_base.py
```

2. 构建向量索引：

```bash
python vectorize_konwledge.py --input test_rules.json --output vector_db
```

3. 获取天气数据：

```bash
python weather.py
```

4. 运行单轮推荐：

```bash
python decision.py
```

5. 调用图片识别：

```bash
python clothes.py
```

## 当前实现状态

已实现 AI 模块的原型闭环：图片标签生成、天气获取、知识库结构化、向量检索和 LLM 推荐。当前代码更偏算法验证与接口联调，尚未封装为完整 FastAPI 服务；多轮对话中的历史记忆、用户偏好长期更新、规则库自动增量维护仍可继续完善。
