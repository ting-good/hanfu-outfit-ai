import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any
import warnings
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")
warnings.filterwarnings('ignore')

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_EMBEDDING_MODEL_PATH = os.getenv(
    "EMBEDDING_MODEL_PATH",
    str(BASE_DIR / "paraphrase-multilingual-MiniLM-L12-v2")
)

class FashionVectorIndexer:
    """中式穿搭知识库向量化索引器"""
    
    def __init__(self,model_name: str):
        """
        初始化向量化索引器
        Args:
            model_name: 用于文本向量化的模型名称或路径
        """
        print("正在加载文本编码模型...")
        self.model = SentenceTransformer(model_name)
        self.dimension = self.model.get_sentence_embedding_dimension()
        print(f"模型维度: {self.dimension}")
    
    def prepare_rule_text(self, rule: Dict) -> str:
        """
        将规则转换为向量化文本
        """
        conditions = rule['conditions']
        
        # 构建语义丰富的文本块
        text_chunk = f"""
            穿搭建议：{rule['content']}

            适用条件：
            - 季节：{conditions['season']}
            - 场合：{conditions['occasion']}
            - 风格：{conditions['style']}
            - 面料：{conditions['fabric']}
            - 颜色：{conditions['color']}
            - 类型：{conditions['type']}
            """
        return text_chunk
    
    def vectorize_knowledge_base(self, json_path: str, output_dir: str = "vector_db"):
        """
        将知识库向量化并保存到磁盘
        Args:
            json_path: JSON知识库文件路径
            output_dir: 输出目录路径
        """
        print(f"正在加载知识库：{json_path}")
        
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        
        # 1. 加载JSON文件
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 2. 准备文本块
        print("正在准备文本块...")
        rules_data = []
        chunk_texts = []
        
        for rule in data['rules']:
            rules_data.append(rule)
            text_chunk = self.prepare_rule_text(rule)
            chunk_texts.append(text_chunk)
        
        # 3. 批量向量化
        print(f"正在向量化 {len(chunk_texts)} 条规则...")
        embeddings = self.model.encode(
            chunk_texts,
            show_progress_bar=True,
            convert_to_numpy=True
        )
        
        # 4. 归一化向量（用于余弦相似度）
        print("正在归一化向量...")
        faiss.normalize_L2(embeddings)
        
        # 5. 构建FAISS索引
        print("正在构建FAISS索引...")
        index = faiss.IndexFlatIP(self.dimension)  # 内积索引（归一化后=余弦相似度）
        index.add(embeddings)
        
        # 6. 保存所有数据
        print("正在保存向量化数据...")
        
        # 保存FAISS索引
        faiss.write_index(index, os.path.join(output_dir, "fashion_index.faiss"))
        
        # 保存向量
        np.save(os.path.join(output_dir, "embeddings.npy"), embeddings)
        
        # 保存文本数据
        with open(os.path.join(output_dir, "rules_data.json"), 'w', encoding='utf-8') as f:
            json.dump(rules_data, f, ensure_ascii=False, indent=2)
        
        # 保存文本块
        with open(os.path.join(output_dir, "chunk_texts.json"), 'w', encoding='utf-8') as f:
            json.dump(chunk_texts, f, ensure_ascii=False, indent=2)
        
        # 保存元数据
        metadata = {
            'dimension': self.dimension,
            'model_name': str(self.model),
            'num_rules': len(rules_data),
            'vector_db_version': '1.0'
        }
        with open(os.path.join(output_dir, "metadata.json"), 'w', encoding='utf-8') as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
        
        print(f"✓ 向量化完成！数据已保存到 {output_dir}/")
        print(f"✓ 规则数量：{len(rules_data)}")
        print(f"✓ 向量维度：{self.dimension}")
        print(f"✓ 索引大小：{index.ntotal}")
        
        return {
            'output_dir': output_dir,
            'num_rules': len(rules_data),
            'dimension': self.dimension
        }


def main():
    """主函数：向量化知识库"""
    import argparse
    
    parser = argparse.ArgumentParser(description='向量化中式穿搭知识库')
    parser.add_argument('--input', type=str, default='test_rules.json', 
                       help='输入JSON知识库路径')
    parser.add_argument('--output', type=str, default='vector_db',
                       help='输出目录路径')
    parser.add_argument('--model', type=str, 
                       default=DEFAULT_EMBEDDING_MODEL_PATH,
                       help='使用的嵌入模型名称或路径')
    
    args = parser.parse_args()
    
    print("🎎 中式穿搭知识库向量化程序")
    print("=" * 60)
    
    # 创建索引器
    indexer = FashionVectorIndexer(model_name=args.model)
    
    # 执行向量化
    result = indexer.vectorize_knowledge_base(args.input, args.output)
    
    print("\n✅ 向量化过程完成！")
    print("生成的文件：")
    print(f"  - {args.output}/fashion_index.faiss    (FAISS索引)")
    print(f"  - {args.output}/embeddings.npy         (向量数据)")
    print(f"  - {args.output}/rules_data.json        (规则数据)")
    print(f"  - {args.output}/chunk_texts.json       (文本块)")
    print(f"  - {args.output}/metadata.json          (元数据)")


if __name__ == "__main__":
    main()
