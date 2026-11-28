import os
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings, FakeEmbeddings
from transformers import AutoModel, AutoTokenizer
import torch

# 加载环境变量
load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
CHROMA_PERSIST_DIR = BASE_DIR / "vector_dbChroma向量库持久化存储"
HF_CACHE_DIR = BASE_DIR / ".hf_cache"
CHROMA_COLLECTION = "equipment_fault_kb"


def _get_local_hf_model_path():
    """返回本地 Hugging Face 缓存中的模型快照目录，优先离线加载。"""
    cache_root = Path.home() / ".cache" / "huggingface" / "hub"
    model_dir = cache_root / "models--BAAI--bge-small-zh-v1.5"
    if model_dir.exists():
        snapshots = sorted((model_dir / "snapshots").glob("*"))
        if snapshots:
            return str(snapshots[-1])
    return None


class LocalTextEmbeddings(Embeddings):
    """使用本地 Transformer 文本模型生成向量，避免 AutoProcessor 兼容性问题。"""

    def __init__(self, model_path):
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            local_files_only=True,
        )
        self.model = AutoModel.from_pretrained(
            model_path,
            local_files_only=True,
        )
        self.model.eval()

    def _embed(self, texts):
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        with torch.no_grad():
            output = self.model(**encoded).last_hidden_state
        mask = encoded["attention_mask"].unsqueeze(-1).expand(output.size()).float()
        vectors = (output * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        vectors = torch.nn.functional.normalize(vectors, p=2, dim=1)
        return vectors.cpu().tolist()

    def embed_documents(self, texts):
        return self._embed(texts)

    def embed_query(self, text):
        return self._embed([text])[0]


def get_embedding_model():
    """加载中文Embedding模型；缓存可用时离线加载，否则退回到稳定的 FakeEmbeddings。"""
    model_path = _get_local_hf_model_path()
    try:
        if model_path:
            print(f"检测到本地模型缓存：{model_path}")
            embedding = LocalTextEmbeddings(model_path)
        else:
            print("未检测到本地Embedding模型缓存，使用本地降级实现")
            return FakeEmbeddings(size=384)
        embedding.embed_query("离线加载测试")
        return embedding
    except Exception as exc:
        print(f"Embedding模型不可用，切换到本地降级实现：{exc}")
        return FakeEmbeddings(size=384)

def build_vector_store(documents):
    """
    构建向量数据库：将文本分块批量向量化并持久化到本地
    :param documents: 数据处理阶段生成的Document列表
    :return: 向量数据库实例
    """
    CHROMA_PERSIST_DIR.mkdir(parents=True, exist_ok=True)
    print("正在构建向量数据库，首次运行会自动下载Embedding模型，请稍候...")

    vector_store = Chroma.from_documents(
        documents=documents,
        embedding=get_embedding_model(),
        collection_name=CHROMA_COLLECTION,
        persist_directory=str(CHROMA_PERSIST_DIR),
    )

    print(f"✅ 向量库构建完成，已持久化到 {CHROMA_PERSIST_DIR}")
    print(f"📊 向量库中共有 {vector_store._collection.count()} 条向量")
    return vector_store

def load_vector_store():
    """加载已存在的向量数据库（后续开发直接调用，不用重复构建）"""
    if not CHROMA_PERSIST_DIR.exists():
        raise FileNotFoundError("向量库不存在，请先运行 build_vector_store 构建")

    vector_store = Chroma(
        collection_name=CHROMA_COLLECTION,
        embedding_function=get_embedding_model(),
        persist_directory=str(CHROMA_PERSIST_DIR),
    )
    print(f"✅ 向量库加载成功，当前共 {vector_store._collection.count()} 条向量")
    return vector_store

def test_retrieval(vector_store, query):
    """测试相似度检索，返回Top3相关文档，验证检索效果"""
    print(f"\n🔍 测试检索问题：{query}")
    results = vector_store.similarity_search(query, k=3)
    
    for i, doc in enumerate(results, 1):
        print(f"\n--- 第{i}条相关结果 ---")
        print(f"来源：{doc.metadata['source']} | 类型：{doc.metadata.get('data_type', '未知')}")
        print(f"内容片段：{doc.page_content[:150]}...")
    return results

# 直接运行此脚本：自动判断构建/加载 + 检索测试
if __name__ == "__main__":
    try:
        from src.data_process import run_full_data_process
    except ModuleNotFoundError:
        from data_process import run_full_data_process

    if CHROMA_PERSIST_DIR.exists() and any(CHROMA_PERSIST_DIR.iterdir()):
        print("检测到已有向量库，直接加载...")
        vs = load_vector_store()
    else:
        print("未检测到向量库，开始全流程数据处理并构建...")
        docs = run_full_data_process()
        vs = build_vector_store(docs)

    test_retrieval(vs, "AL001过电流故障怎么处理")
    test_retrieval(vs, "750W伺服的额定电流是多少")
