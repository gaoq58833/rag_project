"""全局配置：从环境变量 / .env 加载"""
import os
from dataclasses import dataclass

try:
    from dotenv import load_dotenv
    load_dotenv()  # 加载项目根目录的 .env
except ImportError:
    pass


@dataclass
class Settings:
    # LLM
    llm_api_key: str = os.getenv("LLM_API_KEY", "")
    llm_base_url: str = os.getenv("LLM_BASE_URL", "")
    llm_model: str = os.getenv("LLM_MODEL", "qwen3.7-plus")

    # Vision（图片理解，OpenAI 兼容多模态接口）
    vision_api_key: str = os.getenv("VISION_API_KEY") or os.getenv("LLM_API_KEY", "")
    vision_base_url: str = os.getenv("VISION_BASE_URL") or os.getenv("LLM_BASE_URL", "")
    vision_model: str = os.getenv("VISION_MODEL", "qwen3.8-omni-flash")
    vision_temperature: float = float(os.getenv("VISION_TEMPERATURE", "0.1"))
    vision_max_tokens: int = int(os.getenv("VISION_MAX_TOKENS", "1024"))

    # Embedding
    embedding_api_key: str = os.getenv("EMBEDDING_API_KEY") or os.getenv("LLM_API_KEY", "")
    embedding_base_url: str = os.getenv("EMBEDDING_BASE_URL") or os.getenv("LLM_BASE_URL", "")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "qwen3.7-text-embedding")
    embedding_dim: int = int(os.getenv("EMBEDDING_DIM", "1024"))  # 换 embedding 模型时同步修改

    # 多模态 Embedding（以图搜图，DashScope 原生接口，非 OpenAI 兼容）
    mm_embedding_api_key: str = os.getenv("MM_EMBEDDING_API_KEY") or os.getenv("LLM_API_KEY", "")
    mm_embedding_base_url: str = os.getenv("MM_EMBEDDING_BASE_URL", "https://dashscope.aliyuncs.com")
    mm_embedding_model: str = os.getenv("MM_EMBEDDING_MODEL", "multimodal-embedding-v1")
    mm_embedding_dim: int = int(os.getenv("MM_EMBEDDING_DIM", "1024"))  # 换模型时同步修改，需重建 rag_images 集合

    # Reranker
    reranker_api_key: str = os.getenv("RERANKER_API_KEY") or os.getenv("LLM_API_KEY", "")
    reranker_base_url: str = os.getenv("RERANKER_BASE_URL") or os.getenv("LLM_BASE_URL", "")
    reranker_model: str = os.getenv("RERANKER_MODEL", "qwen3-rerank")

    # 模型降级：主模型调用失败时自动切换备用模型重试一次（均为阿里百炼）
    # 注意：embedding 备用模型必须保持 1024 维；不同模型向量空间不同，降级仅作应急
    llm_fallback_model: str = os.getenv("LLM_FALLBACK_MODEL", "qwen-plus")
    embedding_fallback_model: str = os.getenv("EMBEDDING_FALLBACK_MODEL", "text-embedding-v4")
    vision_fallback_model: str = os.getenv("VISION_FALLBACK_MODEL", "qwen-vl-max")
    reranker_fallback_model: str = os.getenv("RERANKER_FALLBACK_MODEL", "gte-rerank-v2")

    # Qdrant
    qdrant_url: str = os.getenv("QDRANT_URL", "http://localhost:6333")
    qdrant_path: str = os.getenv("QDRANT_PATH", "")  # 设了则用本地嵌入式模式，无需启服务
    qdrant_api_key: str = os.getenv("QDRANT_API_KEY", "")
    qdrant_collection: str = os.getenv("QDRANT_COLLECTION", "rag_chunks")
    qdrant_image_collection: str = os.getenv("QDRANT_IMAGE_COLLECTION", "rag_images")  # 以图搜图专用
    # HNSW 索引参数（仅创建集合时生效，改了需重建集合）
    qdrant_hnsw_m: int = int(os.getenv("QDRANT_HNSW_M", "16"))
    qdrant_hnsw_ef_construct: int = int(os.getenv("QDRANT_HNSW_EF_CONSTRUCT", "100"))
    qdrant_full_scan_threshold: int = int(os.getenv("QDRANT_FULL_SCAN_THRESHOLD", "10000"))

    # PostgreSQL
    pg_host: str = os.getenv("PG_HOST", "localhost")
    pg_port: int = int(os.getenv("PG_PORT", "5432"))
    pg_db: str = os.getenv("PG_DB", "rag")
    pg_user: str = os.getenv("PG_USER", "postgres")
    pg_password: str = os.getenv("PG_PASSWORD", "")

    # 分块参数
    chunk_max_size: int = int(os.getenv("CHUNK_MAX_SIZE", "1000"))
    chunk_min_size: int = int(os.getenv("CHUNK_MIN_SIZE", "100"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "200"))

    # RAG 检索
    retrieval_top_k: int = int(os.getenv("RETRIEVAL_TOP_K", "10"))
    rerank_top_n: int = int(os.getenv("RERANK_TOP_N", "3"))
    bm25_top_k: int = int(os.getenv("BM25_TOP_K", "10"))  # BM25 关键词召回数量
    chat_history_rounds: int = int(os.getenv("CHAT_HISTORY_ROUNDS", "5"))  # 多轮对话保留最近 N 轮
    query_rewrite_enabled: bool = os.getenv("QUERY_REWRITE_ENABLED", "true").lower() == "true"  # 多轮时用 LLM 改写检索 query（仅检索用，回答仍用原问题）

    # LLM 生成参数
    llm_temperature: float = float(os.getenv("LLM_TEMPERATURE", "0.2"))
    llm_max_tokens: int = int(os.getenv("LLM_MAX_TOKENS", "2048"))

    # 问答缓存
    chat_cache_ttl: int = int(os.getenv("CHAT_CACHE_TTL", "600"))  # 缓存过期时间（秒）
    chat_cache_maxsize: int = int(os.getenv("CHAT_CACHE_MAXSIZE", "500"))  # 最大缓存条目（LRU）
    chat_cache_history_sig_len: int = int(os.getenv("CHAT_CACHE_HISTORY_SIG_LEN", "20"))  # 历史签名取每条前 N 字

    # LLM Wiki（自动从已入库文档生成可浏览、可溯源、带互链的知识页面）
    wiki_enabled: bool = os.getenv("WIKI_ENABLED", "true").lower() == "true"
    wiki_in_chat: bool = os.getenv("WIKI_IN_CHAT", "false").lower() == "true"   # 问答时是否引入 Wiki 上下文（默认关闭，仅用传统检索）
    wiki_auto_regen: bool = os.getenv("WIKI_AUTO_REGEN", "false").lower() == "true"  # 入库后是否自动防抖重生成
    wiki_max_pages: int = int(os.getenv("WIKI_MAX_PAGES", "40"))              # 单用户最大页面数（聚类上限，控成本）
    wiki_chunks_per_page: int = int(os.getenv("WIKI_CHUNKS_PER_PAGE", "10"))  # 每页生成时召回的 chunk 数
    wiki_cluster_sim_threshold: float = float(os.getenv("WIKI_CLUSTER_SIM_THRESHOLD", "0.75"))  # 聚类余弦相似度阈值
    wiki_min_cluster_size: int = int(os.getenv("WIKI_MIN_CLUSTER_SIZE", "2")) # 小于此数的碎片聚类合并处理
    wiki_concurrency: int = int(os.getenv("WIKI_CONCURRENCY", "3"))           # 页面生成并发数
    wiki_max_chunks: int = int(os.getenv("WIKI_MAX_CHUNKS", "5000"))          # 参与聚类的最大 chunk 数（防超大用户）
    qdrant_wiki_collection: str = os.getenv("QDRANT_WIKI_COLLECTION", "rag_wiki")  # Wiki 页面向量集合名

    # JWT 鉴权
    jwt_secret: str = os.getenv("JWT_SECRET", "change-me-in-production")
    jwt_algorithm: str = os.getenv("JWT_ALGORITHM", "HS256")
    jwt_expire_minutes: int = int(os.getenv("JWT_EXPIRE_MINUTES", "1440"))  # 默认 24 小时


settings = Settings()
