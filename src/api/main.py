"""FastAPI 应用：文档解析与分块接口

启动：
  uvicorn src.api.main:app --host 0.0.0.0 --port 8000
或：
  python -m src.api.main
"""
from contextlib import asynccontextmanager
import hashlib
from pathlib import Path
from typing import Optional

from fastapi import BackgroundTasks, Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from src.api.schemas import (
    AuthResponse,
    ChatRequest,
    ChunkResponse,
    Conversation,
    ConversationListResponse,
    FormatsResponse,
    HealthResponse,
    IngestResponse,
    LoginRequest,
    Message,
    MessageListResponse,
    ParseResponse,
    RegisterRequest,
    RetrieveResponse,
    UserInfo,
    WikiEligibleUpdate,
)
from src.auth import TOKEN_EXPIRY_MINUTES, create_access_token, hash_password, verify_password
from src.auth.deps import get_current_user
from src.db import db
from src.db.repository import (
    ChunkRepository,
    ConversationRepository,
    DocumentRepository,
    MessageRepository,
    UserRepository,
)
from src.parsers.chunker import ChunkStrategy, TextChunker
from src.parsers.factory import get_parser, supported_extensions
from src.rag import chat as rag_chat, chat_stream as rag_chat_stream, clear_chat_cache, process_ingest, retrieve as rag_retrieve, retrieve_images as rag_retrieve_images, submit_ingest
from src.vectorstore import image_vector_store, vector_store
from src.config import settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 启动时自动建表（PostgreSQL）
    try:
        db.init_schema()
        print("[startup] PostgreSQL 表结构已初始化")
    except Exception as e:
        print(f"[startup] PostgreSQL 建表失败（请检查数据库连接）：{e}")

    # 打印 LLM Wiki 生效配置（集中可观测，避免功能静默未启用）
    if settings.wiki_enabled:
        print(
            f"[startup] LLM Wiki 已启用：max_pages={settings.wiki_max_pages}, "
            f"chunks_per_page={settings.wiki_chunks_per_page}, in_chat={settings.wiki_in_chat}, "
            f"auto_regen={settings.wiki_auto_regen}, collection={settings.qdrant_wiki_collection}"
        )
    else:
        print("[startup] LLM Wiki 已禁用（WIKI_ENABLED=false）")

    # 启动时预热 PDFParser（加载 docling 模型），避免首次请求过慢
    try:
        get_parser("warmup.pdf")
        print("[startup] PDFParser 模型已加载")
    except Exception as e:
        print(f"[startup] PDFParser 预热失败（不影响其他格式）：{e}")
    yield


app = FastAPI(
    title="RAG 文档解析 API",
    description="支持 PDF / Word / Markdown / HTML / TXT / JSON / 图片（VLM 描述）的解析与分块",
    version="0.1.0",
    lifespan=lifespan,
)

# CORS 跨域配置（允许前端开发服务器访问）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # 生产环境请改为具体域名，如 ["http://localhost:5173"]
    allow_credentials=True,
    allow_methods=["*"],          # 允许所有 HTTP 方法
    allow_headers=["*"],          # 允许所有请求头（含 Authorization）
)


def _register_wiki_routes(app: FastAPI):
    """注册 LLM Wiki 相关路由（仅 WIKI_ENABLED=true 时调用，集中可观测）。"""
    from src.wiki import service as wiki_service

    @app.post("/wiki/generate", summary="触发该用户 Wiki 生成（异步）")
    async def wiki_generate(
        background_tasks: BackgroundTasks,
        current_user: dict = Depends(get_current_user),
    ):
        info = wiki_service.submit_wiki_generation(current_user["id"])
        if not info["reused"]:
            background_tasks.add_task(
                wiki_service.process_wiki_generation, info["job_id"], current_user["id"]
            )
        return info

    @app.get("/wiki/status", summary="最近一次 Wiki 生成任务状态")
    async def wiki_status(current_user: dict = Depends(get_current_user)):
        job = wiki_service.get_latest_job(current_user["id"])
        if not job:
            return {"status": "idle", "page_total": 0, "page_done": 0, "timings": {}}
        return {
            "status": job["status"],
            "page_total": job.get("page_total", 0),
            "page_done": job.get("page_done", 0),
            "error_msg": job.get("error_msg"),
            "generation_id": str(job["generation_id"]) if job.get("generation_id") else None,
            "generation_title": job.get("generation_title"),
            "timings": job.get("timings") or {},  # 各阶段耗时（秒）：load/cluster/naming/pages/index/total
            "created_at": job["created_at"].isoformat() if job.get("created_at") else None,
        }

    @app.get("/wiki/generations", summary="已保存的 Wiki 生成批次（按文档标题命名，可回看）")
    async def wiki_generations(current_user: dict = Depends(get_current_user)):
        return {"generations": wiki_service.list_generations(current_user["id"])}

    @app.get("/wiki/pages", summary="Wiki 页面列表（默认最近一次生成，可指定 generation_id）")
    async def wiki_list_pages(generation_id: Optional[str] = None,
                              current_user: dict = Depends(get_current_user)):
        data = wiki_service.list_pages(current_user["id"], generation_id)
        return {
            "generation": data.get("generation"),
            "pages": [
                {
                    "slug": r["slug"],
                    "title": r["title"],
                    "summary": r.get("summary"),
                    "status": r.get("status", "ready"),
                    "updated_at": r["updated_at"].isoformat() if r.get("updated_at") else None,
                }
                for r in data.get("pages") or []
            ],
        }

    @app.get("/wiki/pages/{slug}", summary="Wiki 页面详情（含溯源来源）")
    async def wiki_page_detail(slug: str, generation_id: Optional[str] = None,
                               current_user: dict = Depends(get_current_user)):
        detail = wiki_service.get_page_detail(current_user["id"], slug, generation_id)
        if detail is None:
            raise HTTPException(status_code=404, detail="页面不存在")
        return detail

    @app.post("/wiki/search", summary="Wiki 站内搜索")
    async def wiki_search(query: str, generation_id: Optional[str] = None,
                          current_user: dict = Depends(get_current_user)):
        return {"results": wiki_service.search_wiki(query, current_user["id"], generation_id=generation_id)}

    @app.get("/wiki/graph", summary="Wiki 页面关系图数据")
    async def wiki_graph(generation_id: Optional[str] = None,
                         current_user: dict = Depends(get_current_user)):
        return wiki_service.build_graph(current_user["id"], generation_id)

    @app.post("/wiki/pages/{slug}/regenerate", summary="重写单个 Wiki 页面（基于其来源 chunk）")
    async def wiki_regenerate_page(slug: str, generation_id: Optional[str] = None,
                                   current_user: dict = Depends(get_current_user)):
        try:
            return wiki_service.regenerate_page(current_user["id"], slug, generation_id)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))


if settings.wiki_enabled:
    _register_wiki_routes(app)
else:
    print("[startup] 跳过 Wiki 路由注册（WIKI_ENABLED=false）")


# 分块器参数（可按需调整）
DEFAULT_CHUNKER = TextChunker(
    strategy=ChunkStrategy.PARAGRAPH,
    max_chunk_size=1000,
    min_chunk_size=100,
    chunk_overlap=200,
)


# 静态文件目录（前端页面）
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
STATIC_DIR.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# 用户头像目录（项目根 data/avatars）
AVATAR_DIR = Path(__file__).resolve().parents[2] / "data" / "avatars"
AVATAR_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/avatars", StaticFiles(directory=str(AVATAR_DIR)), name="avatars")

ALLOWED_AVATAR_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".gif"}
MAX_AVATAR_SIZE = 2 * 1024 * 1024  # 2MB


def _versioned_avatar_url(avatar_url: Optional[str]) -> Optional[str]:
    """给头像 URL 加 ?v=<文件修改时间> 版本号，防止换新头像后浏览器仍用旧缓存"""
    if not avatar_url:
        return None
    file_path = AVATAR_DIR / Path(avatar_url).name
    if file_path.exists():
        return f"{avatar_url}?v={int(file_path.stat().st_mtime)}"
    return avatar_url


@app.get("/", include_in_schema=False)
async def root():
    """根路径返回前端 index.html（禁缓存，避免改前端后浏览器仍用旧版）"""
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(str(index_file), headers={"Cache-Control": "no-cache"})
    return {
        "name": "RAG 文档解析 API",
        "version": "0.1.0",
        "docs": "/docs",
    }


@app.get("/health", response_model=HealthResponse, summary="健康检查")
async def health():
    return HealthResponse()


@app.get("/formats", response_model=FormatsResponse, summary="支持的文件格式")
async def formats():
    return FormatsResponse(supported_extensions=supported_extensions())


@app.post(
    "/parse",
    response_model=ParseResponse,
    summary="解析文档（返回原始文本、表格、元数据）",
)
async def parse_file(file: UploadFile = File(...)):
    """上传文件，自动识别格式并解析，不做分块。"""
    filename = file.filename or "unnamed"
    file_bytes = await file.read()

    try:
        parser = get_parser(filename)
        result = parser.parse_from_bytes(file_bytes, filename)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"解析失败：{e}")

    return ParseResponse(
        filename=result.filename,
        total_pages=result.total_pages,
        total_chunks=result.total_chunks,
        table_count=result.table_count,
        raw_text=result.raw_text,
        tables=result.tables,
        metadata=result.metadata,
    )


@app.post(
    "/chunk",
    response_model=ChunkResponse,
    summary="解析并分块（返回 chunks 列表）",
)
async def chunk_file(
    file: UploadFile = File(...),
    max_chunk_size: Optional[int] = None,
    min_chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
):
    """上传文件，自动识别格式、解析并分块。

    可选查询参数覆盖默认分块大小。
    """
    filename = file.filename or "unnamed"
    file_bytes = await file.read()

    # 解析
    try:
        parser = get_parser(filename)
        result = parser.parse_from_bytes(file_bytes, filename)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"解析失败：{e}")

    # 分块（支持自定义参数）
    if max_chunk_size or min_chunk_size or chunk_overlap:
        chunker = TextChunker(
            strategy=ChunkStrategy.PARAGRAPH,
            max_chunk_size=max_chunk_size or DEFAULT_CHUNKER.max_chunk_size,
            min_chunk_size=min_chunk_size or DEFAULT_CHUNKER.min_chunk_size,
            chunk_overlap=chunk_overlap or DEFAULT_CHUNKER.chunk_overlap,
        )
    else:
        chunker = DEFAULT_CHUNKER

    # 分块：解析器自带 chunks（JSON 按记录预分块）优先，否则走通用 chunker
    chunks = result.chunks or chunker.split(result.raw_text)

    return ChunkResponse(
        filename=result.filename,
        chunk_count=len(chunks),
        chunks=chunks,
    )


# ===== 鉴权接口 =====

@app.post(
    "/auth/register",
    response_model=AuthResponse,
    summary="用户注册",
)
async def register(request: RegisterRequest):
    """注册新用户，返回 JWT token。"""
    existing = UserRepository.get_by_username(request.username)
    if existing:
        raise HTTPException(status_code=400, detail="用户名已存在")

    user_id = UserRepository.create(
        username=request.username,
        password_hash=hash_password(request.password),
        role="user",
    )
    token = create_access_token(
        subject=user_id,
        role="user",
        expires_minutes=TOKEN_EXPIRY_MINUTES[request.expires_in],
    )
    return AuthResponse(
        access_token=token,
        user_id=user_id,
        username=request.username,
        role="user",
    )


@app.post(
    "/auth/login",
    response_model=AuthResponse,
    summary="用户登录",
)
async def login(request: LoginRequest):
    """用户名密码登录，返回 JWT token。"""
    user = UserRepository.get_by_username(request.username)
    if user is None or not verify_password(request.password, user["password_hash"]):
        raise HTTPException(status_code=401, detail="用户名或密码错误")

    token = create_access_token(subject=str(user["id"]), role=user["role"])
    return AuthResponse(
        access_token=token,
        user_id=str(user["id"]),
        username=user["username"],
        role=user["role"],
        avatar_url=_versioned_avatar_url(user.get("avatar_url")),
    )


@app.get(
    "/auth/me",
    response_model=UserInfo,
    summary="获取当前登录用户信息",
)
async def me(current_user: dict = Depends(get_current_user)):
    """需要携带有效的 Authorization: Bearer <token>。"""
    current_user["avatar_url"] = _versioned_avatar_url(current_user.get("avatar_url"))
    return UserInfo(**current_user)


@app.post(
    "/users/me/avatar",
    response_model=UserInfo,
    summary="上传当前用户头像",
)
async def upload_avatar(
    file: UploadFile = File(...),
    current_user: dict = Depends(get_current_user),
):
    """上传自定义头像（jpg/jpeg/png/webp/gif，≤2MB），覆盖旧头像。需登录。"""
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_AVATAR_EXTS:
        raise HTTPException(status_code=400, detail="仅支持 jpg/jpeg/png/webp/gif 格式")

    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="文件内容为空")
    if len(data) > MAX_AVATAR_SIZE:
        raise HTTPException(status_code=400, detail="头像文件不能超过 2MB")

    # 删除该用户的旧头像文件（新旧扩展名可能不同）
    for old in AVATAR_DIR.glob(f"{current_user['id']}.*"):
        old.unlink(missing_ok=True)

    file_path = AVATAR_DIR / f"{current_user['id']}{ext}"
    file_path.write_bytes(data)

    avatar_url = f"/avatars/{file_path.name}"
    UserRepository.set_avatar(current_user["id"], avatar_url)

    return UserInfo(
        id=current_user["id"],
        username=current_user["username"],
        role=current_user["role"],
        avatar_url=_versioned_avatar_url(avatar_url),
    )


# ===== RAG 接口（需鉴权）=====

@app.post(
    "/ingest",
    response_model=IngestResponse,
    summary="入库：上传文档立即返回，解析/向量化后台异步执行",
)
async def ingest(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    current_user: dict = Depends(get_current_user),
):
    """上传文档：内容未重复时立即返回 document_id（status=processing），
    解析/分块/向量化在后台执行，前端轮询 /documents 看状态；内容重复则同步复用秒回。需登录。"""
    filename = file.filename or "unnamed"
    file_bytes = await file.read()

    try:
        result = submit_ingest(file_bytes, filename, user_id=current_user["id"])
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"入库失败：{e}")

    # 命中复用的已同步完成；新文档交给后台任务处理
    if result["status"] == "processing":
        background_tasks.add_task(
            process_ingest, result["document_id"], file_bytes, filename, current_user["id"]
        )
    return IngestResponse(**result)


@app.get("/documents", summary="获取当前用户的已入库文档列表")
async def list_documents(current_user: dict = Depends(get_current_user)):
    """只返回当前用户上传的文档（用户隔离）。需登录。"""
    rows = DocumentRepository.list_by_user(current_user["id"])
    return {
        "documents": [
            {
                "id": r["id"],
                "filename": r["filename"],
                "file_ext": r["file_ext"],
                "file_size": r.get("file_size"),
                "chunk_count": r["chunk_count"],
                "total_pages": r["total_pages"],
                "status": r.get("status", "completed"),
                "error_msg": r.get("error_msg"),
                "wiki_eligible": bool(r.get("wiki_eligible") or False),
                "uploaded_at": r["uploaded_at"].isoformat() if r.get("uploaded_at") else None,
            }
            for r in rows
        ]
    }


@app.delete("/documents/{document_id}", summary="删除文档及其向量")
async def delete_document(
    document_id: str,
    current_user: dict = Depends(get_current_user),
):
    """删除文档：同时清除 Qdrant 向量和 PostgreSQL 记录（chunks 级联删除）。需登录。"""
    doc = DocumentRepository.get_by_id(document_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="文档不存在")
    # 用户隔离校验：只能删自己的文档
    if str(doc.get("user_id") or "") != current_user["id"]:
        raise HTTPException(status_code=403, detail="无权删除他人文档")

    # 取出该文档所有 chunk 的 qdrant_point_id
    chunks = ChunkRepository.get_by_document_id(document_id)
    point_ids = [str(c["qdrant_point_id"]) for c in chunks if c.get("qdrant_point_id")]

    # 仅当这些向量不被其他文档引用时，才从 Qdrant 删除（文本集合 + 图片集合）
    if point_ids:
        ref_count = ChunkRepository.count_by_qdrant_ids_excluding_doc(point_ids, document_id)
        if ref_count == 0:
            vector_store.delete_by_ids(point_ids)
            image_vector_store.delete_by_ids(point_ids)

    # PG 删除文档（chunks 表 ON DELETE CASCADE 自动清理）
    db.execute("DELETE FROM documents WHERE id = %s", (document_id,))
    clear_chat_cache()  # 文档变化，清空问答缓存
    return {"ok": True, "deleted_chunks": len(chunks)}


@app.put("/documents/{document_id}", summary="热更新：替换已上传文档的内容")
async def update_document(
    document_id: str,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    current_user: dict = Depends(get_current_user),
):
    """替换文档内容：删除旧 chunks/向量（引用计数安全清理），文档 ID 不变，
    后台重新解析入库。内容未变化时直接返回，零开销。需登录。"""
    doc = DocumentRepository.get_by_id(document_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="文档不存在")
    if str(doc.get("user_id") or "") != current_user["id"]:
        raise HTTPException(status_code=403, detail="无权更新他人文档")
    if doc.get("status") == "processing":
        raise HTTPException(status_code=409, detail="文档正在处理中，请等待完成后再更新")

    filename = file.filename or doc["filename"]
    file_bytes = await file.read()
    content_hash = hashlib.sha256(file_bytes).hexdigest()
    if content_hash == doc.get("content_hash"):
        return {
            "document_id": document_id,
            "status": doc.get("status", "completed"),
            "updated": False,
            "detail": "内容未变化，无需更新",
        }

    # 删除旧 chunks：向量按引用计数清理（其他文档仍引用则保留），PG 行直接删
    chunks = ChunkRepository.get_by_document_id(document_id)
    point_ids = [str(c["qdrant_point_id"]) for c in chunks if c.get("qdrant_point_id")]
    if point_ids:
        ref_count = ChunkRepository.count_by_qdrant_ids_excluding_doc(point_ids, document_id)
        if ref_count == 0:
            vector_store.delete_by_ids(point_ids)
            image_vector_store.delete_by_ids(point_ids)
    ChunkRepository.delete_by_document_id(document_id)

    # 文档行重置为 processing（ID 不变），后台复用异步入库流程
    file_ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    DocumentRepository.reset_for_update(document_id, filename, file_ext, content_hash, len(file_bytes))
    clear_chat_cache()  # 旧内容已删除，立即失效相关问答缓存
    background_tasks.add_task(process_ingest, document_id, file_bytes, filename, current_user["id"])
    return {"document_id": document_id, "status": "processing", "updated": True}


@app.patch("/documents/{document_id}/wiki-eligible", summary="切换文档是否参与 LLM Wiki 生成")
async def set_wiki_eligible(
    document_id: str,
    payload: WikiEligibleUpdate,
    current_user: dict = Depends(get_current_user),
):
    """小文档默认参与 Wiki 生成，大文档默认关闭；用户可在此手动覆盖。切换后影响下一次 Wiki 生成。需登录。"""
    doc = DocumentRepository.get_by_id(document_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="文档不存在")
    if str(doc.get("user_id") or "") != current_user["id"]:
        raise HTTPException(status_code=403, detail="无权操作他人文档")
    DocumentRepository.set_wiki_eligible(document_id, current_user["id"], payload.eligible)
    clear_chat_cache()  # 检索范围变化，清空问答缓存
    return {"ok": True, "document_id": document_id, "wiki_eligible": payload.eligible}


@app.post(
    "/retrieve",
    response_model=RetrieveResponse,
    summary="检索：query → 向量召回 → 重排 → 返回相关块",
)
async def retrieve(
    query: str,
    top_k: Optional[int] = None,
    use_rerank: bool = True,
    current_user: dict = Depends(get_current_user),
):
    """根据 query 检索知识库中的相关片段。需登录。"""
    try:
        results = rag_retrieve(query, user_id=current_user["id"], top_k=top_k, use_rerank=use_rerank)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"检索失败：{e}")

    return RetrieveResponse(query=query, results=results)


@app.post(
    "/search/image",
    summary="以图搜图：上传图片，按视觉相似度检索已入库图片",
)
async def search_image(
    file: UploadFile = File(...),
    top_k: Optional[int] = None,
    current_user: dict = Depends(get_current_user),
):
    """上传查询图片，多模态 embedding 后在图片向量集合中检索相似图片。

    返回相似图片的 VLM 描述、原图路径（images 字段）与余弦相似度 score。需登录。
    """
    file_bytes = await file.read()
    try:
        results = rag_retrieve_images(file_bytes, user_id=current_user["id"], top_k=top_k)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"以图搜图失败：{e}")

    return {"filename": file.filename or "unnamed", "results": results}


@app.post(
    "/chat",
    summary="问答：检索 → 构造上下文（含多轮历史）→ LLM 生成回答",
)
async def chat(request: ChatRequest, current_user: dict = Depends(get_current_user)):
    """基于知识库的问答，自动保存多轮对话历史。

    - 不传 `conversation_id` 则新建对话
    - 传 `conversation_id` 则追加到已有对话，并带入最近 N 轮上下文
    """
    try:
        result = rag_chat(
            query=request.query,
            user_id=current_user["id"],
            conversation_id=request.conversation_id,
            use_rerank=request.use_rerank,
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"问答失败：{e}")

    return result


@app.post(
    "/chat/stream",
    summary="流式问答：SSE 逐 token 返回",
)
async def chat_stream_endpoint(request: ChatRequest, current_user: dict = Depends(get_current_user)):
    """流式问答接口，返回 SSE 事件流。

    事件格式（每行 `data: {json}\\n\\n`）：
      - {"type": "start", "conversation_id": "...", "sources": [...], "timings": {...}}
      - {"type": "token", "content": "..."}  (多次)
      - {"type": "done", "timings": {...}}

    timings 为各链路耗时（秒，3 位小数）：embed_query_s / vector_search_s / bm25_s /
    pg_fetch_s / rerank_s / retrieve_total_s / llm_ttft_s / llm_s / total_s；
    缓存命中时 cached=true。
    """
    import json

    def event_stream():
        try:
            for event in rag_chat_stream(
                query=request.query,
                user_id=current_user["id"],
                conversation_id=request.conversation_id,
                use_rerank=request.use_rerank,
            ):
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        except ValueError as e:
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)}, ensure_ascii=False)}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'message': f'问答失败：{e}'}, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ===== 多轮对话接口 =====

@app.get(
    "/conversations",
    response_model=ConversationListResponse,
    summary="获取当前用户的对话列表",
)
async def list_conversations(current_user: dict = Depends(get_current_user)):
    rows = ConversationRepository.list_by_user(current_user["id"])
    return ConversationListResponse(
        conversations=[Conversation(**r) for r in rows]
    )


@app.get(
    "/conversations/{conversation_id}/messages",
    response_model=MessageListResponse,
    summary="获取指定对话的全部消息",
)
async def list_messages(
    conversation_id: str,
    current_user: dict = Depends(get_current_user),
):
    conv = ConversationRepository.get_by_id(conversation_id)
    if conv is None or str(conv["user_id"]) != current_user["id"]:
        raise HTTPException(status_code=404, detail="对话不存在或无权访问")
    rows = MessageRepository.list_by_conversation(conversation_id)
    return MessageListResponse(messages=[Message(**r) for r in rows])


@app.delete(
    "/conversations/{conversation_id}",
    summary="删除对话及其全部消息",
)
async def delete_conversation(
    conversation_id: str,
    current_user: dict = Depends(get_current_user),
):
    conv = ConversationRepository.get_by_id(conversation_id)
    if conv is None or str(conv["user_id"]) != current_user["id"]:
        raise HTTPException(status_code=404, detail="对话不存在或无权访问")
    ConversationRepository.delete(conversation_id)
    return {"ok": True}


@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.detail, "error": exc.__class__.__name__},
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("src.api.main:app", host="0.0.0.0", port=8000, reload=False)
