"""多轮检索 query 改写：把「对话历史 + 最新问题」压成一条自包含的检索语句。

用途与边界：
- 只用于检索（向量召回 / BM25 / Wiki 召回），回答仍用用户原问题，避免答非所问；
- 首轮（无历史）不改写，省掉一次无谓的模型调用与延迟；
- 改写失败、超时、空输出一律回退原问题，不阻断问答；改写结果同时用于日志排查。

放在 src/llm 下而不是 src/rag，是因为 src/rag/__init__ 会拉起 pipeline（连带 torch），
而本模块需要被 torch-free 的 chat_integration 直接引用。
"""
import logging
import re
from typing import Callable, List, Optional, Tuple

logger = logging.getLogger(__name__)

MAX_HISTORY_MESSAGES = 6   # 参与改写的历史条数（约 3 轮），太长反而稀释当前问题
MAX_HISTORY_CHARS = 500    # 单条历史截断，防止长回答撑爆改写请求
MAX_QUERY_CHARS = 300      # 改写结果上限，防止模型输出解释性长文

# 关闭「思考」以压低改写延迟（qwen3 系列开启思考时单次可到 8~10s）；厂商不支持时自动回退普通调用
NO_THINKING = {"enable_thinking": False}
_no_thinking_supported = True

REWRITE_SYSTEM_PROMPT = (
    "你是检索查询改写助手。根据对话历史，把用户最新问题改写成一条简短的检索语句（不超过 40 字）："
    "补全代词指代和省略的主语、保留关键术语与编号。"
    "只输出改写后的语句本身，不要解释、不要加引号、不要换行，不要抄写历史回答。"
    "若最新问题本身已自包含，就原样输出。"
)


def _clean(text: str) -> str:
    """清理模型输出：去引号/前缀/多余换行，并截断到上限。"""
    s = (text or "").strip()
    s = s.strip("\"'“”‘’「」『』《》")
    s = re.sub(r"^(改写后?的?检索语句|检索语句|改写结果|查询)[：:]\s*", "", s)
    s = s.split("\n")[0].strip()
    return s[:MAX_QUERY_CHARS]


def build_rewrite_messages(history: List[dict], query: str) -> List[dict]:
    """组装改写请求：system 指令 + 最近若干条历史 + 最新问题（纯函数，便于单测）。"""
    messages: List[dict] = [{"role": "system", "content": REWRITE_SYSTEM_PROMPT}]
    for m in (history or [])[-MAX_HISTORY_MESSAGES:]:
        role = m.get("role")
        content = (m.get("content") or "").strip()
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content[:MAX_HISTORY_CHARS]})
    messages.append({"role": "user", "content": f"最新问题：{query}\n\n请输出改写后的检索语句。"})
    return messages


def _default_chat(messages: List[dict], **kwargs) -> str:
    """默认用主模型改写；优先关闭思考以降低延迟，厂商不支持时回退普通调用（只探测一次）。"""
    global _no_thinking_supported
    from src.llm import llm_client  # 惰性导入：避免模块加载即建 OpenAI 客户端
    if _no_thinking_supported:
        try:
            return llm_client.chat(messages, extra_body=NO_THINKING, **kwargs)
        except Exception as e:
            _no_thinking_supported = False
            logger.info(f"改写调用不支持关闭思考（{type(e).__name__}），后续改用普通调用")
    return llm_client.chat(messages, **kwargs)


def rewrite_query(
    query: str,
    history: Optional[List[dict]],
    chat: Optional[Callable[..., str]] = None,
) -> Tuple[str, bool]:
    """改写检索用 query。

    返回 (检索用 query, 是否真的改动了)：
      - 无历史 / 空问题 → (原问题, False)，不调用模型
      - 调用失败或输出为空 → (原问题, False)
      - 模型原样返回 → (原问题, False)，避免把「没改写」记成改动
    """
    if not query or not query.strip() or not history:
        return query, False
    chat = chat or _default_chat
    try:
        out = chat(build_rewrite_messages(history, query), temperature=0.0, max_tokens=128)
    except Exception as e:
        logger.warning(f"query 改写失败，回退原问题: {e}")
        return query, False

    rewritten = _clean(str(out or ""))
    if not rewritten:
        return query, False
    if rewritten == query.strip():
        return query, False
    return rewritten, True