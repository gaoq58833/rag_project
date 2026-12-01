"""多轮检索 query 改写测试（纯函数 + 注入假 chat，不联网）。

覆盖：消息组装（只带有效历史、截断）、无历史/空问题不调用模型、
输出清理（引号/前缀/换行/超长）、失败与空输出回退、原样返回不算改动。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.llm import query_rewrite as qr  # noqa: E402

HISTORY = [
    {"role": "user", "content": "混合检索的阈值是多少？"},
    {"role": "assistant", "content": "向量召回 10 条，BM25 召回 10 条，用 RRF(k=60) 融合。"},
]


def case(name, fn):
    try:
        fn()
        print(f"  PASS  {name}")
        return True
    except AssertionError as e:
        print(f"  FAIL  {name}: {e}")
        return False
    except Exception as e:
        print(f"  ERROR {name}: {type(e).__name__}: {e}")
        return False


class FakeChat:
    """记录调用参数的假 chat 客户端。"""

    def __init__(self, output="", raises=None):
        self.output = output
        self.raises = raises
        self.calls = []

    def __call__(self, messages, temperature=None, max_tokens=None):
        self.calls.append({"messages": messages, "temperature": temperature, "max_tokens": max_tokens})
        if self.raises:
            raise self.raises
        return self.output


def test_build_messages():
    msgs = qr.build_rewrite_messages(HISTORY, "那它对延迟的影响呢？")
    assert msgs[0]["role"] == "system" and "检索查询改写" in msgs[0]["content"]
    assert msgs[1] == HISTORY[0] and msgs[2] == HISTORY[1]
    assert msgs[-1]["role"] == "user"
    assert "那它对延迟的影响呢？" in msgs[-1]["content"]


def test_build_messages_filters_invalid_and_truncates():
    long_reply = "x" * (qr.MAX_HISTORY_CHARS + 100)
    history = [
        {"role": "system", "content": "应被忽略"},
        {"role": "assistant", "content": long_reply},
        {"role": "user", "content": "   "},
        {"role": "user", "content": "有效问题"},
    ]
    msgs = qr.build_rewrite_messages(history, "追问")
    roles = [m["role"] for m in msgs]
    assert roles == ["system", "assistant", "user", "user"], roles
    assert len(msgs[1]["content"]) == qr.MAX_HISTORY_CHARS


def test_build_messages_limits_history_window():
    history = [{"role": "user", "content": f"q{i}"} for i in range(20)]
    msgs = qr.build_rewrite_messages(history, "最新")
    # system + 最近 6 条 + 最新问题
    assert len(msgs) == 1 + qr.MAX_HISTORY_MESSAGES + 1, len(msgs)
    assert msgs[1]["content"] == "q14"


def test_rewrite_uses_model_output():
    fake = FakeChat(output="「混合检索 RRF 融合对延迟的影响」")
    out, changed = qr.rewrite_query("那它对延迟的影响呢？", HISTORY, chat=fake)
    assert out == "混合检索 RRF 融合对延迟的影响", out
    assert changed is True
    assert len(fake.calls) == 1
    assert fake.calls[0]["temperature"] == 0.0
    assert fake.calls[0]["max_tokens"] == 128


def test_rewrite_strips_prefix_and_newlines():
    fake = FakeChat(output="改写结果：混合检索 RRF 延迟影响\n额外解释应当被丢弃")
    out, changed = qr.rewrite_query("那延迟呢", HISTORY, chat=fake)
    assert out == "混合检索 RRF 延迟影响", out
    assert changed is True


def test_rewrite_truncates_long_output():
    fake = FakeChat(output="长" * (qr.MAX_QUERY_CHARS + 50))
    out, _ = qr.rewrite_query("q", HISTORY, chat=fake)
    assert len(out) == qr.MAX_QUERY_CHARS, len(out)


def test_no_history_skips_model():
    fake = FakeChat(output="不该被调用")
    out, changed = qr.rewrite_query("独立问题", [], chat=fake)
    assert out == "独立问题" and changed is False
    assert fake.calls == []


def test_empty_query_skips_model():
    fake = FakeChat(output="x")
    out, changed = qr.rewrite_query("   ", HISTORY, chat=fake)
    assert out == "   " and changed is False
    assert fake.calls == []


def test_model_failure_falls_back():
    fake = FakeChat(raises=RuntimeError("timeout"))
    out, changed = qr.rewrite_query("那延迟呢", HISTORY, chat=fake)
    assert out == "那延迟呢" and changed is False
    assert len(fake.calls) == 1


def test_identical_output_not_counted_as_change():
    fake = FakeChat(output="  那延迟呢  ")
    out, changed = qr.rewrite_query("那延迟呢", HISTORY, chat=fake)
    assert out == "那延迟呢" and changed is False


def test_empty_output_falls_back():
    fake = FakeChat(output="   \n  ")
    out, changed = qr.rewrite_query("那延迟呢", HISTORY, chat=fake)
    assert out == "那延迟呢" and changed is False


def test_default_chat_disables_thinking():
    """默认调用优先关闭思考以压延迟；成功后不再重复探测。"""
    import src.llm as llm_pkg

    calls = []

    class FakeClient:
        def chat(self, messages, **kwargs):
            calls.append(kwargs)
            return "改写后的语句"

    old_client, old_flag = llm_pkg.llm_client, qr._no_thinking_supported
    llm_pkg.llm_client = FakeClient()
    qr._no_thinking_supported = True
    try:
        out, changed = qr.rewrite_query("那延迟呢", HISTORY)
    finally:
        llm_pkg.llm_client, qr._no_thinking_supported = old_client, old_flag

    assert out == "改写后的语句" and changed is True
    assert calls[0].get("extra_body") == qr.NO_THINKING, calls[0]
    assert calls[0]["max_tokens"] == 128


def test_default_chat_falls_back_when_extra_body_rejected():
    """厂商不支持 enable_thinking 时回退普通调用，并记住不再探测。"""
    import src.llm as llm_pkg

    calls = []

    class FakeClient:
        def chat(self, messages, **kwargs):
            calls.append(kwargs)
            if "extra_body" in kwargs:
                raise TypeError("unexpected keyword argument 'extra_body'")
            return "回退后的语句"

    old_client, old_flag = llm_pkg.llm_client, qr._no_thinking_supported
    llm_pkg.llm_client = FakeClient()
    qr._no_thinking_supported = True
    try:
        out, changed = qr.rewrite_query("那延迟呢", HISTORY)
        flag_after = qr._no_thinking_supported
        qr.rewrite_query("那延迟呢", HISTORY)  # 第二次不应再带 extra_body
    finally:
        llm_pkg.llm_client, qr._no_thinking_supported = old_client, old_flag

    assert out == "回退后的语句" and changed is True
    assert flag_after is False, "应记住厂商不支持关闭思考"
    assert len(calls) == 3, calls
    assert "extra_body" in calls[0] and "extra_body" not in calls[1]
    assert "extra_body" not in calls[2]


if __name__ == "__main__":
    print("== 多轮检索 query 改写测试 ==")
    results = [
        case("build_rewrite_messages：system + 历史 + 最新问题", test_build_messages),
        case("build_rewrite_messages：过滤无效角色/空内容并截断长历史", test_build_messages_filters_invalid_and_truncates),
        case("build_rewrite_messages：只取最近 N 条历史", test_build_messages_limits_history_window),
        case("rewrite_query：采用模型输出并清理引号", test_rewrite_uses_model_output),
        case("rewrite_query：去掉「改写结果：」前缀与多余换行", test_rewrite_strips_prefix_and_newlines),
        case("rewrite_query：超长输出截断", test_rewrite_truncates_long_output),
        case("rewrite_query：无历史不调用模型", test_no_history_skips_model),
        case("rewrite_query：空问题不调用模型", test_empty_query_skips_model),
        case("rewrite_query：模型异常回退原问题", test_model_failure_falls_back),
        case("rewrite_query：原样返回不算改动", test_identical_output_not_counted_as_change),
        case("rewrite_query：空输出回退原问题", test_empty_output_falls_back),
        case("默认调用：关闭思考（enable_thinking=False）", test_default_chat_disables_thinking),
        case("默认调用：厂商拒绝 extra_body 时回退且不再探测", test_default_chat_falls_back_when_extra_body_rejected),
    ]
    passed = sum(results)
    print(f"\n{passed}/{len(results)} 通过")
    sys.exit(0 if passed == len(results) else 1)