"""Process-wide backbone shim for a LangChain-based agent (Earth-Agent) on the shared backbone.

Three changes, applied by importing this module before any `from langchain_openai import ChatOpenAI`;
no file of the agent is edited:
1. `temperature` is dropped (the backbone endpoint answers 400 on any explicit value; Earth-Agent
   sets 0.1);
2. `use_responses_api=True` (binding tools on this backbone is refused on /v1/chat/completions);
3. all-text response content is flattened back to a string; lists containing function_call blocks
   are left intact so tool-call/tool-result pairing survives.
Set CODEXGEN_BACKBONE_SHIM=0 to disable.
"""
import logging as _logging
import os as _os

_DROP = ("temperature",)
_PASSTHROUGH = {"text", "reasoning"}
_log = _logging.getLogger(__name__)


def _flatten(message):
    content = getattr(message, "content", None)
    if not isinstance(content, list) or not content:
        return message
    if not all(isinstance(b, dict) and b.get("type") in _PASSTHROUGH for b in content):
        return message
    try:
        message.additional_kwargs["_responses_content_blocks"] = content
    except Exception:                                    # noqa: BLE001
        pass
    message.content = "".join(b.get("text", "") for b in content if b.get("type") == "text")
    return message


def install() -> None:
    if _os.environ.get("CODEXGEN_BACKBONE_SHIM", "1") == "0":
        return
    import langchain_openai as lco
    if getattr(lco.ChatOpenAI, "_codexgen_shimmed", False):
        return
    Base = lco.ChatOpenAI

    class ShimmedChatOpenAI(Base):                       # type: ignore[misc,valid-type]
        _codexgen_shimmed = True

        def __init__(self, **kwargs):
            dropped = {k: kwargs.pop(k) for k in _DROP if k in kwargs}
            if dropped:
                _log.info("backbone shim: dropped %s for model %r", dropped, kwargs.get("model"))
            kwargs.setdefault("use_responses_api", True)
            super().__init__(**kwargs)

        @staticmethod
        def _flat(result):
            for gen in getattr(result, "generations", []) or []:
                _flatten(getattr(gen, "message", None))
            return result

        def _generate(self, *a, **kw):
            return self._flat(super()._generate(*a, **kw))

        async def _agenerate(self, *a, **kw):
            return self._flat(await super()._agenerate(*a, **kw))

    ShimmedChatOpenAI.__name__ = "ChatOpenAI"
    lco.ChatOpenAI = ShimmedChatOpenAI
    try:
        lco.chat_models.base.ChatOpenAI = ShimmedChatOpenAI
        lco.chat_models.ChatOpenAI = ShimmedChatOpenAI
    except AttributeError:
        pass


install()
