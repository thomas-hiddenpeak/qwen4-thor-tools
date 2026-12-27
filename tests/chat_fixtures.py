"""Synthetic wire helpers extracted from the engine's Chat contract tests."""
from copy import deepcopy
import io
import json

from tools.examples import chat_client as client


USAGE = dict(prompt_tokens=10, completion_tokens=4, total_tokens=14,
             prompt_tokens_details=dict(cached_tokens=3))
CALL = dict(id="call-0", type="function", function=dict(
    name="lookup", arguments='{"key":"audit"}'))
MESSAGE = dict(role="assistant", content=None, reasoning_content="思考\n",
               tool_calls=[CALL])


def frame(event):
    return b"data: " + json.dumps(event, ensure_ascii=False).encode() + b"\r\n\r\n"


def chunk(delta, finish=None, identifier="request-1"):
    return dict(id=identifier, model="qwen3.8-flash-next",
        object="chat.completion.chunk", choices=[dict(index=0, delta=delta,
                                                      finish_reason=finish)])


def stream(deltas=(), *, finish="tool_calls", identifier="request-1"):
    events = [chunk({"role": "assistant", "content": ""}, identifier=identifier)]
    events.extend(chunk(d, identifier=identifier) for d in deltas)
    events.append(chunk({}, finish, identifier))
    events.append(dict(id=identifier, model="qwen3.8-flash-next",
        object="chat.completion.chunk", choices=[], usage=deepcopy(USAGE)))
    return b"".join(frame(e) for e in events) + b"data: [DONE]\r\n\r\n"


def tool_deltas():
    return [{"reasoning_content": "思考\n"},
            {"tool_calls": [dict(index=0, **deepcopy(CALL))]}]


def whole(message=MESSAGE, finish="tool_calls", identifier="request-1"):
    return dict(id=identifier, model="qwen3.8-flash-next",
        object="chat.completion", choices=[dict(index=0,
        message=deepcopy(message), finish_reason=finish)], usage=deepcopy(USAGE))


def completion(message=MESSAGE, finish="tool_calls", identifier="request-1"):
    return client.read_json(io.BytesIO(json.dumps(
        whole(message, finish, identifier), ensure_ascii=False).encode()))


def capabilities():
    return dict(object="q4t.capabilities", schema_version=1,
        model="qwen3.8-flash-next", protocol_source_sha256="a" * 64,
        chat=dict(messages=True, reasoning_content=True, tool_calls=True,
                  stream=True, stream_include_usage=True),
        tools=dict(type="function", execution="client", tool_choice=["auto"],
                   parallel_tool_calls=[True]),
        template=dict(id="qwen4_exp-native-v1", reference_sha256="b" * 64,
                      renderer_source_sha256="c" * 64,
                      tool_history_source_sha256="d" * 64,
                      fixture_sha256="e" * 64))
