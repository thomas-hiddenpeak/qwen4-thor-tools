"""One bounded image/video request, with discovery and expanded preflight.

The optional video adapter uses CPU decoding. No automatic retries or tool
execution; JSON/SSE responses are committed only after a complete terminal.
Use explicit media service profile and review its release limitations.
"""
import argparse
from dataclasses import asdict
import json
import os
import stat
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.examples.chat_client import (ChatClient, make_request, require,
                                        load_json, with_json_schema as _with_json_schema)
from tools.examples.vision_input import image_part, sample_video


def read_key(path):
    """Apply the issuing gateway's private-file checks to the open descriptor."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as source:
        info = os.fstat(source.fileno())
        require(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid()
                and info.st_mode & 0o077 == 0,
                "Private regular API key file owned by this user required")
        raw = source.read(4097)
    require(len(raw) <= 4096, "API key file exceeds 4096 bytes")
    try:
        return raw.decode("utf-8").strip()
    except UnicodeError:
        raise ValueError("Invalid API key encoding") from None


def with_json_schema(body, schema):
    """Compatibility entrypoint; shared text/media/final-answer contract."""
    return _with_json_schema(body, schema, name='visual_answer')


def build_request(question, images=(), video=None, frames=8, stream=True,
                  schema=None, *, max_tokens=256):
    require(isinstance(question, str) and question.strip(), "nonempty question required")
    require(1 <= len(images) + int(video is not None) <= 8,
            "one to eight media items required")
    parts = [image_part(p) for p in images]
    if video is not None:
        parts.append(sample_video(video, frames=frames, backend="cpu"))
    parts.append(dict(type="text", text=question))
    body = make_request([dict(role="user", content=parts)], [], stream=stream,
                        thinking=False, max_tokens=max_tokens, timeout_ms=120000)
    return with_json_schema(body, schema) if schema is not None else body


def query(client, body):
    caps = client.capabilities(model=body["model"])
    runtime = caps.get("runtime", {})
    require(runtime.get("media_enabled") is True, "media-enabled service required")
    pre = client.preflight(body, protocol_sha256=caps["protocol_source_sha256"])
    require(pre.get("media", {}).get("token_ids") == "expanded_for_inference",
            "expanded media preflight required")
    result = client.complete(body)
    require(result.usage and result.usage["prompt_tokens"] == pre["prompt_tokens"],
            "input token accounting mismatch")
    require(result.finish_reason == "stop" and not result.message.get("tool_calls"),
            "visual answer is incomplete, no automatic retry")
    return dict(completion=asdict(result), preflight=pre, automatic_retry=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-url", default="http://127.0.0.1:8080")
    p.add_argument("--image", type=Path, action="append", default=[])
    p.add_argument("--video", type=Path)
    p.add_argument("--frames", type=int, default=8)
    p.add_argument("--question", required=True)
    p.add_argument("--no-stream", action="store_true")
    p.add_argument("--max-tokens", type=int, default=256,
                   help="positive output token budget, default 256")
    p.add_argument("--schema-file", type=Path,
                   help="optional object schema, also included in the prompt")
    p.add_argument("--ca-file", type=Path)
    p.add_argument("--api-key-file", type=Path)
    args = p.parse_args()
    key = read_key(args.api_key_file) if args.api_key_file else None
    client = ChatClient(args.base_url, api_key=key,
                        ca_file=str(args.ca_file) if args.ca_file else None)
    schema = None
    if args.schema_file:
        with args.schema_file.open("rb") as source:
            raw = source.read(2 * 1024 * 1024 + 1)
        require(len(raw) <= 2 * 1024 * 1024, "schema file exceeds 2 MiB")
        schema = load_json(raw.decode("utf-8"), exact_numbers=True)
    body = build_request(args.question, args.image, args.video, args.frames,
                         not args.no_stream, schema, max_tokens=args.max_tokens)
    print(json.dumps(query(client, body), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
