"""Prepare or send a five-request agent/cache example; preparation is CPU only.

Use a fresh private directory and a trusted local tokenizer. Only the run
action contacts a server. Keep incomplete operations for reconciliation.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import secrets
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.examples.chat_client import ChatClient, RemoteError, require


MODEL = "qwen3.8-flash-next"
ASSISTANT = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
OUTPUT_TOKENS = 512
REQUEST_MS = 1_200_000
CAPACITIES = [208896, 65536, 65536, 65536]


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def tokenizer(model_dir):
    if not model_dir.is_dir():
        raise ValueError("Provide an existing local tokenizer directory")
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)


def ids(tok, text):
    return tok.encode(text, add_special_tokens=False)


def user_turn(text):
    return "<|im_end|>\n<|im_start|>user\n" + text + "<|im_end|>\n" + ASSISTANT


def pad_to(tok, front, tail, target):
    # Demo material only. Real integration supplies its own canonical history.
    line = "Archived project note: preserve API behavior and review changes.\n"
    low, high = 0, target // max(1, len(ids(tok, line))) + 32
    while len(ids(tok, front + line * high + tail)) < target:
        if high >= 2 * target:
            raise ValueError("Tokenizer cannot reach the requested length")
        high *= 2
    while low < high:
        mid = (low + high) // 2
        if len(ids(tok, front + line * mid + tail)) < target:
            low = mid + 1
        else:
            high = mid
    return front + line * low + tail


def check_rows(rows, boundary):
    require(type(boundary) is int and boundary in (8192, 32768),
            "Use an 8192 or 32768 token boundary")
    require(len(rows) == len(CAPACITIES) and all(
        boundary <= len(row) <= cap - OUTPUT_TOKENS
        for row, cap in zip(rows, CAPACITIES)), "Invalid agent input size")
    # Only the main request writes a seed. It needs an uncached suffix.
    require(len(rows[0]) > boundary, "Cache seed needs an uncached token")
    require(all(row[:boundary] == rows[0][:boundary] for row in rows),
            "Shared text did not produce the required exact token prefix")


def prepare(directory, model_dir, boundary):
    if directory.exists():
        raise ValueError("Use a new directory; existing client state is preserved")
    tok = tokenizer(model_dir)
    system = ("<|im_start|>system\nYou are a software engineering assistant. "
              "The coordinator runs tools and supplies their results.\n"
              "<|im_end|>\n<|im_start|>user\nShared project context:\n"
              "Available coordinator operations: read_file(path), "
              "review_patch(diff), run_tests(target).\n")
    common = pad_to(tok, system, "\nEnd shared project context.\n", boundary + 64)
    tasks = [
        "Main agent: outline a plan to implement a bounded LRU cache.",
        "Child 1: propose the LRU cache API and invariants.",
        "Child 2: review cache concurrency and cancellation behavior.",
        "Child 3: propose cache boundary and recovery tests.",
    ]
    prompts = []
    for i, target in enumerate([98304, max(33792, boundary + 1024), 49152, 60000]):
        tail = "\n" + tasks[i] + " Keep the reply concise.<|im_end|>\n" + ASSISTANT
        prompts.append(pad_to(tok, common + f"Private history for agent {i}:\n",
                              tail, target))
    token_rows = [ids(tok, text) for text in prompts]
    check_rows(token_rows, boundary)
    directory.mkdir(parents=True, mode=0o700)
    agents = []
    for i, (prompt, row) in enumerate(zip(prompts, token_rows)):
        filename = f"agent-{i}.prompt.txt"
        (directory / filename).write_text(prompt)
        agents.append(dict(session_id=secrets.token_hex(32), prompt=filename,
                           prompt_sha256=digest(prompt), input_tokens=len(row),
                           token_ids_sha256=digest(json.dumps(row)),
                           capacity=CAPACITIES[i]))
    state = dict(model_dir=str(model_dir.resolve()), boundary=boundary,
                 prefix_cache_scope=secrets.token_hex(32), agents=agents)
    save(directory / "state.json", state)
    print("Prepared input token counts:", [a["input_tokens"] for a in agents])
    print("No HTTP sent. Client state:", directory / "state.json")


def chat(base_url, directory, label, prompt, session_id, scope, boundary=0):
    body = dict(model=MODEL, prompt=prompt, max_tokens=OUTPUT_TOKENS,
                stream=True, stream_options=dict(include_usage=True),
                temperature=0, top_p=1, n=1,
                session_id=session_id, prefix_cache_scope=scope,
                prefix_cache_write_tokens=boundary,
                request_id="agent-" + secrets.token_hex(16),
                cancel_token=secrets.token_hex(32), request_timeout_ms=REQUEST_MS)
    save(directory / f"{label}.request.json", body)
    try:
        result = ChatClient(base_url).complete(body)
    except RemoteError as error:
        save(directory / f"{label}.error.json",
             dict(status=error.status, body=error.body))
        raise RuntimeError(f"Remote failure, inspect {label}.error.json") from None
    require(result.finish_reason in ("stop", "length") and
            isinstance(result.message.get("content"), str),
            "Incomplete agent turn")
    result = dict(text=result.message["content"], usage=result.usage,
                  finish_reason=result.finish_reason)
    save(directory / f"{label}.response.json", result)
    cached = result["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0)
    print(f"{label}: cached_tokens={cached}, finish={result['finish_reason']}", flush=True)
    return result


def run(directory, base_url):
    state = json.loads((directory / "state.json").read_text())
    agents, scope, boundary = state["agents"], state["prefix_cache_scope"], state["boundary"]
    sessions = [a["session_id"] for a in agents]
    require(all(isinstance(v, str) and len(v) == 64 and
                all(c in "0123456789abcdef" for c in v) for v in [scope, *sessions]),
            "Invalid group or session identity")
    require(len(sessions) == 4 and len(set(sessions)) == 4,
            "Four separate agent sessions required")
    prompts = []
    for i, agent in enumerate(agents):
        name = f"agent-{i}.prompt.txt"
        require(agent["prompt"] == name and agent["capacity"] == CAPACITIES[i],
                "Agent prompt or slot changed")
        prompts.append((directory / name).read_bytes().decode("utf-8"))
    for agent, prompt in zip(agents, prompts):
        if digest(prompt) != agent["prompt_sha256"]:
            raise ValueError("Prompt changed after preparation; prepare a new group")
    tok = tokenizer(Path(state["model_dir"]))
    rows = [ids(tok, prompt) for prompt in prompts]
    check_rows(rows, boundary)
    require(all(len(row) == agent["input_tokens"] and
                digest(json.dumps(row)) == agent["token_ids_sha256"]
                for row, agent in zip(rows, agents)), "Tokenizer output changed")
    # Do not silently replay partially completed requests after an error.
    with (directory / "run-started.json").open("x") as marker:
        json.dump(dict(base_url=base_url, planned_requests=5), marker)
    source = chat(base_url, directory, "main-seed", prompts[0],
                  agents[0]["session_id"], scope, boundary)
    # Source HTTP has ended. Main holds no execution slot while waiting.
    def child(i):
        return chat(base_url, directory, f"child-{i}", prompts[i],
                    agents[i]["session_id"], scope)
    with ThreadPoolExecutor(max_workers=3) as pool:
        children = list(pool.map(child, [1, 2, 3]))
    reports = "\n\n".join(f"Child {i}:\n{r['text']}"
                             for i, r in enumerate(children, 1))
    resumed_prompt = prompts[0] + source["text"] + user_turn(
        "Coordinator tool/subagent results:\n" + reports +
        "\nCombine these results into the final implementation plan.")
    if len(ids(tok, resumed_prompt)) + OUTPUT_TOKENS > CAPACITIES[0]:
        raise ValueError("Main continuation exceeds long-slot capacity")
    resumed = chat(base_url, directory, "main-resumed", resumed_prompt,
                   agents[0]["session_id"], scope)
    save(directory / "completed.json", dict(
        requests=5, main_history=resumed_prompt + resumed["text"],
        child_histories=[p + r["text"] for p, r in zip(prompts[1:], children)]))
    print("Completed. Keep each original prompt and full response text for the next turn.")


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    prep = actions.add_parser("prepare")
    prep.add_argument("--directory", type=Path, required=True)
    prep.add_argument("--model-dir", type=Path, required=True)
    prep.add_argument("--boundary", type=int, choices=[8192, 32768], default=8192)
    send = actions.add_parser("run")
    send.add_argument("--directory", type=Path, required=True)
    send.add_argument("--base-url", required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.directory, args.model_dir, args.boundary)
    else:
        run(args.directory, args.base_url)


if __name__ == "__main__":
    main()
