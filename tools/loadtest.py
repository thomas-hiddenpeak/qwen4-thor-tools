"""Send bounded, independent Chat requests to a local Qwen4-Thor instance."""
import argparse
import http.client
import json
import time
from concurrent.futures import ThreadPoolExecutor


def one_request(port, prompt, max_tokens, model="qwen3.8-flash-next"):
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
    }).encode()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=1200)
    start = time.monotonic()
    try:
        conn.request("POST", "/v1/chat/completions", body,
                     {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError(f"Chat returned HTTP {response.status}")
        data = response.read(4 * 1024 * 1024 + 1)
        if len(data) > 4 * 1024 * 1024:
            raise ValueError("Chat response exceeds the 4 MiB client limit")
        result = json.loads(data)
        if not isinstance(result, dict) or not isinstance(result.get("usage"), dict):
            raise ValueError("Invalid Chat response")
        count = result["usage"].get("completion_tokens")
        choices = result.get("choices")
        if (type(count) is not int or not 0 <= count <= max_tokens
                or not isinstance(choices, list) or len(choices) != 1
                or not isinstance(choices[0], dict)):
            raise ValueError("Invalid Chat usage or choices")
        choice = choices[0]
        message = choice.get("message")
        if (choice.get("finish_reason") not in ("stop", "length")
                or not isinstance(message, dict) or message.get("role") != "assistant"
                or not isinstance(message.get("content"), str)):
            raise ValueError("Incomplete Chat completion")
        return count, time.monotonic() - start
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", default="qwen3.8-flash-next")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--requests", type=int, default=0, help="0 uses the concurrency value")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or not args.model.strip():
        parser.error("select a valid port and model")
    n = args.requests or args.concurrency
    if not 1 <= n <= 10000 or not 1 <= args.concurrency <= 128 or args.max_tokens <= 0:
        parser.error("expected 1..128 workers, 1..10000 requests and a positive token limit")
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        futures = [executor.submit(one_request, args.port,
                   f"Write a short paragraph about the number {i} and an adventurous robot.",
                   args.max_tokens, args.model) for i in range(n)]
        results = [f.result() for f in futures]
    wall = time.monotonic() - start
    total = sum(tokens for tokens, _ in results)
    latency = sum(t for _, t in results) / n
    print(f"concurrency={args.concurrency} requests={n} max_tokens={args.max_tokens}")
    print(f"  total completion tokens : {total}")
    print(f"  wall time               : {wall:.2f}s")
    print(f"  aggregate throughput    : {total / wall:.1f} tok/s")
    print(f"  per-request avg latency : {latency:.2f}s")


if __name__ == "__main__":
    main()
