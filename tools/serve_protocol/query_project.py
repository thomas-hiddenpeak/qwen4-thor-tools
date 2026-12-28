"""Query approved local records using the Node SDK and the Python Chat journal.

This command contacts the specified service. It never starts a model or
retries a tool call. Use tools/examples/tool_recovery.py for stopped runs.
"""
import argparse
from pathlib import Path
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.examples.project_query import run
from tools.serve_protocol.js_client import JsSdkClient, SDK_VERSIONS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--sdk-directory", type=Path, required=True)
    parser.add_argument("--sdk-version", choices=SDK_VERSIONS, default="7.47.0")
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--protocol-sha256")
    parser.add_argument("--max-rounds", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--no-stream", action="store_true")
    args = parser.parse_args()
    client = JsSdkClient(args.base_url, args.sdk_directory,
                         sdk_version=args.sdk_version,
                         protocol_sha256=args.protocol_sha256)
    print(run(args.directory, client.base_url, args.question, client=client,
              stream=not args.no_stream, max_rounds=args.max_rounds,
              max_tokens=args.max_tokens))


if __name__ == "__main__":
    main()
