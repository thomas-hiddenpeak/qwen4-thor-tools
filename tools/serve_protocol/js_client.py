"""Single-attempt Node SDK transport for the bounded project query executor."""
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import re
import subprocess
import threading

from tools.examples.chat_client import (
    ChatClient, dump_json, load_json, prepare_tool_calls,
    request_credentials, request_timeout_ms, require, same_json_value,
    stream_requires_usage, read_capabilities,
)
from tools.examples.project_records import CUSTOM_VALIDATORS, VALIDATORS
from tools.examples.tool_recovery import _checked_reply


SDK_VERSIONS = ("6.34.0", "7.47.0")
BRIDGE_RESPONSE_LIMIT = 8 * 1024 * 1024
BRIDGE = Path(__file__).resolve().with_name("run_sdk.mjs")


class JsSdkError(RuntimeError):
    def __init__(self, message, **details):
        self.details = dict(details, automatic_retry=False)
        super().__init__(message)


class JsSdkClient:
    """Pass this project-specific client to tools.examples.project_query.run."""

    def __init__(self, base_url, sdk_directory, *, sdk_version="7.47.0",
                 protocol_sha256=None, timeout=180, api_key=None,
                 ca_file=None, connect_host=None):
        require(sdk_version in SDK_VERSIONS, "unsupported Node SDK version")
        require(protocol_sha256 is None or isinstance(protocol_sha256, str)
                and re.fullmatch("[0-9a-f]{64}", protocol_sha256), "invalid protocol digest")
        # Apply the same endpoint, credential and deadline checks before the
        # executor records the destination. Only Node sends a request.
        local = ChatClient(base_url, api_key=api_key, ca_file=ca_file,
                           connect_host=connect_host, timeout=timeout)
        require(timeout is not None and int(timeout * 1000) > 0, "invalid timeout")
        self.base_url = local.base
        self.timeout = timeout
        self.sdk_version = sdk_version
        self.protocol_sha256 = protocol_sha256
        self._options = dict(sdk_directory=str(Path(sdk_directory).resolve(strict=True)),
                             api_key=api_key, ca_file=str(Path(ca_file).resolve(strict=True))
                             if ca_file is not None else None, connect_host=connect_host)

    def _call(self, action, model, request=None, sink=None):
        command = dict(self._options, action=action, model=model, request=request,
                       sdk_version=self.sdk_version, base_url=self.base_url,
                       timeout_ms=int(self.timeout * 1000), protocol_sha256=self.protocol_sha256)
        encoded = dump_json(command).encode()
        # Keep credentials off argv and avoid implicit SDK account defaults.
        env = {k: v for k, v in os.environ.items() if not k.startswith("OPENAI_")
               and k not in ("NODE_OPTIONS", "NODE_PATH", "LD_PRELOAD", "Q4T_WIRE_FD")}
        read_fd, write_fd = os.pipe()
        env["Q4T_WIRE_FD"] = str(write_fd)
        try:
            process = subprocess.Popen(
                ["node", str(BRIDGE)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, env=env, cwd=BRIDGE.parent, pass_fds=(write_fd,))
        except BaseException:
            os.close(read_fd)
            raise
        finally:
            os.close(write_fd)

        raw, errors = bytearray(), []

        def capture():
            try:
                with os.fdopen(read_fd, "rb", buffering=0) as stream:
                    while chunk := stream.read(65536):
                        require(len(raw) + len(chunk) <= BRIDGE_RESPONSE_LIMIT, "wire budget")
                        raw.extend(chunk)
                        if sink:
                            sink(chunk)
            except BaseException as error:
                errors.append(error)
                if process.poll() is None:
                    process.terminate()

        reader = threading.Thread(target=capture, name="q4t-js-wire", daemon=True)
        reader.start()
        try:
            output, _ = process.communicate(encoded, timeout=self.timeout + 15)
        finally:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=10)
            reader.join(timeout=10)
        require(not reader.is_alive(), "capture pipe did not close")
        if errors:
            raise errors[0]
        if not output:
            raise JsSdkError("Node bridge stopped. Check the SDK path, version and runtime.",
                             returncode=process.returncode, captured_bytes=len(raw))
        require(len(output) <= 16 * 1024 * 1024, "bridge output limit")
        payload = load_json(output, exact_numbers=True)
        require(payload["sdk_version"] == self.sdk_version, "SDK bridge version drift")
        require(payload["wire_sha256"] == sha256(raw).hexdigest(), "bridge wire mismatch")
        if payload["ok"] is not True:
            raise JsSdkError("Node SDK request failed", status=payload.get("status"),
                             code=payload.get("code"), captured_bytes=len(raw))
        require(process.returncode == 0, "unexpected Node exit")
        return payload, bytes(raw)

    def capabilities(self, *, model="qwen3.8-flash-next"):
        report, wire = self._call("capabilities", model)
        # The reserialized object loses whitespace and integral float spellings.
        caps = read_capabilities(BytesIO(wire), model, protocol_sha256=self.protocol_sha256)
        require(same_json_value(caps, report["result"]), "JS/Python capability disagreement")
        return caps

    def complete(self, request, *, sink=None):
        # A caller's capture sink can modify the original request mid-read.
        frozen = deepcopy(request)
        request_credentials(frozen, required=True)
        if "request_timeout_ms" in frozen:
            request_timeout_ms(frozen["request_timeout_ms"])
        usage = stream_requires_usage(frozen)
        report, wire = self._call("chat", frozen["model"], frozen, sink)
        # Parse the actual captured bytes using the same checks as the offline
        # journal inspector. Verify both plans before executing any member.
        completion = _checked_reply(frozen, wire, usage, False)
        expected = []
        if completion.finish_reason in ("tool_calls", "function_call"):
            expected = [asdict(p) for p in prepare_tool_calls(
                completion, VALIDATORS, custom_validators=CUSTOM_VALIDATORS)]
        require(same_json_value(report["planned"], expected), "JS/Python tool plan disagreement")
        return completion
