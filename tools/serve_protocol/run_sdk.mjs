// One SDK request per process. Only the Python journal owner runs tools.
import { createHash } from 'node:crypto';
import { writeSync } from 'node:fs';
import { ChatClient, parseJson, prepareToolCalls, requireValue } from '../examples/js/chat_client.mjs';
import { VALIDATORS, CUSTOM_VALIDATORS } from '../examples/js/project_profile.mjs';
import { loadSdk } from './sdk.mjs';

const chunks = [];
let bytes = 0;
for await (const chunk of process.stdin) {
  bytes += chunk.length;
  requireValue(bytes <= 16 * 1024 * 1024, 'bridge input limit');
  chunks.push(chunk);
}
const input = parseJson(new TextDecoder('utf-8', { fatal: true }).decode(Buffer.concat(chunks)),
  { exactNumbers: true });
const { OpenAI, version } = loadSdk(input.sdk_directory, input.sdk_version);
const client = new ChatClient(OpenAI, { baseURL: input.base_url, model: input.model,
  protocolSha256: input.protocol_sha256 ?? undefined, timeoutMs: input.timeout_ms,
  apiKey: input.api_key ?? undefined, caFile: input.ca_file ?? undefined,
  connectHost: input.connect_host ?? undefined });
const fd = Number(process.env.Q4T_WIRE_FD);
requireValue(Number.isSafeInteger(fd) && fd >= 3, 'invalid capture descriptor');

const digest = createHash('sha256');
const options = { sink(chunk) {
  for (let offset = 0; offset < chunk.length;) {
    const count = writeSync(fd, chunk, offset, chunk.length - offset);
    requireValue(count > 0, 'capture write failed');
    offset += count;
  }
  digest.update(chunk);
} };
let report;
try {
  if (input.action === 'capabilities') {
    const result = await client.capabilities(options);
    report = { ok: true, result };
  } else if (input.action === 'chat') {
    const result = await client.chat(input.request, options);
    const planned = ['tool_calls', 'function_call'].includes(result.finish_reason)
      ? prepareToolCalls(result, VALIDATORS, CUSTOM_VALIDATORS) : [];
    report = { ok: true, planned };
  } else {
    throw new Error('unknown SDK bridge action');
  }
} catch (error) {
  // Keep the server body on the private wire, never in the exception text.
  report = { ok: false, status: error.status, code: error.code ?? error.remote?.code };
  process.exitCode = 1;
}
process.stdout.write(JSON.stringify({ ...report, sdk_version: version,
  wire_sha256: digest.digest('hex') }) + '\n');
