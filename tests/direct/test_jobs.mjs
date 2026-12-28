import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {readFileSync} from 'node:fs';
import {test} from 'node:test';
import {indexBatchResults} from '../../tools/serve_responses/batch_results.mjs';
import {iterEvalPages, recoverEvalWrite} from '../../tools/serve_responses/eval_client.mjs';

const data = JSON.parse(readFileSync(new URL('../fixtures/jobs.json', import.meta.url)));
const jsonl = value => Buffer.from(JSON.stringify(value) + '\n');
const sha = value => createHash('sha256').update(value).digest('hex');

test('a changed input, substitution or truncated final line cannot publish an index', async () => {
  const batch = {...data.batch, ...data.request};
  const input = jsonl(data.input), output = jsonl(data.row);
  const file = {id:batch.output_file_id, status:'processed', object:'file', purpose:'batch_output',
    filename:batch.id + '_output.jsonl', created_at:103, expires_at:2592103, bytes:output.length};
  function read(inputBytes = input, chunks = output) {
    return indexBatchResults(batch, {request:data.request, batchId:batch.id, inputBytes,
      inputSha256:sha(input), files:[{file, chunks:[chunks.subarray(0, 7), chunks.subarray(7)],
        sha256:sha(output)}]});
  }
  const [ref] = await read();
  assert.equal(ref.custom_id, 'example');
  assert.equal(ref.sha256, sha(output));
  await assert.rejects(read(Buffer.from(input.toString().replace('blue', 'pink'))), TypeError);
  await assert.rejects(read(input, Buffer.from(output.toString().replace('[1]', '[2]'))), TypeError);
  await assert.rejects(read(input, output.subarray(0, -1)), TypeError);
});

test('Evals lookup uses a marker once and checks the returned identity', async () => {
  const original = {name:'Example'}, options = {key:'unit', capabilities:data.capabilities};
  const sent = [];
  let id = data.eval.id;
  const client = {post(path, request) {
    sent.push(path);
    assert.deepEqual(request.body, {...original, q4t_replay_only:true});
    assert.equal(request.headers['Idempotency-Key'], 'unit');
    assert.equal(request.maxRetries, 0);
    assert.equal(request.fetchOptions.redirect, 'error');
    return {asResponse:async () => Response.json({...data.eval, id})};
  }};
  await assert.rejects(recoverEvalWrite(client, '/v1/evals', original, options), TypeError);
  const current = await recoverEvalWrite(client, '/v1/evals/eval_sample', original, options);
  assert.deepEqual(current, data.eval);
  id = 'eval_other';
  await assert.rejects(recoverEvalWrite(client, '/v1/evals/eval_sample', original, options), /id/);
  assert.deepEqual(original, {name:'Example'});
  assert.deepEqual(sent, ['/evals/eval_sample', '/evals/eval_sample']);
});

test('a repeated Evals cursor does not trigger another page request', async () => {
  const seen = [];
  const list = after => {
    seen.push(after);
    return {asResponse:async () => Response.json({object:'list', data:[data.eval],
      first_id:data.eval.id, last_id:data.eval.id, has_more:true})};
  };
  const iterator = iterEvalPages('eval', list);
  assert.deepEqual((await iterator.next()).value.data, [data.eval]);
  await assert.rejects(iterator.next(), /last_id|id/);
  assert.equal(seen.length, 2);
  assert.equal(seen[1], data.eval.id);
});
