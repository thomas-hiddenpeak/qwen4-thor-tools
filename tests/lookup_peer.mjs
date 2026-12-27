// Use the extracted Node client and real stdio peer. No SDK or network.
import assert from 'node:assert/strict';
import {existsSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';

const {ResponsesReleaseLookup, ReleaseLookupError} = await import(
  pathToFileURL(resolve('tools/examples/js/response_project_receipt.mjs')));
const capabilities = {responses: {creation_receipt: {
  header:'Idempotency-Key', requires_store:true, lookup_field:'q4t_replay_only',
  lookup_value:true, recovery:'retrieve_original_resource_or_stream',
  missing_receipt:'stored_write_outcome_unknown',
}}};
const options = {tenant:'sample', model:'sample', record:'docs/evidence/sample/issued.json',
                 sha256:'a'.repeat(64)};
for (const beta of [false, true]) {
  const directory = resolve('.q4t-work', 'lost-' + beta);
  const calls = [];
  const client = {
    baseURL:'https://example.invalid/v1', apiKey:'sample',
    buildURL(path) { return this.baseURL + path; },
    responses: {
      create(body, config) {
        assert.equal(config.maxRetries, 0);
        assert.equal(config.fetchOptions.redirect, 'error');
        assert.deepEqual(config.query, beta ? {beta:'true'} : undefined);
        calls.push({body, key:config.headers['Idempotency-Key']});
        return {async asResponse() { throw new Error('lost response'); }};
      },
    },
  };
  const open = tenant => new ResponsesReleaseLookup(directory, client, {...options, beta, tenant});
  await assert.rejects(open('sample').start({capabilities}), /lost response/);
  await assert.rejects(open('other').resume({capabilities}),
    e => e instanceof ReleaseLookupError && e.code === 'lookup_invalid');
  assert.equal(calls.length, 1);
  await assert.rejects(open('sample').resume({capabilities}), /lost response/);
  assert.equal(calls.length, 2);
  assert.ok(calls[0].key);
  assert.equal(Object.hasOwn(calls[0].body, 'q4t_replay_only'), false);
  assert.deepEqual(calls[1], {key:calls[0].key, body:{...calls[0].body, q4t_replay_only:true}});
  assert.equal(existsSync(resolve(directory, 'claim')), false);
}
