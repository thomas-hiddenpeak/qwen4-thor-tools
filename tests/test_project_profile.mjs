import assert from 'node:assert/strict';
import {test} from 'node:test';
import {CUSTOM_VALIDATORS, VALIDATORS, parseCustomRead} from '../tools/examples/js/project_profile.mjs';

test('check the shape and limits of project reads and searches', () => {
  const read = {path:'docs/sample.md', start_line:1, line_count:80};
  VALIDATORS.read_project_record(read);
  for (const changes of [{start_line:0}, {line_count:81}, {line_count:true}, {extra:'x'}]) {
    assert.throws(() => VALIDATORS.read_project_record({...read, ...changes}));
  }
  VALIDATORS.search_project_docs({query:'版本'});
  for (const query of ['\u3000', 'first\nsecond', 'a'.repeat(129)]) {
    assert.throws(() => VALIDATORS.search_project_docs({query}));
  }
});

test('parse bounded custom reads without executing them', () => {
  const valid = 'READ docs/sample.md 1 16';
  assert.deepEqual(parseCustomRead(valid), {path:'docs/sample.md', start_line:1, line_count:16});
  assert.equal(Object.keys(CUSTOM_VALIDATORS).length, 3);
  for (const check of Object.values(CUSTOM_VALIDATORS)) {
    check(valid);
    for (const invalid of ['READ docs/sample.md 1 81', 'READ /sample.md 1 8', valid+'\n', valid+' extra']) {
      assert.throws(() => check(invalid));
    }
  }
});
