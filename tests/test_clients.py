"""Offline contracts for the pinned client delivery. No server or SDK imports."""
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import client_handoff as clients


class ClientDeliveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.commit = clients.git(ROOT, 'rev-parse', '--verify', 'HEAD').decode().strip()
        cls.record = json.loads(clients.git(ROOT, 'show', cls.commit + ':clients.json'))

    def test_documented_client_versions(self):
        upstream = 'https://github.com/thomas-hiddenpeak/qwen4-thor'
        source = self.record['engine_source']
        delivery = self.record['engine_delivery']
        receipt = self.record['archives']['reader']['receipt']
        for name in ('README.md', 'README.zh-CN.md'):
            with self.subTest(guide=name):
                guide = (ROOT / name).read_text(encoding='utf-8')
                section = guide.split('\n## Chat ', 1)[1].split('\n## ', 1)[0]
                self.assertIn(f'{upstream}/tree/{source}/tools)', section)
                self.assertIn(f'{upstream}/blob/{delivery}/{Path(receipt).parent}/README.md)', section)
                for archive in self.record['archives'].values():
                    self.assertIn('`' + archive['sha256'][:12] + '`', section)

    def test_exact_archives_and_offline_dispatch(self):
        for profile, count in [('reader', 8), ('followup', 10), ('title', 16), ('lookup', 14)]:
            with self.subTest(profile=profile), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp).resolve()
                package, paths = clients.PACKAGES[profile]
                self.assertEqual(len(set(paths)), count)
                digest = self.record['archives'][profile]['sha256']
                data = clients.archive(ROOT, self.commit, paths)
                self.assertEqual(sha256(data).hexdigest(), digest)
                path = clients.publish(root, data, digest, package)
                self.assertEqual(clients.publish(root, data, digest, package), path)
                report = clients.run(ROOT, profile, check=path)
                self.assertTrue(report['archives_checked'])
                self.assertEqual(report['files'], count)
                other = 'reader' if profile != 'reader' else 'title'
                with self.assertRaisesRegex(ValueError, 'SHA-256'):
                    clients.run(ROOT, other, check=path)
                app = root / 'app'
                # Copy exact allowlisted file bytes, never archive paths or modes.
                with tarfile.open(fileobj=io.BytesIO(data), mode='r:gz') as bundle:
                    for name in paths:
                        target = app / name
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(bundle.extractfile(name).read())
                check = clients.run(ROOT, profile, check_files=app)
                self.assertFalse(check['archives_checked'])
                self.assertEqual(check['expected_archive_sha256'], digest)
                self.check_readers(app, paths)
                if profile == 'lookup':
                    self.check_lookup(app)
                path.write_bytes(data[:-1])
                with self.assertRaisesRegex(ValueError, 'SHA-256'):
                    clients.run(ROOT, profile, check=path)
                with self.assertRaisesRegex(ValueError, 'Refusing to replace'):
                    clients.publish(root, data, digest, package)
                self.assertEqual(path.read_bytes(), data[:-1])

    def check_readers(self, app, paths):
        # Resolve every module from this package, including the follow-up profile
        # which deliberately excludes the Chat helpers.
        clean = {k: v for k, v in os.environ.items() if k not in ('NODE_PATH', 'NODE_OPTIONS')}
        subprocess.run([sys.executable, '-ISB', '-c', PYTHON_READER,
                        *(p for p in paths if p.endswith('.py'))], cwd=app, check=True)
        subprocess.run(['node', '--input-type=module', '-e', NODE_READER,
                        *(p for p in paths if p.endswith('.mjs'))], cwd=app, env=clean, check=True)

    def check_lookup(self, app):
        clean = {k: v for k, v in os.environ.items() if k not in ('NODE_PATH', 'NODE_OPTIONS')}
        subprocess.run([sys.executable, '-ISB', ROOT / 'tests/lookup_receipts.py'],
                       cwd=app, check=True)
        subprocess.run(['node', ROOT / 'tests/lookup_peer.mjs'], cwd=app, env=clean, check=True)

    def test_extracted_file_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            part = root / 'tools'
            part.mkdir()
            entry = part / 'entry.py'
            files = {'tools/entry.py': sha256(b'original').hexdigest()}
            entry.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                clients.verify_files(root, files)
            entry.write_bytes(b'original')
            entry.chmod(0o700)
            with self.assertRaises(ValueError):
                clients.verify_files(root, files)
            entry.chmod(0o600)
            clients.verify_files(root, files)
            copy = root / 'copy'
            entry.rename(copy)
            entry.symlink_to(copy)
            with self.assertRaises(ValueError):
                clients.verify_files(root, files)
            entry.unlink()
            copy.rename(entry)
            part.rename(root / 'other')
            part.symlink_to(root / 'other', target_is_directory=True)
            with self.assertRaises(OSError):
                clients.verify_files(root, files)

    def test_no_redirected_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / 'other').mkdir()
            (root / 'build').symlink_to(root / 'other', target_is_directory=True)
            with self.assertRaisesRegex(ValueError, 'redirected'):
                clients.publish(root, b'payload', sha256(b'payload').hexdigest(), 'package.tar.gz')
            self.assertEqual(list((root / 'other').iterdir()), [])


PYTHON_READER = """
from pathlib import Path
import importlib
import sys
sys.path.insert(0, str(Path.cwd()))
for name in sys.argv[1:]:
    path = Path(name)
    module = importlib.import_module('.'.join(path.with_suffix('').parts))
    assert Path(module.__file__).resolve() == path.resolve()
if 'tools/serve_responses/write_client.py' in sys.argv:
    import json
    from types import SimpleNamespace
    from tools.serve_responses.write_client import read_response_input_page
    row = dict(id='s', type='tool_search_output', execution='server',
               call_id=None, status='completed', tools=[])
    page = dict(object='list', data=[row], first_id='s', last_id='s', has_more=False)
    def get(*args, **kwargs):
        return SimpleNamespace(http_response=SimpleNamespace(status_code=200,
            headers={'content-type':'application/json'}, content=json.dumps(page).encode()))
    client = SimpleNamespace(with_options=lambda **opts: SimpleNamespace(request=lambda: None, get=get))
    assert read_response_input_page(client, 'resp_x', beta=True) == page
    row['execution'] = 'client'
    try:
        read_response_input_page(client, 'resp_x', beta=True)
    except ValueError as exc:
        assert 'history call ID' in str(exc)
    else:
        raise AssertionError('Accepted a client tool search result without an ID')
from tools.serve_responses.stream_client import response_client_calls, ResponseStreamProtocolError
call = dict(type='function_call', id='fc_a', call_id='call_a', name='lookup', arguments='{}', status='completed')
reply = dict(object='response', id='resp_a', status='completed', output=[call])
request = dict(input='Q', tools=[dict(type='function', name='lookup')], prompt_cache_key='project')
assert response_client_calls(dict(reply, prompt_cache_key='project'), request=request) == [call]
image = dict(input_tokens=0, input_tokens_details=dict(text_tokens=0, image_tokens=0),
             output_tokens=0, total_tokens=0)
report = dict(image_gen=image, web_search=dict(num_requests=0))
assert response_client_calls(dict(reply, prompt_cache_key='project', tool_usage=report), request=request) == [call]
for bad in (None, dict(report, web_search=dict(num_requests=-1)), dict(report, image_gen=dict(image, total_tokens=1))):
    try:
        response_client_calls(dict(reply, prompt_cache_key='project', tool_usage=bad), request=request)
    except ResponseStreamProtocolError as error:
        assert 'hosted tool usage' in str(error)
    else:
        raise AssertionError('Released a tool with invalid hosted usage')
from tools.serve_responses.stream_client import read_response_terminal, ResponseStreamCursor
def verify_output_limit():
    auth = dict(scope='archive', key=b'q'*32)
    start = dict(type='response.created', sequence_number=0, response=dict(id='resp_a', max_output_tokens=48))
    cursor = ResponseStreamCursor()
    try:
        read_response_terminal([start], cursor=cursor)
    except ResponseStreamProtocolError as error:
        assert 'before a terminal' in str(error)
    else:
        raise AssertionError('expected a cut')
    token = cursor.checkpoint(**auth)
    assert token.startswith('q4t_rc6.') and len(token) <= 512
    saved = ResponseStreamCursor.from_checkpoint(token, response_id='resp_a', **auth)
    last = dict(type='response.completed', sequence_number=1, response=dict(reply, max_output_tokens=1024))
    try:
        read_response_terminal([last], cursor=saved)
    except ResponseStreamProtocolError as error:
        assert 'accepted output limit' in str(error) and saved.checkpoint(**auth) == token
    else:
        raise AssertionError('released a tool after a budget change')
    last['response']['max_output_tokens'] = 48
    assert read_response_terminal([last], cursor=saved)['output'] == [call]
verify_output_limit()
def verify_poll_receipt():
    from unittest.mock import Mock
    from tools.serve_responses.stream_client import ResponsePending, retrieve_stored_response
    auth = dict(scope='poll',key=b'p'*32)
    client = Mock()
    get = client.with_options.return_value.responses.retrieve
    metadata = {'10':'b','2':'a','\ue000':'last','😀':'first'}
    body = dict(input='private record', background=True, stream=True, store=True,
                temperature=1e-5, metadata=metadata)
    progress = dict(object='response', id='resp_poll', status='queued', background=True,
                    output=[], store=True, temperature=1e-5, metadata=metadata, max_output_tokens=48)
    get.return_value = progress
    try:
        retrieve_stored_response(client, body, response_id='resp_poll')
    except ResponsePending as notice:
        token = notice.checkpoint(**auth)
    else:
        raise AssertionError('expected a pending receipt')
    assert token.startswith('q4t_rp1.')
    assert token.split('.')[2] == '9c45fc3ba134d0e87c91335f9939180ae6e4a96ba42342a81d6add65590f3dce'
    saved = ResponsePending.from_checkpoint(token, response_id='resp_poll', **auth)
    get.return_value = dict(progress, status='completed', max_output_tokens=49)
    try:
        retrieve_stored_response(client, body, response_id='resp_poll', pending=saved)
    except ResponseStreamProtocolError as error:
        assert 'accepted output limit' in str(error)
    else:
        raise AssertionError('changed budget reached the caller')
    assert get.call_count == 2 and saved.checkpoint(**auth) == token
verify_poll_receipt()
initial = ResponseStreamCursor()
invalid_end = dict(type='response.completed', sequence_number=0, response=dict(
    object='response', status='completed', id='resp_wrong', output=[], tool_usage=None))
try:
    read_response_terminal([invalid_end], cursor=initial)
except ResponseStreamProtocolError as error:
    assert 'hosted tool usage' in str(error)
    assert (initial.response_id, initial.sequence_number, initial.terminal) == (None, None, False)
else:
    raise AssertionError('Accepted terminal with invalid hosted usage')
removed = dict(id='rs_old', type='reasoning', action='removed', reason='turn_boundary')
turns = dict(reasoning=dict(context='current_turn'), tools=request['tools'],
             input=[dict(type='reasoning', id='rs_old', summary=[dict(type='summary_text', text='prior')]),
                    dict(role='user', content='next')])
receipt = dict(reply, reasoning=turns['reasoning'], input_transformations=[removed])
assert response_client_calls(receipt, request=turns) == [call]
for bad in (None, [], [dict(removed, id='rs_edited')], [dict(removed, text='extra')], [removed, removed]):
    try:
        response_client_calls(dict(receipt, input_transformations=bad), request=turns)
    except ResponseStreamProtocolError:
        pass
    else:
        raise AssertionError('Released a tool with inconsistent input transformations')
prior = dict(previous_response_id='resp_prior')
try:
    response_client_calls(dict(receipt, **prior), request=dict(turns, input='Q', **prior),
                          tool_history=dict(inherited=dict(prior, items=[])))
except ResponseStreamProtocolError as error:
    assert 'input transformations' in str(error)
else:
    raise AssertionError('An explicitly empty prior turn has no removable ID')
proposal = dict(type='mcp_approval_request', id='ask', server_label='project', name='read', arguments='{}')
decision = dict(type='mcp_approval_response', approval_request_id='ask', approve=True)
approval = dict(turns, input=[turns['input'][0], proposal, decision],
                tools=[dict(type='mcp', server_label='project')], tool_choice='none')
executed = dict(proposal, type='mcp_call', id='m', approval_request_id='ask', status='completed', output='ok')
assert response_client_calls(dict(receipt, output=[executed]), request=approval) == []
window = dict(input='Q', tools=request['tools'], background_options=dict(completion_window='2h'))
assert response_client_calls(dict(reply, background=True), request=dict(window, background=True)) == [call]
try:
    response_client_calls(dict(reply, background=True, service_tier='priority'),
                          request=dict(background_options=window['background_options']))
except ResponseStreamProtocolError:
    pass
else:
    raise AssertionError('Released a tool with an inconsistent tier')
for invalid in (window, dict(window, background=True, stream=True), dict(window, background_options=None)):
    try:
        response_client_calls(reply, request=invalid)
    except ResponseStreamProtocolError:
        pass
    else:
        raise AssertionError('Released a tool with invalid background options')
try:
    response_client_calls(reply, request=request)
except ResponseStreamProtocolError as error:
    assert 'cache key' in str(error)
else:
    raise AssertionError('Released a tool without its requested cache key')
from unittest.mock import Mock
from tools.serve_responses.stream_client import resume_stored_response, ResponseStreamCursor
picture = dict(role='user', content=[dict(type='input_image', file_id='f', detail='auto')])
pair = dict(input=[picture, picture], tools=request['tools'], image={})
enabled = dict(context_compression='enabled')
assert response_client_calls(dict(reply, image=enabled), request=pair) == [call]
for bad in (reply, dict(reply, image=None), dict(reply, image=dict(context_compression='disabled'))):
    try:
        response_client_calls(bad, request=pair)
    except ResponseStreamProtocolError as error:
        assert 'image' in str(error)
    else:
        raise AssertionError('Released a tool despite a conflicting image policy')
partial = dict(input=pair['input'], tools=request['tools'], previous_response_id='prev')
try:
    response_client_calls(dict(reply, previous_response_id='prev'), request=partial)
except ResponseStreamProtocolError as error:
    assert 'image' in str(error)
else:
    raise AssertionError('Two confirmed images require an effective policy')
controls = dict(input='Q', stream=True, stream_options=dict(include_obfuscation=False))
probe = Mock()
probe.with_options.return_value.beta = None
fetch = probe.with_options.return_value.responses.retrieve
fetch.side_effect = TimeoutError
mark = ResponseStreamCursor('resp_a', 1)
try:
    resume_stored_response(probe, controls, cursor=mark, beta=True)
except TimeoutError:
    pass
fetch.assert_called_once_with('resp_a', stream=True, starting_after=1, include_obfuscation=False,
                              extra_query={'beta':'true'})
assert mark.sequence_number == 1 and not mark.terminal
for extra in (dict(seed=False), dict(request_timeout_ms=0), dict(request_id='missing'),
              dict(stream_options=dict(include_usage=True))):
    try:
        response_client_calls(reply, request=dict(controls, tools=request['tools'], **extra))
    except ResponseStreamProtocolError:
        pass
    else:
        raise AssertionError('Released a tool for invalid create controls')
from tools.serve_responses.stream_client import read_response_terminal
speech = dict(controls, tools=request['tools'], q4t_audio=dict(format='pcm16', voice=dict(id='test')))
assert response_client_calls(reply, request=speech) == [call]
for option in (None, dict(format='pcm16', voice=''), dict(format='pcm', voice='test')):
    try:
        response_client_calls(reply, request=dict(speech, q4t_audio=option))
    except ResponseStreamProtocolError as error:
        assert 'speech' in str(error)
    else:
        raise AssertionError('Released a tool for invalid speech settings')
prefix = [dict(type='response.created', response=dict(id='resp_a'), sequence_number=0),
          dict(type='response.audio.delta', delta='AQI=', sequence_number=1)]
for events in ([prefix[0], dict(prefix[1], item_id='foreign')],
               prefix + [dict(type='response.audio.done', delta=None, sequence_number=2)]):
    position, stored = ResponseStreamCursor(), Mock()
    try:
        read_response_terminal(events, request=dict(q4t_audio=speech['q4t_audio']),
                               cursor=position, retrieve_stored=stored)
    except ResponseStreamProtocolError as error:
        assert ('owner' if len(events) == 2 else 'payload on done') in str(error)
        assert not stored.mock_calls and position.sequence_number == 0 and not position.terminal
    else:
        raise AssertionError('Accepted an invalid speech frame')
import hashlib
from base64 import b64decode
answer = dict(type='message', role='assistant', content=[dict(type='output_text', text='ok')])
for data, valid in [('AAQIDAAA', False), ('AAQIDAAAAQIDAAAA', True)]:
    receipt = dict(format='pcm16', sample_rate_hz=24000, channels=1, transcript='ok',
                   data=data, sha256=hashlib.sha256(b64decode(data)).hexdigest())
    result = dict(reply, output=[answer], q4t_audio=receipt)
    frame = dict(type='response.audio.delta', sequence_number=5, delta='AQID')
    position = ResponseStreamCursor(reply['id'], 4)
    try:
        read = read_response_terminal([frame], cursor=position, request=dict(q4t_audio=speech['q4t_audio']),
                                      retrieve_stored=lambda rid: result)
    except ResponseStreamProtocolError:
        assert not valid
    else:
        assert valid and read == result
    assert position.sequence_number == 4 and not position.terminal
from types import SimpleNamespace
tool_only = SimpleNamespace(**reply, model_fields_set=set(reply), model_extra={})
assert response_client_calls(tool_only, request=speech) == [call]
tool_only.model_extra['q4t_audio'] = None
try:
    response_client_calls(tool_only, request=speech)
except ResponseStreamProtocolError as error:
    assert 'speech' in str(error)
else:
    raise AssertionError('Accepted a null receipt in SDK extras')
stored = Mock()
try:
    read_response_terminal(prefix, request=speech, retrieve_stored=stored)
except ResponseStreamProtocolError as error:
    assert 'open answer' in str(error) and not stored.mock_calls
else:
    raise AssertionError('Got speech before the first text delta')
old = dict(type='function_call_output', call_id='old', output=[dict(type='input_image', file_id='f', detail='auto')])
body = dict(input=[old], tools=request['tools'], previous_response_id='prev')
answer = dict(reply, previous_response_id='prev')
assert response_client_calls(answer, request=body) == [call]
old['output'][0]['image_url'] = 'AQ=='
try:
    response_client_calls(answer, request=body)
except ResponseStreamProtocolError:
    pass
else:
    raise AssertionError('Released a tool with two conflicting input sources')
for beta in (False, True):
    cursor = ResponseStreamCursor('resp_a', 2)
    sdk = Mock()
    try:
        resume_stored_response(sdk, dict(body, stream=True), cursor=cursor, beta=beta)
    except ResponseStreamProtocolError as error:
        assert 'Invalid tool result content' in str(error), str(error)
        assert not sdk.mock_calls and cursor.sequence_number == 2 and not cursor.terminal
    else:
        raise AssertionError('Resumed with invalid media')
from tools.serve_responses.stream_client import read_response_terminal
prior = dict(old, id='prior', status='completed')
history = dict(inherited=dict(previous_response_id='prev', items=[prior]))
lookup = dict(body, input='next', stream=True)
try:
    response_client_calls(answer, request=lookup, tool_history=history)
except ResponseStreamProtocolError as error:
    assert 'Invalid tool result content' in str(error)
else:
    raise AssertionError('Dispatched with conflicting retained media')
event = dict(type='response.output_item.done', output_index=0, item=prior, sequence_number=3)
cursor = ResponseStreamCursor('resp_a', 2)
fallback = Mock()
try:
    read_response_terminal([event], cursor=cursor, request=lookup, retrieve_stored=fallback)
except ResponseStreamProtocolError as error:
    assert 'tool result' in str(error)
    assert not fallback.mock_calls and cursor.sequence_number == 2 and not cursor.terminal
else:
    raise AssertionError('Read through an invalid tool event')
prior['output'][0].pop('image_url')
assert response_client_calls(answer, request=lookup, tool_history=history) == [call]
prior.pop('output')
try:
    read_response_terminal([event], cursor=cursor, request=lookup, retrieve_stored=fallback)
except ResponseStreamProtocolError as error:
    assert 'Missing tool result output' in str(error)
    assert not fallback.mock_calls and cursor.sequence_number == 2 and not cursor.terminal
else:
    raise AssertionError('Read through a completed result without output')
"""

NODE_READER = """
import assert from 'node:assert/strict';
import {responseClientCalls, ResponseStreamProtocolError, ResponseStreamCursor, resumeStoredResponse, readResponseTerminal} from './tools/serve_responses/stream_client.mjs';
for (const path of process.argv.slice(1)) await import('./' + path);
if (process.argv.includes('tools/serve_responses/write_client.mjs')) {
  const {readResponseInputPage} = await import('./tools/serve_responses/write_client.mjs');
  const row = {id:'s',type:'tool_search_output',execution:'server',call_id:null,status:'completed',tools:[]};
  const page = {object:'list',data:[row],first_id:'s',last_id:'s',has_more:false};
  const baseURL = 'https://q4t.invalid/v1';
  const client = {withOptions:() => ({baseURL,buildURL:path => baseURL+path,request() {},
    get:() => ({asResponse:async () => Response.json(page)})})};
  assert.deepEqual(await readResponseInputPage(client,'resp_x',{beta:true}),page);
  row.execution = 'client';
  await assert.rejects(readResponseInputPage(client,'resp_x',{beta:true}),/history call ID/);
}
const call = {type:'function_call', id:'fc_a', call_id:'call_a', name:'lookup', arguments:'{}', status:'completed'};
const reply = {object:'response', id:'resp_a', status:'completed', output:[call]};
const request = {input:'Q', tools:[{type:'function',name:'lookup'}], prompt_cache_key:'project'};
assert.deepEqual(responseClientCalls({...reply,prompt_cache_key:'project'}, {request}), [call]);
const imageUsage = {input_tokens:0,input_tokens_details:{text_tokens:0,image_tokens:0},
  output_tokens:0,total_tokens:0};
const report = {image_gen:imageUsage,web_search:{num_requests:0}};
assert.deepEqual(responseClientCalls({...reply,prompt_cache_key:'project',tool_usage:report},{request}),[call]);
for (const bad of [null,{...report,web_search:{num_requests:-1}},{...report,image_gen:{...imageUsage,total_tokens:1}}])
  assert.throws(() => responseClientCalls({...reply,prompt_cache_key:'project',tool_usage:bad},{request}),
    error => error instanceof ResponseStreamProtocolError && /hosted tool usage/.test(error.message));
{
  const auth = {scope:'archive',key:Buffer.alloc(32,'q')};
  const start = {type:'response.created',sequence_number:0,response:{id:'resp_a',max_output_tokens:48}};
  const cursor = new ResponseStreamCursor();
  await assert.rejects(readResponseTerminal([start],{cursor}), /before a terminal/);
  const token = cursor.checkpoint(auth);
  assert.ok(token.startsWith('q4t_rc6.') && token.length <= 512);
  const saved = ResponseStreamCursor.fromCheckpoint(token,{responseId:'resp_a',...auth});
  const last = {type:'response.completed',sequence_number:1,response:{...reply,max_output_tokens:1024}};
  await assert.rejects(readResponseTerminal([last],{cursor:saved}), /accepted output limit/);
  assert.equal(saved.checkpoint(auth),token);
  last.response.max_output_tokens = 48;
  assert.deepEqual((await readResponseTerminal([last],{cursor:saved})).output,[call]);
}
import {ResponsePending, retrieveStoredResponse} from './tools/serve_responses/stream_client.mjs';
{
  const auth = {scope:'poll',key:Buffer.alloc(32,'p')}, responseId = 'resp_poll';
  const metadata = {'2':'a','10':'b','😀':'first','\ue000':'last'};
  const body = {input:'private record',background:true,stream:true,store:true,temperature:0.00001,metadata};
  let sends = 0;
  const client = {responses:{retrieve:async () => ({
    object:'response',id:responseId,status:++sends === 1 ? 'queued' : 'completed',
    background:true,store:true,temperature:0.00001,metadata,output:[],max_output_tokens:sends === 1 ? 48 : 49
  })}};
  let token;
  await assert.rejects(retrieveStoredResponse(client,body,{responseId}),error => {
    assert.ok(error instanceof ResponsePending);
    token = error.checkpoint(auth);
    return token.startsWith('q4t_rp1.');
  });
  assert.equal(token.split('.')[2],'9c45fc3ba134d0e87c91335f9939180ae6e4a96ba42342a81d6add65590f3dce');
  const pending = ResponsePending.fromCheckpoint(token,{...auth,responseId});
  await assert.rejects(retrieveStoredResponse(client,body,{responseId,pending}),/accepted output limit/);
  assert.equal(pending.checkpoint(auth),token);
  assert.equal(sends,2);
}
const initial = new ResponseStreamCursor();
const invalidEnd = {type:'response.completed',sequence_number:0,
  response:{object:'response',status:'completed',id:'resp_wrong',output:[],tool_usage:null}};
await assert.rejects(readResponseTerminal([invalidEnd],{cursor:initial}),
  error => error instanceof ResponseStreamProtocolError && /hosted tool usage/.test(error.message));
assert.deepEqual([initial.response_id,initial.sequence_number,initial.terminal],[null,null,false]);
const removed = {id:'rs_old',type:'reasoning',action:'removed',reason:'turn_boundary'};
const turns = {reasoning:{context:'current_turn'},tools:request.tools,
  input:[{type:'reasoning',id:'rs_old',summary:[{type:'summary_text',text:'prior'}]},{role:'user',content:'next'}]};
const receipt = {...reply,reasoning:turns.reasoning,input_transformations:[removed]};
assert.deepEqual(responseClientCalls(receipt,{request:turns}),[call]);
for (const bad of [null,[],[{...removed,id:'rs_edited'}],[{...removed,text:'extra'}],[removed,removed]])
  assert.throws(() => responseClientCalls({...receipt,input_transformations:bad},{request:turns}),
    ResponseStreamProtocolError);
const priorTurn = {previous_response_id:'resp_prior'};
assert.throws(() => responseClientCalls({...receipt,...priorTurn},{request:{...turns,input:'Q',...priorTurn},
  toolHistory:{inherited:{...priorTurn,items:[]}}}),/input transformations/);
const turnProposal = {type:'mcp_approval_request',id:'ask',server_label:'project',name:'read',arguments:'{}'};
const turnDecision = {type:'mcp_approval_response',approval_request_id:'ask',approve:true};
const approvalTurn = {...turns,input:[turns.input[0],turnProposal,turnDecision],
  tools:[{type:'mcp',server_label:'project'}],tool_choice:'none'};
const executedTurn = {...turnProposal,type:'mcp_call',id:'m',approval_request_id:'ask',status:'completed',output:'ok'};
assert.deepEqual(responseClientCalls({...receipt,output:[executedTurn]},{request:approvalTurn}),[]);
const windowRequest = {input:'Q',tools:request.tools,background_options:{completion_window:'8h'}};
assert.deepEqual(responseClientCalls({...reply,background:true},{request:{...windowRequest,background:true}}),[call]);
assert.throws(() => responseClientCalls({...reply,background:true,service_tier:'priority'},
  {request:{background_options:windowRequest.background_options}}),ResponseStreamProtocolError);
for (const invalid of [windowRequest,{...windowRequest,background:true,stream:true},{...windowRequest,background_options:null}])
  assert.throws(() => responseClientCalls(reply,{request:invalid}),ResponseStreamProtocolError);
assert.throws(() => responseClientCalls(reply, {request}), /cache key/);
const picture = {role:'user',content:[{type:'input_image',file_id:'f',detail:'auto'}]};
const pair = {input:[picture,picture],tools:request.tools,image:{}};
const enabled = {context_compression:'enabled'};
assert.deepEqual(responseClientCalls({...reply,image:enabled},{request:pair}),[call]);
for (const bad of [reply,{...reply,image:null},{...reply,image:{context_compression:'disabled'}}]) {
  assert.throws(() => responseClientCalls(bad,{request:pair}),/image/);
}
const partial = {input:pair.input,tools:request.tools,previous_response_id:'prev'};
assert.throws(() => responseClientCalls({...reply,previous_response_id:'prev'},{request:partial}),/image/);
const controls = {input:'Q',stream:true,stream_options:{include_obfuscation:false}};
const mark = new ResponseStreamCursor('resp_a',1);
const requests = [];
const probe = {responses:{retrieve(id,query) { requests.push([id,query]); throw Error('lost'); }}};
await assert.rejects(resumeStoredResponse(probe,controls,{cursor:mark,beta:true}),/lost/);
assert.deepEqual(requests,[['resp_a',{stream:true,starting_after:1,include_obfuscation:false,beta:'true'}]]);
assert.deepEqual([mark.sequence_number,mark.terminal],[1,false]);
for (const extra of [{seed:false},{request_timeout_ms:0},{request_id:'missing'},{stream_options:{include_usage:true}}]) {
  assert.throws(() => responseClientCalls(reply,{request:{...controls,tools:request.tools,...extra}}),
    ResponseStreamProtocolError);
}
const speech = {...controls,tools:request.tools,q4t_audio:{format:'pcm16',voice:{id:'test'}}};
assert.deepEqual(responseClientCalls(reply,{request:speech}),[call]);
for (const q4t_audio of [null,{format:'pcm16',voice:''},{format:'pcm',voice:'test'}]) {
  assert.throws(() => responseClientCalls(reply,{request:{...speech,q4t_audio}}),/speech/);
}
const prefix = [{type:'response.created',response:{id:'resp_a'},sequence_number:0},
  {type:'response.audio.delta',delta:'AQI=',sequence_number:1}];
for (const frames of [[prefix[0],{...prefix[1],item_id:'foreign'}],
  [...prefix,{type:'response.audio.done',delta:null,sequence_number:2}]]) {
  const position = new ResponseStreamCursor();
  let called = false;
  await assert.rejects(readResponseTerminal(frames,{cursor:position,request:{q4t_audio:speech.q4t_audio},
    retrieveStored:() => { called = true; }}),frames.length === 2 ? /owner/ : /payload on done/);
  assert.deepEqual([position.sequence_number,position.terminal,called],[0,false,false]);
}
const {createHash} = await import('node:crypto');
for (const [data,valid] of [['AAQIDAAA',false],['AAQIDAAAAQIDAAAA',true]]) {
  const answer = {type:'message',role:'assistant',content:[{type:'output_text',text:'ok'}]};
  const receipt = {format:'pcm16',sample_rate_hz:24000,channels:1,transcript:'ok',data,
    sha256:createHash('sha256').update(Buffer.from(data,'base64')).digest('hex')};
  const result = {...reply,output:[answer],q4t_audio:receipt};
  const frame = {type:'response.audio.delta',sequence_number:5,delta:'AQID'};
  const position = new ResponseStreamCursor(reply.id,4);
  const read = readResponseTerminal([frame],{cursor:position,request:{q4t_audio:speech.q4t_audio},
    retrieveStored:()=>result});
  if (valid) assert.equal(await read,result);
  else await assert.rejects(read,ResponseStreamProtocolError);
  assert.deepEqual([position.sequence_number,position.terminal],[4,false]);
}
let earlyRead = false;
await assert.rejects(readResponseTerminal(prefix,{request:speech,
  retrieveStored:()=>{earlyRead=true;}}),/open answer/);
assert.equal(earlyRead,false);
const old = {type:'function_call_output',call_id:'old',output:[{type:'input_image',file_id:'f',detail:'auto'}]};
const body = {input:[old], tools:request.tools, previous_response_id:'prev'};
const answer = {...reply,previous_response_id:'prev'};
assert.deepEqual(responseClientCalls(answer,{request:body}),[call]);
old.output[0].image_url = 'AQ==';
assert.throws(() => responseClientCalls(answer,{request:body}),ResponseStreamProtocolError);
for (const beta of [false,true]) {
  const cursor = new ResponseStreamCursor('resp_a',2);
  const sdk = new Proxy({}, {get(){throw Error('unexpected SDK access');}});
  await assert.rejects(resumeStoredResponse(sdk,{...body, stream:true},{cursor,beta}),
    error => error instanceof ResponseStreamProtocolError && /Invalid tool result content/.test(error.message));
  assert.deepEqual([cursor.sequence_number,cursor.terminal],[2,false]);
}
const prior = {...old,id:'prior',status:'completed'};
const toolHistory = {inherited:{previous_response_id:'prev',items:[prior]}};
const lookup = {...body,input:'next',stream:true};
assert.throws(() => responseClientCalls(answer,{request:lookup,toolHistory}),/Invalid tool result content/);
const event = {type:'response.output_item.done',output_index:0,item:prior,sequence_number:3};
const cursor = new ResponseStreamCursor('resp_a',2);
let reads = 0;
await assert.rejects(readResponseTerminal([event],{cursor,request:lookup,retrieveStored:() => { reads++; }}),
  error => error instanceof ResponseStreamProtocolError && /tool result/.test(error.message));
assert.deepEqual([cursor.sequence_number,cursor.terminal,reads],[2,false,0]);
delete prior.output[0].image_url;
assert.deepEqual(responseClientCalls(answer,{request:lookup,toolHistory}),[call]);
delete prior.output;
await assert.rejects(readResponseTerminal([event],{cursor,request:lookup,retrieveStored:() => { reads++; }}),
  error => error instanceof ResponseStreamProtocolError && /Missing tool result output/.test(error.message));
assert.deepEqual([cursor.sequence_number,cursor.terminal,reads],[2,false,0]);
"""
