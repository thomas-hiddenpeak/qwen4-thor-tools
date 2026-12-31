"""Profile recorded HTTP workloads; trace timings are not acceptance timings.

Requires a completed five-length acceptance run of the identical binary.
Nsight starts after model loading, around one real evalscope request per length.
Only local, trusted evalscope databases are deserialized.
"""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import pickle
import re
import runpy
import shutil
import sqlite3
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
LENGTHS = [1024, 4096, 8192, 45056, 204800]
QWEN4 = 'qwen4-35b-a3b'
PLAIN = ['[q4t][capabilities] requested=text-greedy mtp=0 media=0 max_seq=1',
         '[q4t][capabilities] effective mtp=0 media_allowed=0 vision_loaded=0 max_seq=1']


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n')


def option(argv, flag):
    if not isinstance(argv, list) or argv.count(flag) != 1 or argv[-1] == flag:
        raise ValueError('missing or duplicate argument ' + flag)
    return argv[argv.index(flag) + 1]


def check_plain(log, port):
    modes = [s for s in log.splitlines() if s.startswith('[q4t][capabilities]')]
    ready = f'[q4t] serving on port {port} (host 127.0.0.1, model {QWEN4})'
    if modes != PLAIN or ready not in log.splitlines():
        raise ValueError('expected one ordinary loopback Qwen4-35B server')


def qwen4_source(accepted, model, gate, refs):
    """Verify the accepted mode. Never execute an argv taken from a record."""
    if (gate.get('full_five_tier_completed') is not True or gate.get('failure') or
            gate.get('cleanup_failure') or len(refs) != len(LENGTHS) or
            any(not r.get('deterministic') or len(r['outputs']) < 3 or
                len(set(r['outputs'])) != 1 for r in refs)):
        raise ValueError('requires a complete deterministic Qwen4-35B five-tier run')
    tokenizer = model / 'tokenizer-compat'
    if not (tokenizer / 'tokenizer.json').is_file():
        raise ValueError('missing Qwen4 tokenizer-compat/tokenizer.json')
    record = json.loads((accepted / 'server-command.json').read_text())
    argv = record['argv']
    port = option(argv, '--port')
    check_plain((accepted / 'server.log').read_text(), port)
    suffix = ['serve', '--model-dir', str(model), '--port', port, '--max-seq', '1',
              '--max-prefill', '8192', '--max-len', '208896', '--max-tokens', '256',
              '--no-mtp']
    extra = argv[1 + len(suffix):]
    if (argv[1:1 + len(suffix)] != suffix or record['effective_q4t_environment'] or
            (extra and (len(extra) != 2 or extra[0] != '--request-deadline-ms' or
                        not re.fullmatch('[1-9][0-9]*', extra[1])))):
        raise ValueError('Qwen4-35B profile requires the ordinary server contract')
    return tokenizer, extra


def check_case(argv, length, tokenizer, responses, reference):
    flags = {'--model': QWEN4, '--tokenizer-path': str(tokenizer),
             '--min-prompt-length': str(length - 48), '--max-prompt-length': str(length),
             '--seed': '20260920', '--temperature': '0', '--max-tokens': '256',
             '--parallel': '1', '--number': str(len(responses))}
    if (any(option(argv, k) != v for k, v in flags.items()) or
            argv.count('--stream') != 1 or '--no-stream' in argv or
            argv.count('--no-apply-chat-template') != 1 or
            len(responses) != len(reference['outputs'])):
        raise ValueError('unexpected Qwen4-35B client settings')
    for r, digest in zip(responses, reference['outputs'], strict=True):
        if (not r['success'] or not r['response_id_valid'] or
                r['request_stream'] is not True or r['finish'] != ['length'] or
                r['requested_max_tokens'] != 256 or r['actual_output'] != 256 or
                not length - 48 <= r['actual_input'] <= length or
                hashlib.sha256(r['text'].encode()).hexdigest() != digest):
            raise ValueError('invalid Qwen4-35B acceptance response')


def check_wire(request, messages, digest):
    identity = runpy.run_path(str(Path(__file__).with_name('response_identity.py')))
    ids = identity['response_identity'](messages)
    if (not ids['response_id_valid'] or not any(m.get('choices') for m in messages) or
            any(m.get('model') != QWEN4 for m in messages if m.get('choices') or 'id' in m)
            or request.get('model') != QWEN4 or request.get('stream') is not True or
            request.get('max_tokens') != 256 or request.get('seed') != 20260920 or
            type(request.get('temperature')) not in (int, float) or
            request['temperature'] != 0 or
            request.get('stream_options') != {'include_usage': True} or
            hashlib.sha256(request['prompt'].encode()).hexdigest() != digest):
        raise ValueError('unexpected profiled request or stream identity')
    return ids['response_id']


def checked_client(executable, accepted, env):
    # Use this exact interpreter for the client too. A relocated entry
    # point may still have a shebang referencing a different environment.
    python = str(executable.with_name('python'))
    version = subprocess.check_output(
        [python, '-c', 'from importlib.metadata import version; print(version("evalscope"))'],
        cwd=ROOT, env=env)
    if not version.strip() or version.strip() != accepted.strip():
        raise ValueError('Qwen4-35B EvalScope version differs from acceptance')
    return [python, str(executable)], version


def check_shutdown(shutdown, launcher):
    if shutdown != 0 or launcher != 0:
        raise RuntimeError('Qwen4-35B profiler or launcher shutdown failed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--accepted-run', type=Path, required=True)
    parser.add_argument('--diagnose-regression', action='store_true',
                        help='Label capture as failure diagnosis, not acceptance')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--qwen4-35b', action='store_true',
                        help='Replay a single-slot ordinary 35B acceptance run')
    parser.add_argument('--binary', type=Path, default=ROOT / 'build/q4t')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--lengths', type=int, nargs='+', choices=LENGTHS,
                        default=LENGTHS)
    args = parser.parse_args()
    accepted = args.accepted_run.resolve()
    binary = args.binary.resolve()
    digest = hashlib.sha256(binary.read_bytes()).hexdigest()
    gate = json.loads((accepted / 'exit.json').read_text())
    refs = json.loads((accepted / 'results.json').read_text())
    if (not gate['http_output_checks_passed'] or gate['server'] != 0 or
            {r['length'] for r in refs} != set(LENGTHS) or
            (accepted / 'binary.sha256').read_text().strip() != digest):
        parser.error('requires completed five-length HTTP acceptance of this binary')
    model = args.model_dir.resolve()
    tokenizer, extra = model, []
    if args.qwen4_35b:
        tokenizer, extra = qwen4_source(accepted, model, gate, refs)
        if len(set(args.lengths)) != len(args.lengths):
            parser.error('duplicate profile lengths')
    out = args.output.resolve()
    if not any(out.is_relative_to(ROOT / d) for d in ['build', '.q4t-work']):
        parser.error('output must be under build/ or .q4t-work/')
    out.mkdir(parents=True, exist_ok=False)
    refs = {r['length']: r for r in refs}
    expected_inputs = {}
    for length in args.lengths:
        case = out / f'context-{length}'
        case.mkdir()
        line = (accepted / f'context-{length}/requests.jsonl').read_text().splitlines()[0]
        prompt = json.loads(line)['prompt']
        if hashlib.sha256(prompt.encode()).hexdigest() != refs[length]['prompt_sha256']:
            raise RuntimeError('accepted prompt hash mismatch')
        responses = json.loads((accepted / f'context-{length}/responses.json').read_text())
        if args.qwen4_35b:
            recorded = accepted / f'context-{length}/command.json'
            check_case(json.loads(recorded.read_text()), length, tokenizer, responses,
                       refs[length])
        counts = {r['actual_input'] for r in responses
                  if r['prompt_sha256'] == refs[length]['prompt_sha256']}
        if len(counts) != 1 or len(responses) == 0 or any(
                r['prompt_sha256'] != refs[length]['prompt_sha256'] for r in responses):
            raise RuntimeError('recorded input identity is inconsistent')
        expected_inputs[length] = counts.pop()
        (case / 'requests.jsonl').write_text(line + '\n')
    env = os.environ.copy()
    removed = {}
    for key in list(env):
        if key.startswith(('Q4T_FP8', 'Q4T_PROFILE', 'Q4T_MTP_TIMING',
                           'Q4T_SCHED_DEBUG', 'Q4T_ACCESS_LOG')):
            removed[key] = env.pop(key)
    (out / 'binary.sha256').write_text(digest + '\n')
    (out / 'commit.txt').write_bytes(subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT))
    (out / 'worktree.patch').write_bytes(subprocess.check_output(['git', 'diff', 'HEAD'], cwd=ROOT))
    shutil.copyfile(__file__, out / 'profile_http.py')
    shutil.copyfile(accepted / 'CMakeCache.txt', out / 'CMakeCache.txt')
    executable = ROOT / 'tools/evalscope/.venv/bin/evalscope'
    client_argv = [str(executable)]
    version = (accepted / 'evalscope-version.txt').read_bytes()
    if args.qwen4_35b:
        client_argv, version = checked_client(executable, version, env)
    (out / 'evalscope-version.txt').write_bytes(version)
    (out / 'nsys-version.txt').write_bytes(subprocess.check_output(['nsys', '--version']))
    if args.qwen4_35b:
        if any(k.startswith('Q4T_') for k in env):
            parser.error('unexpected Q4T environment for ordinary 35B profile')
        shutil.copyfile(Path(__file__).with_name('response_identity.py'),
                        out / 'response_identity.py')
    session = f'q4t-http-{os.getpid()}'
    command = ['nsys', 'launch', '--session-new=' + session, '--trace=cuda',
               '--discard-environment=true', str(binary), 'serve',
               '--model-dir', str(args.model_dir.resolve()), '--port', str(args.port),
               '--max-seq', '1', '--max-prefill', '8192', '--max-len', '208896',
               '--max-tokens', '256', '--no-mtp', *extra]
    save(out / 'server-command.json', {'argv': command, 'removed_environment': removed,
                                      'accepted_run': str(accepted)})
    save(out / 'diagnostic-scope.json', {
        'regression_diagnosis': args.diagnose_regression,
        'performance_acceptance': False, 'expected_inputs': expected_inputs})
    results = []
    failure = None
    server = None
    with (out / 'server.log').open('w') as log, (out / 'nsys.log').open('w') as trace_log:
        try:
            server = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log,
                                      stderr=subprocess.STDOUT)
            for _ in range(180):
                if server.poll() is not None:
                    raise RuntimeError('profiled server exited during startup')
                if 'serving on port' in (out / 'server.log').read_text():
                    break
                time.sleep(1)
            else:
                raise RuntimeError('startup timeout')
            if args.qwen4_35b:
                check_plain((out / 'server.log').read_text(), args.port)
            for length in args.lengths:
                case = out / f'context-{length}'
                start = ['nsys', 'start', '--session=' + session, '--sample=none',
                         '--cpuctxsw=none', '--output=' + str(case / 'trace')]
                save(case / 'capture-command.json', start)
                subprocess.run(start, cwd=ROOT, stdout=trace_log,
                               stderr=subprocess.STDOUT, check=True)
                command = [*client_argv, 'perf',
                           '--model', QWEN4 if args.qwen4_35b else 'qwen3.8-flash-next', '--url',
                           f'http://127.0.0.1:{args.port}/v1/chat/completions',
                           '--api', 'openai', '--tokenizer-path', str(tokenizer),
                           '--dataset', 'line_by_line', '--dataset-path', str(case / 'requests.jsonl'),
                           '--min-prompt-length', str(length - 48 if args.qwen4_35b else length),
                           '--max-prompt-length', str(length),
                           '--no-apply-chat-template', '--max-tokens', '256', '--temperature', '0',
                           '--seed', '20260920', '--parallel', '1', '--number', '1', '--warmup-num', '0',
                           '--connect-timeout', '30', '--read-timeout', '7200', '--total-timeout', '10800',
                           '--no-test-connection', '--stream', '--outputs-dir', str(case)]
                save(case / 'command.json', command)
                with (case / 'client.log').open('w') as client_log:
                    subprocess.run(command, cwd=ROOT, env=env, stdout=client_log,
                                   stderr=subprocess.STDOUT, check=True)
                subprocess.run(['nsys', 'stop', '--session=' + session], cwd=ROOT,
                               stdout=trace_log, stderr=subprocess.STDOUT, check=True)
                databases = list(case.rglob('benchmark_data.db'))
                if len(databases) != 1:
                    raise RuntimeError('expected one diagnostic database')
                with sqlite3.connect(databases[0]) as db:
                    columns = 'latency,request' if args.qwen4_35b else 'latency'
                    rows = db.execute('select success,prompt_tokens,completion_tokens,'
                                      'response_messages,first_chunk_latency,' + columns +
                                      ' from result').fetchall()
                if len(rows) != 1:
                    raise RuntimeError('expected one diagnostic request')
                row = rows[0]
                messages = pickle.loads(base64.b64decode(row[3]))
                choices = [c for m in messages
                           for c in m.get('choices', [])]
                text = ''.join(c.get('delta', {}).get('content', '') for c in choices)
                finish = [c['finish_reason'] for c in choices if c.get('finish_reason')]
                item = {'length': length, 'success': row[0], 'input_tokens': row[1],
                        'output_tokens': row[2], 'finish': finish, 'ttft': row[4],
                        'latency': row[5], 'output_sha256': hashlib.sha256(text.encode()).hexdigest()}
                if args.qwen4_35b:
                    digest = refs[length]['prompt_sha256']
                    item.update(model=QWEN4, prompt_sha256=digest,
                                response_id=check_wire(json.loads(row[6]), messages, digest))
                (case / 'output.txt').write_text(text)
                results.append(item)
                save(out / 'results.json', results)
                if (not row[0] or row[1] != expected_inputs[length] or row[2] != 256 or finish != ['length'] or
                        item['output_sha256'] != refs[length]['outputs'][0]):
                    raise RuntimeError('profiled HTTP result differs from accepted output')
                print(f'{length}: profiled HTTP/output passed', flush=True)
        except Exception as error:
            failure = repr(error)
            raise
        finally:
            shutdown = subprocess.run(['nsys', 'shutdown', '--session=' + session,
                                       '--kill=sigterm'], cwd=ROOT, stdout=trace_log,
                                      stderr=subprocess.STDOUT)
            if server is not None:
                try:
                    server.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()
            save(out / 'exit.json', {'completed': len(results), 'failure': failure,
                                    'shutdown': shutdown.returncode,
                                    'launcher': server.returncode if server else None,
                                    'trace_exports_complete': False})
    if args.qwen4_35b:
        check_shutdown(shutdown.returncode, server.returncode)
    for length in args.lengths:
        case = out / f'context-{length}'
        with (case / 'export.log').open('w') as log:
            subprocess.run(['nsys', 'export', '--type=sqlite', '--output=' + str(case / 'trace.sqlite'),
                            str(case / 'trace.nsys-rep')], cwd=ROOT, stdout=log,
                           stderr=subprocess.STDOUT, check=True)

    status = json.loads((out / 'exit.json').read_text())
    status['trace_exports_complete'] = True
    save(out / 'exit.json', status)


if __name__ == '__main__':
    main()
