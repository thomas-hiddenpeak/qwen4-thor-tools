"""Replay ordinary 35B HTTP decisions using the strict long and short controls."""

import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
HISTORY = HERE.parent / 'qwen4-35b-prefix-io-20261231/verify.py'
_spec = importlib.util.spec_from_file_location('prefix_io', HISTORY)
CACHE = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(CACHE)
CHECK = CACHE.CHECK
CHECK.HERE = HERE
read = CHECK.read
require = CHECK.require
PARENT = CHECK.RUN
BASE = CHECK.BASE
CANDIDATE = ('b09e735c029332803d5cf851db9d17fd333e4074',
             '2f31fdcf190c82df8192d08dd813b1146dbdc5fb',
             '647c0f2ef2aea5cb7eee2bc01ddfe5c811fa2e6aeb9899c4eed784aa7bbd424e')
CHECK.PROGRAMS['gdnfold'] = CANDIDATE
RAW = {
    'cold-gdnfold': (
        '241db7c6a6df17e467c933a71268b853236083b1bdebd54bac6065734ee7156d',
        '9721fb5d77614d7259bb91100f518700bb3c0f68231e005fd7f581cf910eb433'),
}


def first_guard(first, n):
    if n in (45056, 204800):
        return first >= .01
    return first > 0


def judge(before, after, tiers):
    result = CHECK.assess('rowhead', before, after, tiers)
    for n in tiers:
        if not first_guard(result['changes'][str(n)]['first_reduction'], n):
            result['misses'].append([n, 'uncached first token'])
    return result


def split(before, after):
    """Explain the observed difference. The guard always sees full TTFT."""
    def parts(data):
        save = CHECK.PRIOR['V']['save_ms'](data)
        row = data['rows'][0]
        return save, 1000 * row['ttft'] - save, 1000 * (row['latency'] - row['ttft'])
    return tuple(round(b - a, 3) for a, b in zip(parts(before), parts(after), strict=True))


def responses(control, rows, ids, count):
    CACHE.cache_times(control)
    CACHE.cache_times(rows)
    previous = {row['response_id'] for row in control}
    new = {row['response_id'] for row in rows}
    require(len(previous) == len(new) == count and not new.intersection(previous | ids),
            'reused response')
    ids.update(previous | new)


def pilot(tag, template, previous, ids):
    data, info = read(tag), read(tag + '-modes')
    cold = tag == 'cold-gdnfold'
    rows = data['rows']
    CHECK.ordinary('gdnfold', data, info)
    require((data['results_sha256'], data['server_log_sha256']) == RAW[tag],
            'raw HTTP identities')
    lease, port = CHECK.exclusive(tag, 320 if cold else 520,
                                  [(info['server_pid'], rows)], previous)
    argv = template['server']['argv'].copy()
    argv[5] = port
    require(data['server'] == dict(template['server'], argv=argv) and
            lease['command'] == [*CHECK.TILES['pilot_command'](tag), port], 'HTTP command')
    CHECK.TILES['check_plan'](data, template, cold)
    CHECK.TILES['check_streams'](rows)
    PARENT.OLD['cleanup'](data)
    parent = CHECK.TILES['read'](CHECK.TILES['CONTROL']) if cold else template
    require(BASE['ARENA']['peak'](parent, data) <= 0 and
            data['reservation'][-1]['plan_sha256'] == parent['reservation'][-1]['plan_sha256']
            and data['reservation'][-1]['freed'] == 1289, 'CUDA accounting')
    if cold:
        require(split(parent, data) == (4497.248, -726.96, -618.174), 'cold partition')
    responses(parent['rows'], rows, ids, 3 if cold else 6)
    comparison = judge(parent['rows'], rows, [45056] if cold else [1024, 4096])
    require(comparison == read(tag + '-result'), 'pilot decision')
    print(tag, comparison['misses'] or 'pass')
    return comparison['misses'], lease['finished']['monotonic']


def pilots(extra=()):
    tags = ['cold-gdnfold', 'pilot-gdnfold'][:len(RAW)]
    require(list(RAW) == tags and len(tags) in (1, 2), 'pilot scope')
    CHECK.scope(HERE, tags, extra)
    template = CHECK.control()
    ids = set()
    previous = 0
    misses = []
    for tag in tags:
        require(not misses, 'continued after stop')
        misses, previous = pilot(tag, template, previous, ids)
    return misses, previous, ids


def verify():
    misses, _, _ = pilots()
    require(misses == [[45056, 'first total'], [45056, 'uncached first token']],
            'changed ordinary pilot decision')


if __name__ == '__main__':
    verify()
