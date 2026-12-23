"""Compare English METEOR grades with q4t's original Python reference."""
import argparse
import hashlib
from pathlib import Path
import sys
import bisect
import json
import struct
import zlib
from functools import lru_cache


sys.path.insert(0, str(Path(__file__).resolve().parent))
from meteor_porter import PorterStemmer

TABLE_SHA256 = 'fe649820402b5d695d52527419c0aafd378ecca06591b9cd3418ba3b2121ca9e'
MAX_REQUEST = 32 * 1024 * 1024


def load_table(path):
    with path.open('rb') as stream:
        data = stream.read(1572731 + 1)
    if hashlib.sha256(data).hexdigest() != TABLE_SHA256:
        raise ValueError('unexpected WordNet table identity')
    return Lexicon(data)


class Lexicon:
    def __init__(self, packed):
        raw = zlib.decompress(packed)
        count, string_bytes, groups, members, notice = struct.unpack_from('<5I', raw, 8)
        start = 28 + notice
        if raw[:8] != b'Q4TWN01\0' or len(raw) != start + 4*(count+1) + string_bytes + 32*count + 4*(groups+1+members):
            raise ValueError('invalid compiled WordNet table')
        view = memoryview(raw)
        self.count = count
        self.offsets = view[start:start+4*(count+1)].cast('I')
        start += len(self.offsets)*4
        self.strings = view[start:start+string_bytes]
        start += string_bytes
        self.matrix = view[start:start+32*count].cast('I')
        start += 32*count
        self.groups = view[start:start+4*(groups+1)].cast('I')
        start += len(self.groups)*4
        self.members = view[start:].cast('I')

    def word(self, index):
        return bytes(self.strings[self.offsets[index]:self.offsets[index+1]])

    @lru_cache(maxsize=8192)
    def find(self, word):
        key = word.encode('utf-8')
        index = bisect.bisect_left(range(self.count), key, key=self.word)
        return index if index < self.count and self.word(index) == key else None

    def group(self, key, column):
        if key is None:
            return ()
        group = self.matrix[key*8+column]
        return self.members[self.groups[group]:self.groups[group+1]]

    @lru_cache(maxsize=4096)
    def synonyms(self, word):
        word = word.lower()
        key = self.find(word)
        result = set()
        for pos, rules in enumerate(MORPHOLOGY):
            exceptions = self.group(key, 4+pos)
            bases = list(exceptions) if exceptions else [
                self.find(word[:-len(suffix)]+ending)
                for suffix, ending in rules if word.endswith(suffix)]
            for base in [key, *bases]:
                result.update(self.group(base, pos))
        return result


MORPHOLOGY = (
    (('s', ''), ('ses', 's'), ('ves', 'f'), ('xes', 'x'), ('zes', 'z'),
     ('ches', 'ch'), ('shes', 'sh'), ('men', 'man'), ('ies', 'y')),
    (('s', ''), ('ies', 'y'), ('es', 'e'), ('es', ''), ('ed', 'e'),
     ('ed', ''), ('ing', 'e'), ('ing', '')),
    (('er', ''), ('est', ''), ('er', 'e'), ('est', 'e')),
    (),
)


def evaluate(request, lexicon):
    candidate = request['input'].lower().split(None, 65536)
    reference = request['reference'].lower().split(None, 65536)
    # Reverse-priority alignment has at most three passes over token pairs.
    # Enforce the shared row budget before alignment or stemming any input.
    cost = (len(request['input'])+len(request['reference'])
            + 3*len(candidate)*len(reference) + 64*(len(candidate)+len(reference)))
    if (cost > request['meteor_work_budget'] or max(len(candidate), len(reference)) > 65536
            or any(len(word) > 256 for words in (candidate, reference) for word in words)):
        return {'over_budget': True, 'score': None, 'work': 0}
    positions = [-1]*len(candidate)
    used = [False]*len(reference)

    def align(left, right, lexical=False):
        for i in range(len(left)-1, -1, -1):
            if positions[i] >= 0:
                continue
            candidates = lexicon.synonyms(left[i]) if lexical else None
            for j in range(len(right)-1, -1, -1):
                if used[j]:
                    continue
                if left[i] == right[j] or (lexical and lexicon.find(right[j]) in candidates):
                    positions[i], used[j] = j, True
                    break

    align(candidate, reference)
    if -1 in positions and False in used:
        stem = PorterStemmer().stem
        # Apply the same sequential exact, stem and WordNet stages as the
        # NLTK implementation. Synonym lookup receives the unmatched stems.
        left = [stem(w) if positions[i] < 0 else '' for i,w in enumerate(candidate)]
        right = [stem(w) if not used[i] else '' for i,w in enumerate(reference)]
        align(left, right)
        if -1 in positions and False in used:
            align(left, right, True)
    count = sum(j >= 0 for j in positions)
    score = 0.0
    if count:
        chunks = sum(j >= 0 and (i == 0 or positions[i-1] < 0 or j != positions[i-1]+1)
                     for i,j in enumerate(positions))
        precision, recall = count/len(candidate), count/len(reference)
        weighted = precision*recall/(0.9*precision+(1-0.9)*recall)
        score = weighted*(1-0.5*(chunks/count)**3)
    return {'over_budget': False, 'score': score, 'work': cost}


def unique_members(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError('duplicate request member')
    return result


def request(raw):
    if len(raw) > MAX_REQUEST:
        raise ValueError('request exceeds 32 MiB')
    value = json.loads(raw.decode('utf-8'), object_pairs_hook=unique_members)
    if (not isinstance(value, dict)
            or set(value) != {'input', 'reference', 'meteor_work_budget'}
            or type(value['meteor_work_budget']) is not int
            or not 0 <= value['meteor_work_budget'] <= 2**53-1):
        raise ValueError('invalid request')
    for field in ('input', 'reference'):
        if not isinstance(value[field], str):
            raise ValueError('expected string')
        value[field].encode('utf-8')
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('table', type=Path)
    args = parser.parse_args()
    try:
        lexicon = load_table(args.table)
        while raw := sys.stdin.buffer.readline(MAX_REQUEST + 1):
            print(json.dumps(evaluate(request(raw), lexicon), allow_nan=False))
    except (OSError, ValueError, RecursionError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
