"""Prepare fixed synthetic retrieval regressions, not a general quality benchmark."""
import argparse
import hashlib
import json
from pathlib import Path


def fit_prompt(length, depth, render, key):
    """Retry a tokenization cycle with the next complete filler record."""
    for start in range(4):
        budget = length - 150
        tried = set()
        for _ in range(16):
            if budget in tried or budget <= 0:
                break
            tried.add(budget)
            prompt, actual = render(start, budget, int(budget * depth))
            if actual == length:
                return prompt
            budget += length - actual
    raise RuntimeError(f'{key}: cannot prepare exact length')


def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    notes = [
        'The storage service writes a daily operational report.',
        'The scheduler processes pending requests in order.',
        'A benchmark records latency and throughput separately.',
        'Each release is reviewed for correctness and resource usage.',
    ]
    text = ''.join(f'Record {i}: {notes[i % 4]}\n' for i in range(20000))
    # This overfilled preparation buffer is trimmed before any HTTP request.
    filler = tok.encode(text, add_special_tokens=False)
    offsets = [len(tok.encode(line, add_special_tokens=False))
               for line in text.splitlines(keepends=True)[:len(notes)]]
    starts = [sum(offsets[:i]) for i in range(len(notes))]
    items = []
    for length in [1024, 4096, 8192, 45056, 204800]:
        for depth in ([0.1, 0.5, 0.9] if length <= 8192 else [0.5]):
            key = f'{length}-{int(depth * 100)}'
            answer = str(710003 + len(items) * 127)
            needle = (f'\nIMPORTANT AUDIT RECORD: The unique audit_code is {answer}. '
                      'This is the authoritative audit_code.\n')
            question = ('\nQuestion: What is the audit_code in the authoritative audit '
                        'record? Return only the six digits, with no explanation.\n')

            def render(start, budget, pos):
                first = starts[start]
                body = (tok.decode(filler[first:first + pos]) + needle +
                        tok.decode(filler[first + pos:first + budget]) + question)
                messages = [
                    {'role': 'system', 'content': 'Read the document and answer the question exactly. Do not explain your answer.'},
                    {'role': 'user', 'content': body},
                ]
                prompt = tok.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                return prompt, len(tok.encode(prompt, add_special_tokens=False))

            prompt = fit_prompt(length, depth, render, key)
            if prompt.count(answer) != 1:
                raise RuntimeError(f'{key}: ambiguous answer in prompt')
            items.append({
                'id': key, 'length': length, 'depth': depth, 'expected': answer,
                'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
                'body': {'prompt': prompt, 'max_tokens': 32, 'temperature': 0,
                         'stream': True, 'stream_options': {'include_usage': True}},
            })
    (args.output / 'manifest.json').write_text(json.dumps(
        [{k: v for k, v in item.items() if k != 'body'} for item in items], indent=2))
    (args.output / 'requests.jsonl').write_text(''.join(
        json.dumps(item['body']) + '\n' for item in items))
    print(f'Prepared {len(items)} native-template exact-answer requests')


if __name__ == '__main__':
    main()
