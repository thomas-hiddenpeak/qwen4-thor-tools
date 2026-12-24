"""Offline conversion of pinned Unicode 16 data to Q4T regex intervals."""
import argparse
import hashlib
from pathlib import Path
import re

# Generated data in regex-syntax 0.8.8. No input code is executed.
DIGESTS = {
    "age.rs": "71b7cf52acdb4aa98b44145303b8efbfa94913235493521941ef1e0092a0ffe2",
    "case_folding_simple.rs": "7622c7f7f03ac0dc2f2bcd51c81a217d64de0cc912f62f1add5f676603a02456",
    "general_category.rs": "9488e3721f7c2ae20e1b77fcff9a59b4ed8f22954b8645ea6d8592eac1856423",
    "grapheme_cluster_break.rs": "0dd9d66bad598f4ec3451b6699f05c17c52079e37d463baf6385bbe51aa218f1",
    "perl_decimal.rs": "6a59143db81a0bcaf0e8d0af265e711d1a6472e1f091ee9ee4377da5d5d0cd1f",
    "perl_space.rs": "ec9bb22ed7e99feef292249c7e6f4673ee0af9635d4d158f93923494c14cd5ed",
    "perl_word.rs": "30f073baae28ea34c373c7778c00f20c1621c3e644404eff031f7d1cc8e9c9e2",
    "property_bool.rs": "66cf5bd2a1438bf9694152f077a285cf014fbd50b9dd63a97233b2ea61d64962",
    "property_names.rs": "8c93985d1bcb01735667a3c4cb92f7e260d267326bde9d7f048bc77cd7e07855",
    "property_values.rs": "ef9131ce0a575c7327ec6d466aafd8b7c25600d80c232b5a4110bbf0a5a59136",
    "script.rs": "41bd424f1e3a03290cf4995ced678dcf24c94b38c905c62f6819bf67e098a2ec",
    "script_extension.rs": "a314099ddbf50a07fe350bb0835bf2fe494ed5ad278b30e171e21506eb557906",
    "sentence_break.rs": "be84fbe8c5c67e761b16fe6c27f16664dbb145357835cd6b92bc2a4a4c52ee79",
    "word_break.rs": "c551681ad49ec28c7ae32bab1371945821c736ca8f0de410cb89f28066ec2ecf",
    "LICENSE-UNICODE": "74db5baf44a41b1000312c673544b3374e4198af5605c7f9080a402cec42cfa3",
}
CHAR = r"'(\\u\{[0-9a-fA-F]+\}|\\.|[^'\\])'"
PAIR = re.compile(r'\(\s*"([^"]+)"\s*,\s*"([^"]+)"\s*,?\s*\)')
FIELDS = ("General_Category", "Script", "Script_Extensions", "Age",
          "Grapheme_Cluster_Break", "Sentence_Break", "Word_Break")


def load(directory):
    data = {}
    for name, digest in DIGESTS.items():
        raw = (directory / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("unexpected SHA-256 for " + name)
        data[name] = raw.decode()
    return data


def scalar(value):
    if value.startswith("\\u{"):
        return int(value[3:-1], 16)
    return ord(value.encode().decode("unicode_escape") if value[0] == "\\" else value)


def ranges(text):
    arrays = dict(re.findall(r"pub const (\w+):[^=]+=\s*&\[(.*?)\];", text, re.S))
    names = re.findall(r'\(\s*"(\w+)"\s*,\s*(\w+)\s*,?\s*\)', arrays.pop("BY_NAME", ""))
    if not names:
        names = [("word", "PERL_WORD")]
    result = {}
    for name, key in names:
        values = [scalar(c) for c in re.findall(CHAR, arrays[key])]
        result[name] = tuple(zip(values[::2], values[1::2], strict=True))
    return result


def merged(intervals):
    out = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1] + 1:
            out[-1] = out[-1][0], max(b, out[-1][1])
        else:
            out.append((a, b))
    return tuple(out)


def assigned(unassigned):
    start = 0
    for a, b in unassigned:
        if a > start:
            yield start, a - 1
        start = 0xe000 if b == 0xd7ff else b + 1
    if start <= 0x10ffff:
        yield start, 0x10ffff


def properties(data):
    names = dict(PAIR.findall(data["property_names.rs"]))
    values = {key: dict(PAIR.findall(body)) for key, body in re.findall(
        r'"(\w+)",\s*&\[(.*?)\]', data["property_values.rs"], re.S)}
    tables = {key: ranges(data[key.lower().removesuffix("s") + ".rs"]) for key in FIELDS}
    general = tables["General_Category"]
    boolean = ranges(data["property_bool.rs"])
    ages = tables["Age"]
    cumulative = ()
    for version in sorted(ages, key=lambda v: tuple(map(int, v[1:].split("_")))):
        cumulative = ages[version] = merged(cumulative + ages[version])
    general.update(Any=((0, 0x10ffff),), ASCII=((0, 127),),
                   Assigned=tuple(assigned(general["Unassigned"])))
    values["General_Category"].update(any="Any", ascii="ASCII", assigned="Assigned")
    out = {"@word": ranges(data["perl_word.rs"])["word"],
           "@digit": ranges(data["perl_decimal.rs"])["Decimal_Number"],
           "@space": ranges(data["perl_space.rs"])["White_Space"]}
    for alias, field in names.items():
        if field in tables:
            for short, canonical in values[field].items():
                if canonical in tables[field]:
                    out[alias + "=" + short] = tables[field][canonical]
    # Bare names resolve as binary properties, then categories, then scripts.
    # cf, sc and lc are category abbreviations even when names collide.
    for field in ("Script", "General_Category"):
        for short, canonical in values[field].items():
            if canonical in tables[field] and (short not in names or short in ("cf", "sc", "lc")):
                out[short] = tables[field][canonical]
    for alias, name in names.items():
        if name in boolean and alias not in ("cf", "sc", "lc"):
            out[alias] = boolean[name]
    return out


def folds(text):
    for source, body in re.findall(r"\(\s*" + CHAR + r",\s*&\[(.*?)\]", text, re.S):
        for target in re.findall(CHAR, body):
            yield scalar(source), scalar(target)


def render(props, simple):
    lines = ["// Generated by qwen4-thor-tools/tools/regex_unicode.py.",
             "// Unicode 16.0.0. See third_party/licenses/unicode/regex/.",
             "// clang-format off"]
    positions, intervals, rows = {}, [], []
    for name, runs in sorted(props.items()):
        if runs not in positions:
            positions[runs] = len(intervals)
            intervals.extend(runs)
        rows.append(f'  {{"{name}", {positions[runs]}, {len(runs)}}},')
    for name, pairs in (("kIntervals", intervals), ("kFolds", list(simple))):
        lines.append("constexpr Range " + name + "[] = {")
        line = " "
        for lo, hi in pairs:
            pair = f" {{{lo}, {hi}}},"
            if len(line + pair) > 80:
                lines.append(line)
                line = " "
            line += pair
        lines.extend((line, "};"))
    lines.extend(("constexpr Property kProperties[] = {", *rows, "};", "// clang-format on", ""))
    return "\n".join(lines).encode("ascii")


def convert(directory, output):
    data = load(directory)
    content = render(properties(data), folds(data["case_folding_simple.rs"]))
    with output.open("xb") as dest:
        dest.write(content)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    convert(args.directory, args.output)
