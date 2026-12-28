"""Read paired release evidence from real Git revisions without creating synthetic commits."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tools'), str(ROOT / 'engine')]
import engine_workspace as workspace


class Sources:
    """Read manifests as data. Do not import code from any issuing revision."""

    def __init__(self, engine, tools):
        self.engine = engine
        self.tools = tools
        self.pins = {}
        self.inventories = {}

    def __call__(self, commit):
        if commit not in self.pins:
            # Only the known pre-split history may omit both pins.
            if not workspace.git(self.engine, 'rev-list', '--max-count=1', commit,
                                 '--not', workspace.ORIGIN, '--'):
                self.pins[commit] = None
            else:
                pin = workspace.pin(self.engine, commit)
                if any(workspace.source_path(p) for p in workspace.entries(self.engine, commit)):
                    raise ValueError('Expected a native engine revision, not a qualification tree')
                if pin not in self.inventories:
                    self.inventories[pin] = workspace.manifest(self.tools, pin)
                self.pins[commit] = pin
        pin = self.pins[commit]
        return {} if pin is None else self.inventories[pin]


def main():
    from tools.ci import release_evidence as reader

    revision = workspace.revision(ROOT, 'HEAD')
    if workspace.git(ROOT, 'status', '--porcelain', '--', 'engine', 'tools'):
        raise ValueError('Use a clean tools checkout to identify the reader')
    args = reader.arguments(paired=True)
    engine = args.engine.resolve(strict=True)
    if Path(os.fsdecode(workspace.git(engine, 'rev-parse', '--show-toplevel').strip())) != engine:
        raise ValueError('Use the root of a full engine checkout')
    sources = Sources(engine, ROOT)
    report = reader.review(engine, args.source_commit, args.supplement,
                           since_commit=args.since_commit, discover_receipts=args.discover_receipts,
                           sources=sources)
    if args.impact:
        report['impact'] = reader.impact(report)
    report['tools_by_engine_commit'] = dict(sorted(sources.pins.items()))
    if workspace.revision(ROOT, 'HEAD') != revision:
        raise ValueError('Tools revision changed during comparison')
    report['reader_revision'] = revision
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    os.environ['GIT_NO_REPLACE_OBJECTS'] = '1'
    try:
        main()
    except (OSError, subprocess.CalledProcessError, ValueError) as error:
        sys.exit(f'Evidence check failed: {error}')
