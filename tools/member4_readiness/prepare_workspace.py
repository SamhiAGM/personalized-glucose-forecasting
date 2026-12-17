"""Prepare private, byte-preserved evidence for verification; never train models."""
import argparse
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

SKIP = {'.git', '.venv', '.venv-member4', '__pycache__', '.pytest_cache', '.ipynb_checkpoints'}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def separate_paths(repo, source, workspace):
    for existing in (repo, source):
        if workspace == existing or workspace.is_relative_to(existing) or existing.is_relative_to(workspace):
            raise ValueError('Workspace must be separate from repository and approved source')


def prepare(repo, source, workspace, python):
    repo, source = repo.resolve(strict=True), source.resolve(strict=True)
    workspace = workspace.resolve()
    separate_paths(repo, source, workspace)
    if (workspace/'project').exists() or (workspace/'config.json').exists():
        raise ValueError('Existing snapshot/config will not be overwritten; choose a fresh workspace')
    baseline = repo/'reports/member4/member4_protected_checksums.csv'
    with baseline.open(encoding='utf-8-sig', newline='') as f:
        protected = list(csv.DictReader(f))
    for row in protected:
        if sha(source/row['source_relative_path']) != row['sha256']:
            raise ValueError('Protected source changed: ' + row['source_relative_path'])
    listing = sorted(p for p in repo.rglob('*') if p.is_file() and not SKIP.intersection(p.relative_to(repo).parts))
    records = [(p.relative_to(repo).as_posix(), sha(p)) for p in listing]
    # Private caches and row-linked evidence are copied for local verification only.
    # Whole source measurement tables are not copied or parsed.
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace/'.gitignore').write_text('*\n', encoding='utf-8')
    shutil.copytree(repo, workspace/'project', ignore=shutil.ignore_patterns(*SKIP))
    for relative, expected in records:
        if sha(workspace/'project'/relative) != expected or sha(repo/relative) != expected:
            raise ValueError('Snapshot/original byte mismatch: ' + relative)
    (workspace/'evidence').mkdir(exist_ok=True)
    with (workspace/'evidence/snapshot_sha256.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(['relative_path', 'sha256']); w.writerows(records)
    config = {'project_root': str(workspace/'project'), 'source_root': str(source),
              'original_repository': str(repo), 'python': str(python.resolve(strict=True)), 'timeout_seconds': 600}
    (workspace/'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    return {'snapshot_files': len(records), 'protected_files': len(protected), 'model_fits': 0,
            'final_test_evaluation': 'NOT STARTED'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--python', type=Path, default=Path(sys.executable))
    args = parser.parse_args()
    print(json.dumps(prepare(args.repo, args.source_root, args.workspace, args.python), indent=2))


if __name__ == '__main__':
    main()
