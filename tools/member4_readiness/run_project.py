"""Guarded readiness runner. No training or final-test execution is enabled."""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STAGES = {
    'preflight': 'READY: paths, package pins, source hashes and snapshot bytes',
    'tests': 'READY: focused synthetic/leakage checks; no scientific model training',
    'verify': 'READY: saved-output verification only',
    'preprocess': 'BLOCKED: raw data absent; whole-cohort preprocessing needs separate approved scope',
    'modeling': 'BLOCKED: notebook provenance unresolved; audit/split-generation cells require separation',
    'feature-groups': 'BLOCKED: legacy relative-path scripts need a development-only adapter',
    'explainability': 'PREPARED: audited existing commands; recomputation disabled in readiness phase',
    'participant-summaries': 'PREPARED: existing development loader; recomputation disabled in readiness phase',
    'clustering': 'BLOCKED FOR RECOMPUTE: absolute-path freezes require a new, explicit run lineage',
    'final-test': 'LOCKED: no execution path exists in this runner',
}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_config(path):
    c = json.loads(Path(path).read_text(encoding='utf-8'))
    for key in ['project_root', 'source_root', 'original_repository', 'python']:
        c[key] = str(Path(c[key]).resolve(strict=True))
    if Path(c['project_root']) in {Path(c['source_root']), Path(c['original_repository'])}:
        raise ValueError('Project must be an isolated copy')
    return c


def verify_snapshot(c):
    with (ROOT / 'evidence/snapshot_sha256.csv').open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key in ['project_root', 'original_repository']:
            p = Path(c[key]) / row['relative_path']
            if not p.is_file() or digest(p) != row['sha256']:
                raise ValueError('Snapshot/original changed: ' + str(p))
    return len(rows)


def execute(c, args, log):
    env = os.environ.copy()
    env['MEMBER4_SOURCE_ROOT'] = c['source_root']
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    command = [c['python'], '-B', *args]
    log.write(json.dumps({'command': command, 'cwd': c['project_root']}) + '\n'); log.flush()
    # Capture child output to a private log. No shell evaluation or arbitrary command flag.
    result = subprocess.run(command, cwd=c['project_root'], env=env, stdout=log, stderr=subprocess.STDOUT,
                            timeout=c.get('timeout_seconds', 600), check=False)
    log.flush()
    if result.returncode:
        raise RuntimeError('Stage failed with exit code ' + str(result.returncode))


def preflight(c, log):
    for dataset in ['shanghai', 'cgmacros']:
        for relative in [f'data/processed/{dataset}_ml_ready.csv', f'reports/data_audit/{dataset}_final_feature_list.csv',
                         f'reports/modeling/{dataset}_split.csv', f'reports/modeling/{dataset}_development_folds.csv',
                         f'models/{dataset}_ridge_pipeline.joblib']:
            if not (Path(c['source_root']) / relative).is_file():
                raise FileNotFoundError(relative)
    protected = Path(c['project_root']) / 'reports/member4/member4_protected_checksums.csv'
    with protected.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        if digest(Path(c['source_root']) / row['source_relative_path']) != row['sha256']:
            raise ValueError('Protected source hash mismatch: ' + row['source_relative_path'])
    probe = '''import importlib.metadata as m,json,sys
from pathlib import Path
pins={}
for line in Path('notebooks/member4/requirements-member4.txt').read_text().splitlines():
 if '==' in line and not line.startswith('#'):
  name,version=line.strip().split('==');pins[name]=(version,m.version(name))
print(json.dumps({'python':sys.version,'pins':pins},indent=2))
assert all(a==b for a,b in pins.values()), 'Package pins differ'
'''
    execute(c, ['-c', probe], log)
    execute(c, ['-m', 'pip', 'check'], log)
    return {'protected_files': len(rows), 'snapshot_files': verify_snapshot(c)}


def main(argv=None):
    global ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, help='Private prepared reproduction workspace outside the repository')
    parser.add_argument('--config', type=Path)
    parser.add_argument('--stage', choices=['all', *STAGES], default='all')
    parser.add_argument('--plan', action='store_true', help='Show readiness without running stages')
    parser.add_argument('--verify-only', action='store_true', help='Run preflight, tests and saved verification only')
    args = parser.parse_args(argv)
    if args.plan:
        print(json.dumps(STAGES, indent=2)); return 0
    selected = ['preflight', 'tests', 'verify'] if args.stage == 'all' else [args.stage]
    if args.stage == 'all' and not args.verify_only:
        parser.error('No implicit run-all: specify --verify-only or an explicit ready stage')
    if any(s not in ['preflight', 'tests', 'verify'] for s in selected):
        parser.error(STAGES[args.stage] + '; no training/final-test execution is permitted in readiness phase')
    if args.workspace is None:
        parser.error('--workspace is required for executable stages')
    ROOT = args.workspace.resolve(strict=True)
    checkout = Path(__file__).resolve().parents[2]
    if ROOT == checkout or ROOT.is_relative_to(checkout):
        parser.error('Workspace and logs must remain outside the repository')
    args.config = args.config or ROOT / 'config.json'
    logs = ROOT / 'logs'; logs.mkdir(exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    record = {'run_id': stamp, 'stages': [], 'scientific_model_fits': 0, 'final_test_evaluation': 'NOT STARTED'}
    stage = None
    path = None
    try:
        c = read_config(args.config)
        verify_snapshot(c)
        for stage in selected:
            started = time.monotonic()
            path = logs / f'{stamp}-{stage}.log'
            with path.open('w', encoding='utf-8') as log:
                if stage == 'preflight': details = preflight(c, log)
                elif stage == 'tests':
                    execute(c, ['-m', 'unittest', 'discover', '-s', 'notebooks/member4', '-p', 'test_*.py'], log); details = {}
                else:
                    execute(c, ['notebooks/member4/finalize_member4.py', '--source-root', c['source_root'], '--verify-only'], log); details = {}
            verify_snapshot(c)
            record['stages'].append({'stage': stage, 'status': 'PASS', 'seconds': round(time.monotonic()-started, 3), 'log': str(path), **details})
            print(stage + ': PASS (' + str(path) + ')')
        record['status'] = 'PASS'
    except Exception as error:
        record['status'] = 'FAIL'; record['error'] = str(error)
        record['failed_stage'] = stage
        record['failure_log'] = str(path) if path else None
        print('FAIL: ' + str(error), file=sys.stderr)
    finally:
        (logs / f'{stamp}-summary.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    return 0 if record['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
