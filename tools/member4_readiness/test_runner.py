import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('runner', ROOT/'run_project.py')
runner = importlib.util.module_from_spec(spec); spec.loader.exec_module(runner)
prep_spec = importlib.util.spec_from_file_location('prepare', ROOT/'prepare_workspace.py')
prep = importlib.util.module_from_spec(prep_spec); prep_spec.loader.exec_module(prep)


class RunnerSafeguards(unittest.TestCase):
    def test_workspace_cannot_contain_or_overlap_inputs(self):
        repo, source = Path('/audit/repo'), Path('/audit/source')
        for workspace in [repo, repo/'copy', Path('/audit')]:
            with self.assertRaises(ValueError):
                prep.separate_paths(repo, source, workspace)

    def test_locked_stage_rejected_before_config_loading(self):
        p = subprocess.run([sys.executable, str(ROOT/'run_project.py'), '--stage', 'final-test'], capture_output=True, text=True)
        self.assertEqual(p.returncode, 2)
        self.assertIn('LOCKED', p.stderr)

    def test_implicit_all_rejected(self):
        p = subprocess.run([sys.executable, str(ROOT/'run_project.py')], capture_output=True, text=True)
        self.assertEqual(p.returncode, 2)
        self.assertIn('No implicit run-all', p.stderr)

    def test_tampered_snapshot_is_rejected(self):
        old = runner.ROOT
        with tempfile.TemporaryDirectory() as name:
            root = Path(name); (root/'evidence').mkdir(); (root/'copy').mkdir(); (root/'original').mkdir()
            (root/'copy/a').write_text('altered'); (root/'original/a').write_text('expected')
            digest = runner.digest(root/'original/a')
            (root/'evidence/snapshot_sha256.csv').write_text('relative_path,sha256\na,'+digest+'\n')
            try:
                runner.ROOT = root
                with self.assertRaisesRegex(ValueError, 'changed'):
                    runner.verify_snapshot({'project_root': str(root/'copy'), 'original_repository': str(root/'original')})
            finally: runner.ROOT = old

    def test_failed_child_stops_stage(self):
        with tempfile.TemporaryDirectory() as name:
            with (Path(name)/'log').open('w') as log:
                with self.assertRaisesRegex(RuntimeError, 'exit code 7'):
                    runner.execute({'python': sys.executable, 'source_root': name, 'project_root': name}, ['-c', 'raise SystemExit(7)'], log)

    def test_recompute_stage_cannot_bypass_with_verify_flag(self):
        p = subprocess.run([sys.executable, str(ROOT/'run_project.py'), '--stage', 'modeling', '--verify-only'], capture_output=True, text=True)
        self.assertEqual(p.returncode, 2)


if __name__ == '__main__': unittest.main()
