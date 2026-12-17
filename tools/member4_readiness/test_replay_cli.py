"""Check that replay cannot implicitly write inside the repository."""
import subprocess
import sys
import unittest
from pathlib import Path

SCRIPT=Path(__file__).with_name('replay_development.py')
REPO=SCRIPT.parents[2]


class ReplayCLI(unittest.TestCase):
    def test_workspace_is_required(self):
        result=subprocess.run([sys.executable,'-B',str(SCRIPT)],capture_output=True,text=True)
        self.assertEqual(result.returncode,2)
        self.assertIn('--workspace',result.stderr)

    def test_repository_output_is_rejected(self):
        result=subprocess.run([sys.executable,'-B',str(SCRIPT),'--workspace',str(REPO)],capture_output=True,text=True)
        self.assertEqual(result.returncode,2)
        self.assertIn('outside the repository',result.stderr)


if __name__=='__main__':unittest.main()
