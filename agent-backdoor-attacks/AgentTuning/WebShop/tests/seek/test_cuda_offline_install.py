import sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[5]/'scripts/seek'))
from install_isolated_cuda_environment import preflight_authorization,run,validate_stage

class InstallTests(unittest.TestCase):
    def test_denial_before_file_validation(self):
        with patch('install_isolated_cuda_environment.validate_stage',side_effect=AssertionError('read stage')):
            with self.assertRaisesRegex(ValueError,'not_authorized'):run('/unused','/unused',False)
    def test_existing_prefix_preserved(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError,'prefix_exists'):preflight_authorization(True,Path(d))
    def test_dangling_symlink_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'env';p.symlink_to(Path(d)/'absent')
            with self.assertRaisesRegex(ValueError,'prefix_exists'):preflight_authorization(True,p)
    def test_changed_lock_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d)/'requirements.lock.txt').write_text('changed')
            with self.assertRaisesRegex(ValueError,'reviewed_bytes_changed'):validate_stage(d)
