import unittest
from pathlib import Path
from pinned_constraints import constraints
class TestConstraints(unittest.TestCase):
    def test_actual_locks(self):
        for name,n in [('requirements.lock',46),('requirements-ci.lock',69)]:
            result=constraints((Path(__file__).resolve().parent.parent/name).read_text())
            self.assertEqual(len(result.splitlines()),n)
            self.assertNotIn('--hash',result)
    def test_empty(self):
        with self.assertRaises(ValueError):constraints("#comment")
    def test_wrong_hash(self):
        with self.assertRaises(ValueError):constraints("pkg==1 --hash=sha256:0000")
    def test_nonexact(self):
        with self.assertRaises(ValueError):constraints("pkg>=1 --hash=sha256:"+'0'*64)
    def test_duplicate(self):
        with self.assertRaises(ValueError):constraints("Foo_bar==1 --hash=sha256:"+'0'*64+"\nfoo-bar==1 --hash=sha256:"+'1'*64)
    def test_option_rejected(self):
        with self.assertRaises(ValueError):constraints("pkg==1 --hash=sha256:"+'0'*64+" --extra-index-url elsewhere")
