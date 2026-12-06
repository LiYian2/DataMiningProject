"""Small-file archival checks; no real data, model or accelerator access."""
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from .calibration_archive import package_members, SERIALIZED_SUFFIXES, SMALL_SUFFIXES


class ArchiveChecks(unittest.TestCase):
    def test_scaler_stays_remote_with_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory).resolve();fit=root/'fits'/'fixture';fit.mkdir(parents=True)
            values={'scaler.pkl':b'serialized-scaler-fixture','scaler_parameters.json':b'{"mean":[0],"scale":[1]}','fit.json':b'{"fixture":true}',
                'best.pt':b'checkpoint-fixture','rng.pt':b'rng-fixture','scores.npy':b'array-fixture'}
            expected={}
            for name,data in values.items():
                path=fit/name;path.write_bytes(data);expected[str(path)]=hashlib.sha256(data).hexdigest()
            # The selector must not deserialize, read or copy the serialized bytes.
            with patch.object(Path,'read_bytes',side_effect=AssertionError('No bulk byte reading')):
                files,omitted=package_members(root,expected)
            self.assertEqual(set(files),{'package/fits/fixture/fit.json'})
            index={x['relative']:x for x in omitted}
            self.assertEqual(len(index),5)
            self.assertIn('package/fits/fixture/scaler_parameters.json',index)
            row=index['package/fits/fixture/scaler.pkl']
            self.assertEqual(row['remote_path'],str(fit/'scaler.pkl'))
            self.assertEqual(row['bytes'],len(values['scaler.pkl']))
            self.assertEqual(row['sha256'],expected[str(fit/'scaler.pkl')])
            self.assertIn('Serialized scaler/state retained remote',row['reason'])
            self.assertFalse(SERIALIZED_SUFFIXES & SMALL_SUFFIXES)

    def test_unbound_scaler_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory).resolve();(root/'scaler.pkl').write_bytes(b'fixture')
            with self.assertRaisesRegex(ValueError,'lacks final package identity'):
                package_members(root,{})

    def test_symlink_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory).resolve();(root/'original.json').write_bytes(b'{}')
            (root/'alias.json').symlink_to(root/'original.json')
            with self.assertRaisesRegex(ValueError,'must not contain symlinks'):
                package_members(root,{})


if __name__=='__main__':unittest.main()
