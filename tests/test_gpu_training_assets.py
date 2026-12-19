import tempfile
from pathlib import Path
import unittest
from hw2_dexhand.student.gpu_training.setup_assets import build_copy, payloads


class GPUAssetTests(unittest.TestCase):
    def test_only_noslip_changes_and_cache_stays_at_source(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); source=root/'official'; source.mkdir()
            original=b'<mujoco>\r\n<option timestep=".002" noslip_iterations="5" noslip_tolerance="1e-8"/>\r\n</mujoco>'
            (source/'hand.xml').write_bytes(original)
            (source/'mesh.bin').write_bytes(b'unchanged')
            (source/'caches').mkdir(); (source/'caches/a.npy').write_bytes(b'cache')
            result=build_copy(source, root/'training')
            self.assertEqual((source/'hand.xml').read_bytes(), original)
            self.assertEqual((result/'hand.xml').read_bytes(), b'<mujoco>\n<option timestep=".002"/>\n</mujoco>')
            self.assertEqual((result/'mesh.bin').read_bytes(), b'unchanged')
            self.assertFalse((result/'caches').exists())
            self.assertEqual(build_copy(source,result),result)

    def test_refuses_overwriting_existing_different_assets(self):
        with tempfile.TemporaryDirectory() as folder:
            source=Path(folder)/'official'; source.mkdir(); (source/'x').write_bytes(b'a')
            dest=Path(folder)/'training'; dest.mkdir(); (dest/'x').write_bytes(b'valuable')
            with self.assertRaises(FileExistsError): build_copy(source,dest)
            self.assertEqual((dest/'x').read_bytes(), b'valuable')

    def test_refuses_official_tree_or_nested_destination(self):
        with tempfile.TemporaryDirectory() as folder:
            source=Path(folder)/'official'; source.mkdir()
            for dest in (source, source/'copy',source.parent):
                with self.assertRaises(ValueError): build_copy(source,dest)

    def test_existing_text_assets_accept_crlf_without_rewriting(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / 'official'
            mesh = Path('robots/allegro_hand/assets/ycb/056_tennis_ball/google_16k/nontextured.ply')
            (source / mesh).parent.mkdir(parents=True)
            ascii_ply = b'ply\nformat ascii 1.0\nend_header\n'
            (source / mesh).write_bytes(ascii_ply)
            dest = build_copy(source, Path(folder) / 'training')
            windows_ply = ascii_ply.replace(b'\n', b'\r\n')
            (dest / mesh).write_bytes(windows_ply)
            self.assertEqual(build_copy(source, dest), dest)
            self.assertEqual((dest / mesh).read_bytes(), windows_ply)
            (dest / mesh).write_bytes(windows_ply + b'different')
            with self.assertRaises(FileExistsError):
                build_copy(source, dest)

            binary_ply = b'ply\nformat binary_little_endian 1.0\nend_header\n\x00\r\n'
            (source / mesh).write_bytes(binary_ply)
            (dest / mesh).write_bytes(binary_ply.replace(b'\r\n', b'\n'))
            with self.assertRaises(FileExistsError):
                build_copy(source, dest)


if __name__ == '__main__':
    unittest.main()
