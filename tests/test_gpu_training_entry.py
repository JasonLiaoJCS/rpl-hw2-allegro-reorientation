import unittest
from hw2_dexhand import cli
from hw2_dexhand.student.gpu_training.train_mjwarp import normalize_train_args
from hw2_dexhand.student.gpu_training.train_checked import normalize_options


class GPUEntryTests(unittest.TestCase):
    def test_options_after_cell_and_override_parse_without_training(self):
        args=normalize_train_args(['train','multi/yaw_absolute','--config','x.yaml',
                                   'algo.num_envs=1024','--cfg','training.sim_backend=cpu'])
        parsed=cli._build_parser().parse_args(args)
        self.assertEqual(parsed.task,'multi/yaw_absolute')
        self.assertEqual(parsed.config,'x.yaml')
        self.assertTrue(parsed.cfg)
        self.assertEqual(parsed.overrides,['algo.num_envs=1024','training.sim_backend=mjwarp'])
        cpu=cli._build_parser().parse_args(normalize_options(
            ['train','so3_absolute/cylinder','--config','x.yaml','training.device=cpu']))
        self.assertEqual(cpu.overrides,['training.device=cpu'])

    def test_missing_config_or_command_is_rejected(self):
        for args in ([],['eval','so3_absolute/ball'],['train','so3_absolute/ball','--config']):
            with self.assertRaises(SystemExit):normalize_train_args(args)


if __name__ == '__main__':
    unittest.main()
