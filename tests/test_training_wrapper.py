import unittest
from unittest.mock import patch

from hw2_dexhand import cli
from hw2_dexhand.student import layout
from hw2_dexhand.student.gpu_training import train_checked


class TrainingWrapperTests(unittest.TestCase):
    def test_valid_teacher_is_checked_then_forwarded(self):
        argv = ['train','--config','configs/p3_teacher.yaml','adapt/yaw_absolute/ball','algo.num_envs=16']
        with patch.object(cli,'main',return_value=0) as run:
            self.assertEqual(train_checked.checked_main(argv),0)
        run.assert_called_once_with(argv)

    def test_layout_failure_prevents_training(self):
        with patch.object(cli,'main') as run, patch.object(layout,'validate_teacher_layout',side_effect=ValueError('layout')):
            with self.assertRaisesRegex(ValueError,'layout'):
                train_checked.checked_main(['train','adapt/yaw_absolute/ball'])
        run.assert_not_called()
