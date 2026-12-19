import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch
from scripts import p3_dagger_pipeline as pipeline


class DaggerPipelineTests(unittest.TestCase):
    def test_original_defaults_are_preserved(self):
        args=pipeline.parse_args(['--output','unused'])
        self.assertEqual(args.teacher,'runs/research/p3g_teacher_research/model_999.pt')
        self.assertEqual(args.initial_student,'models/p3_rma_v2.pt')
        self.assertEqual(args.seed,1)
        self.assertEqual(args.action_target,'raw')

    def test_custom_pair_and_seed_reach_distillation_and_metadata(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); teachers=root/'teacher'; teachers.mkdir()
            teacher=teachers/'model_007.pt'; teacher.write_bytes(b'expert')
            initial=root/'initial.pt'
            torch.save({'infos':{'dataset_metadata':{'teacher_sha256':hashlib.sha256(teacher.read_bytes()).hexdigest()}}},initial)
            out=root/'output'
            def train(argv):
                destination=Path(argv[argv.index('--output')+1])/'round_007/best.pt'
                destination.parent.mkdir(parents=True); destination.write_bytes(b'policy')
            with patch.object(pipeline,'distill',side_effect=train) as distill:
                pipeline.main(['--output',str(out),'--teacher',str(teachers),'--initial-student',str(initial),
                               '--seed','2','--action-target','clipped'])
            argv=distill.call_args.args[0]
            self.assertEqual(argv[argv.index('--teacher')+1],str(teacher))
            self.assertEqual(argv[argv.index('--student')+1],str(initial))
            self.assertEqual(argv[argv.index('--seed')+1],'2')
            self.assertEqual(argv[argv.index('--action-target')+1],'clipped')
            metadata=json.loads((out/'pipeline.json').read_text())
            self.assertEqual(metadata['adaptation']['seed'],2)
            self.assertEqual(metadata['adaptation']['action_target'],'clipped')
            self.assertEqual(metadata['state'],'finished')

    def test_mismatched_teacher_student_pair_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); teacher=root/'model_001.pt'; teacher.write_bytes(b'new expert')
            initial=root/'initial.pt'; torch.save({'infos':{'dataset_metadata':{'teacher_sha256':'different'}}},initial)
            with patch.object(pipeline,'distill') as distill:
                with self.assertRaisesRegex(ValueError,'different teacher'):
                    pipeline.main(['--output',str(root/'out'),'--teacher',str(teacher),'--initial-student',str(initial)])
            distill.assert_not_called()
            self.assertFalse((root/'out').exists())
