import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from omegaconf import OmegaConf
import torch

from hw2_dexhand.student.distill import supervised_action_targets
from scripts import p3_rma_pipeline


class ResearchGuardTests(unittest.TestCase):
    def test_clipped_labels_preserve_executed_teacher_command(self):
        cfg = OmegaConf.create({"env": {"actions": {"hand": {
            "_target_": "hw2_dexhand.tasks.allegro_inhand.terms.IntegratedJointPositionActionCfg"}}}})
        raw = torch.tensor([[-35., -0.2, 0.4, 23.]])
        clipped = supervised_action_targets(cfg, raw, "clipped")
        self.assertTrue(torch.equal(raw.clamp(-1, 1), clipped.clamp(-1, 1)))
        self.assertEqual(float(raw[0, 0]), -35.)  # no mutation of archived labels
        cfg.env.actions.hand._target_ = "unilab.AbsoluteAction"
        with self.assertRaisesRegex(ValueError, "integrated action"):
            supervised_action_targets(cfg, raw, "clipped")

    def test_teacher_gate_and_student_blindfold(self):
        for teacher_score in (0.5, 9.):
            with self.subTest(teacher_score=teacher_score), TemporaryDirectory() as temp:
                folder = Path(temp)
                teacher = folder / "teacher.pt"
                teacher.write_bytes(b"mock checkpoint")
                cfg = folder / "config.yaml"
                cfg.write_text("{}", encoding="utf-8")
                output = folder / "research"
                fake = SimpleNamespace(error=None, challenges=[],
                                       metrics=SimpleNamespace(goals_per_episode=teacher_score),
                                       to_dict=lambda: {"mock": True})
                def fake_distill(argv):
                    artifact = output / "adaptation" / "round_007" / "best.pt"
                    artifact.parent.mkdir(parents=True)
                    artifact.write_bytes(b"mock student")
                argv = ["pipeline", "--teacher", str(teacher), "--teacher-config", str(cfg),
                        "--student-config", str(cfg), "--output", str(output)]
                with patch("sys.argv", argv), patch.object(p3_rma_pipeline, "evaluate_cell", return_value=fake) as evaluate, \
                     patch.object(p3_rma_pipeline, "distill", side_effect=fake_distill) as train:
                    code = p3_rma_pipeline.main()
                first = evaluate.call_args_list[0].kwargs
                self.assertTrue(first["allow_privileged"])
                self.assertEqual(first["challenge"].name, "in_range")
                state = json.loads((output / "pipeline.json").read_text())["state"]
                if teacher_score < 8:
                    train.assert_not_called()
                    self.assertEqual(state, "teacher_below_gate")
                    self.assertEqual(code, 3)
                else:
                    self.assertFalse(evaluate.call_args_list[1].kwargs["allow_privileged"])
                    self.assertNotIn("--challenge", train.call_args.args[0])
                    self.assertEqual(state, "finished")
                    self.assertEqual(code, 0)


if __name__ == "__main__":
    unittest.main()
