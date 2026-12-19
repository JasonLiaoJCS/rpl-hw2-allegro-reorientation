"""Check the P3 research entry point without a simulator or checkpoint training."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from scripts import p3_rma_pipeline


class P3PipelineTests(unittest.TestCase):
    def test_cell_and_device_are_forwarded_and_teacher_gate_blocks_collection(self):
        cases = (
            ([], "adapt/yaw_absolute/ball", "cuda", 8.0, 0),
            (["--cell", "adapt/so3_absolute/ball", "--device", "cpu"],
             "adapt/so3_absolute/ball", "cpu", 8.0, 0),
            (["--cell", "adapt/so3_absolute/ball", "--device", "cpu"],
             "adapt/so3_absolute/ball", "cpu", 7.9, 3),
        )
        for flags, cell, device, goals, expected_exit in cases:
            with self.subTest(cell=cell, device=device, goals=goals), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                teacher = root / "model_999.pt"
                config = root / "overlay.yaml"
                output = root / "run"
                teacher.write_bytes(b"fixture")
                config.write_text("{}", encoding="utf-8")
                in_range = Mock()
                in_range.name = "in_range"
                public = [in_range]
                gate = Mock(error=None, metrics=Mock(goals_per_episode=goals))
                gate.to_dict.return_value = {}

                def distill(args):
                    model = Path(args[args.index("--output") + 1]) / "round_007/best.pt"
                    model.parent.mkdir(parents=True)
                    model.write_bytes(b"student fixture")

                student = Mock(error=None, challenges=[])
                student.to_dict.return_value = {}
                with patch.object(p3_rma_pipeline, "load_challenges", return_value=public), \
                     patch.object(p3_rma_pipeline, "evaluate_cell", side_effect=[gate, student]) as evaluate, \
                     patch.object(p3_rma_pipeline, "distill", side_effect=distill) as collect:
                    exit_code = p3_rma_pipeline.main(
                        ["--teacher", str(teacher), "--teacher-config", str(config),
                         "--student-config", str(config), "--output", str(output), *flags]
                    )
                self.assertEqual(exit_code, expected_exit)
                teacher_call = evaluate.call_args_list[0]
                self.assertEqual(teacher_call.args[0].key, cell)
                self.assertIs(teacher_call.kwargs["challenge"], in_range)
                self.assertTrue(teacher_call.kwargs["allow_privileged"])
                metadata = json.loads((output / "pipeline.json").read_text(encoding="utf-8"))
                self.assertEqual((metadata["cell"], metadata["adaptation_device"]), (cell, device))
                if expected_exit:
                    collect.assert_not_called()
                    self.assertEqual(evaluate.call_count, 1)
                    self.assertEqual(metadata["state"], "teacher_below_gate")
                else:
                    collect.assert_called_once()
                    args = collect.call_args.args[0]
                    self.assertEqual(args[args.index("--cell") + 1], cell)
                    self.assertEqual(args[args.index("--device") + 1], device)
                    self.assertNotIn("--sample-weight", args)
                    self.assertFalse(evaluate.call_args.kwargs["allow_privileged"])
                    self.assertEqual(evaluate.call_args.kwargs["challenges"], public)
                    self.assertEqual(evaluate.call_args.args[0].key, cell)
                    self.assertEqual(metadata["new_collection_samples"], 147456)
                    self.assertEqual(metadata["state"], "finished")
