"""Predeclared warm-start DAgger ablation; held-out rollouts never enter training."""
import argparse
import hashlib
import json
from pathlib import Path
import torch

from hw2_dexhand.student.distill import main as distill
from hw2_dexhand.eval.policy import resolve_checkpoint


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--action-delay-probability', type=float, default=0.)
    parser.add_argument('--action-target', choices=['raw','clipped'], default='raw')
    parser.add_argument('--sample-weight', choices=['none', 'heavy'], default='none')
    parser.add_argument('--sample-weight-gain', type=float, default=4.0)
    parser.add_argument('--teacher', default='runs/research/p3g_teacher_research/model_999.pt')
    parser.add_argument('--initial-student', default='models/p3_rma_v2.pt')
    parser.add_argument('--seed', type=int, default=1)
    args = parser.parse_args(argv)
    if not 0 <= args.action_delay_probability <= 1:
        parser.error('delay probability must be in [0,1]')
    if args.seed < 0:
        parser.error('seed must be nonnegative')
    return args


def main(argv=None):
    args = parse_args(argv)
    teacher = resolve_checkpoint(args.teacher)
    initial = resolve_checkpoint(args.initial_student)
    teacher_sha = hashlib.sha256(teacher.read_bytes()).hexdigest()
    recorded = (torch.load(initial,map_location='cpu',weights_only=False).get('infos') or {}).get('dataset_metadata', {}).get('teacher_sha256')
    if recorded is not None and recorded != teacher_sha:
        raise ValueError('Initial RMA student belongs to a different teacher; use the matching teacher/student pair')
    args.output.mkdir(parents=True, exist_ok=False)
    paths = {'teacher': str(teacher),
             'teacher_config': 'configs/p3_teacher.yaml', 'student_config': 'configs/p3_student.yaml',
             'initial_student': str(initial)}
    metadata = {'state': 'training', 'method': 'full-network warm-start DAgger',
                'inputs': {key: {'path': path, 'sha256': hashlib.sha256(Path(path).read_bytes()).hexdigest()}
                           for key, path in paths.items()},
                'adaptation': {'rounds': 8, 'steps': 576, 'num_envs': 32, 'epochs': 30,
                               'batch_size': 1024, 'seed': args.seed, 'action_target': args.action_target,
                               'action_delay_probability': args.action_delay_probability,
                               'sample_weight': args.sample_weight,
                               'sample_weight_gain': args.sample_weight_gain if args.sample_weight != 'none' else None},
                'new_collection_samples': 147456,
                'physics': 'Unchanged official P3 training ranges via compose_student',
                'evaluation_data_used_for_training': False,
                'comparison': 'Explicit teacher, initial student and seed; compare matched arms using recorded input hashes and adaptation parameters',
                'requested_inputs': {'teacher': args.teacher, 'initial_student': args.initial_student},
                'initial_teacher_alignment': 'matching recorded teacher hash' if recorded else 'no teacher hash recorded by initial policy',
                'sample_weight_note': 'Weights use sampled TRAINING-range mass only; simulated ranges are unchanged'}
    def save():
        (args.output / 'pipeline.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    save()
    try:
        distill(['dagger', '--cell', 'adapt/yaw_absolute/ball', '--teacher', paths['teacher'],
                 '--teacher-config', paths['teacher_config'], '--student-config', paths['student_config'],
                 '--student', paths['initial_student'], '--rounds', '8', '--steps', '576',
                 '--num-envs', '32', '--epochs', '30', '--batch-size', '1024', '--seed', str(args.seed),
                 '--device', 'cuda', '--action-target', args.action_target,
                 '--action-delay-probability', str(args.action_delay_probability),
                 '--sample-weight', args.sample_weight, '--sample-weight-gain', str(args.sample_weight_gain),
                 '--output', str(args.output / 'adaptation')])
        model = args.output / 'adaptation/round_007/best.pt'
        metadata.update(state='finished', checkpoint=str(model),
                        checkpoint_sha256=hashlib.sha256(model.read_bytes()).hexdigest())
    except Exception as exc:
        metadata.update(state='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        save()


if __name__ == '__main__':
    main()
