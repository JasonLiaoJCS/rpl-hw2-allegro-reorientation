import unittest
from omegaconf import OmegaConf
from hw2_dexhand.eval.config import compose_student
from hw2_dexhand.eval.tasks import parse_cell
from hw2_dexhand.student.layout import validate_teacher_layout


class TeacherLayoutTests(unittest.TestCase):
    def config(self):
        return compose_student(parse_cell('adapt/yaw_absolute/ball'), 'configs/p3_teacher.yaml')

    def test_current_teacher_and_blind_student(self):
        validate_teacher_layout(self.config())
        validate_teacher_layout(compose_student(parse_cell('adapt/yaw_absolute/ball'), 'configs/p3_student.yaml'))

    def test_appended_critic_term_is_rejected_before_training(self):
        cfg = self.config()
        OmegaConf.set_struct(cfg, False)
        cfg.env.observations.critic.terms.velocity = {'func': 'example.velocity'}
        with self.assertRaisesRegex(ValueError, 'must end with'):
            validate_teacher_layout(cfg)

    def test_matching_public_velocity_can_precede_privileged_pair(self):
        cfg = self.config()
        OmegaConf.set_struct(cfg, False)
        terms = cfg.env.observations.critic.terms
        suffix = {name: OmegaConf.to_container(terms[name], resolve=True) for name in ('object_physics', 'hand_gains')}
        for name in suffix:
            del terms[name]
        term = {'func': 'example.velocity', 'history_length': 0}
        cfg.env.observations.policy.terms.velocity = term
        terms.velocity = term
        for name, value in suffix.items():
            terms[name] = value
        validate_teacher_layout(cfg)

    def test_stacked_privileged_term_is_rejected(self):
        cfg = self.config()
        cfg.env.observations.critic.terms.object_physics.history_length = 2
        with self.assertRaisesRegex(ValueError, 'unstacked'):
            validate_teacher_layout(cfg)
