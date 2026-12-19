"""Fail before constructing an RMA teacher with a reordered privileged suffix."""
from omegaconf import OmegaConf


def validate_teacher_layout(cfg):
    if str(OmegaConf.select(cfg, 'algo.actor.class_name', default='')) != 'hw2_dexhand.student.models.PrivilegedTeacherActor':
        return
    groups = OmegaConf.to_container(cfg.algo.obs_groups.actor, resolve=True)
    if groups != ['critic']:
        raise ValueError('Privileged teacher must consume only the critic group')
    critic = cfg.env.observations.critic
    terms = [(name, value) for name, value in critic.terms.items() if value is not None]
    if [name for name, _ in terms[-2:]] != ['object_physics', 'hand_gains']:
        raise ValueError('Teacher critic must end with object_physics, hand_gains; appended observations would corrupt the six-value physics suffix')
    expected = ('object_physics_priv', 'hand_gains_priv')
    for (_, term), function in zip(terms[-2:], expected):
        if str(term.func) != 'hw2_dexhand.tasks.allegro_inhand.terms.' + function or int(term.get('history_length', 0)) != 0:
            raise ValueError('Teacher physics suffix requires the original unstacked privileged terms')
    policy = cfg.env.observations.policy
    if not critic.get('concatenate_terms', False):
        raise ValueError('Teacher requires a concatenated critic observation')
    prefix = {name: OmegaConf.to_container(value, resolve=True) for name, value in terms[:-2]}
    observable = {name: OmegaConf.to_container(value, resolve=True) for name, value in policy.terms.items() if value is not None}
    if list(prefix) != list(observable) or prefix != observable:
        raise ValueError('Teacher critic prefix must exactly match the ordered legal policy terms')
