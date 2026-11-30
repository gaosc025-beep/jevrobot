"""LIBERO task selection for the Waypoint workbench, without importing physics."""
from __future__ import annotations

from cap_policy.runtime.libero_benchmark import SUITES, tasks
from cap_policy.runtime.libero_pro import SUITES as PRO_SUITES
from cap_policy.runtime.plugins import ExperimentPlugin, workbench_program
from skillfactory.tools.integration import interface_context, tool_worker

SUITE_ALIASES = {suite.removeprefix('libero_'): suite for suite in SUITES}
SUITE_ALIASES.update(long='libero_10', libero_long='libero_10')
SUITE_CHOICES = (*SUITES, *PRO_SUITES, 'libero_pro', *SUITE_ALIASES, 'all')


def select_suites(suites=None, *, include_pro=False):
    """Default to all original suites; Jev can additionally expose PRO explicitly."""
    if isinstance(suites, str):
        suites = [suites]
    if not suites:
        return (*SUITES, *PRO_SUITES) if include_pro else SUITES
    selected = []
    for suite in suites:
        if suite == 'all':
            if len(suites) != 1:
                raise ValueError('LIBERO suite all cannot be combined with individual suites')
            return (*SUITES, *PRO_SUITES) if include_pro else SUITES
        if suite == 'libero_pro':
            selected.extend(name for name in PRO_SUITES if name not in selected)
            continue
        canonical = SUITE_ALIASES.get(suite, suite)
        if canonical not in (*SUITES, *PRO_SUITES):
            raise ValueError(f'Unknown LIBERO suite: {suite}; choose from {", ".join(SUITES)}')
        if canonical not in selected:
            selected.append(canonical)
    return tuple(selected)


def make_plugin(suites=None, *, include_pro=False):
    selected = select_suites(suites, include_pro=include_pro)
    entries = [task for task in tasks(include_pro=any(s in PRO_SUITES for s in selected))
               if task['suite'] in selected]
    missing = set(selected) - {task['suite'] for task in entries}
    if missing & set(PRO_SUITES):
        raise ValueError('LIBERO-PRO catalog is missing; run scripts/setup_libero_pro.py')
    if not entries:
        raise ValueError('LIBERO task catalog is missing; run scripts/setup_libero.py')
    for task in entries:
        task['dataset'] = 'libero'
    context = interface_context(wrist_rgb=True, wrist_rgbd=True)
    return ExperimentPlugin(
        id='milestone2_libero', version='1', tasks=entries, primitives=context['primitives'],
        source='def run(robot):\n    pass\n', worker=tool_worker,
        observation_mode='rgbd', record_video=True, program_factory=workbench_program)
