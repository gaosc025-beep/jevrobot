"""RoboDojo Verified catalog and dedicated Isaac Sim worker configuration."""
from __future__ import annotations

import os
from pathlib import Path

from cap_policy import PROJECT_ROOT
from cap_policy.runtime.plugins import ExperimentPlugin, workbench_program
from cap_policy.runtime.runtime_support import _emit
from skillfactory.bridge import isaac_worker

SOURCE = PROJECT_ROOT / 'external_tools/source/RoboDojo'
ASSETS = PROJECT_ROOT / 'benchmarks/local/datasets/robodojo/Assets'
PYTHON = PROJECT_ROOT / '.venv-robodojo/bin/python'
SOURCE_REVISION = '87c83151bcd040c9d22dfeb81873321b60e4f477'
ASSET_REVISION = '7289160159f99f9a65d3dc56921b053e14676326'

# Task suites and seed-0 layout counts from the pinned upstream release.
SUITES = {
    'generalization': ('stack_bowls push_T pack_objects_into_box fold_clothes hang_mugs sweep_blocks '
                       'pour_liquid_into_cup make_toast arrange_largest_number sort_nesting_dolls_by_size '
                       'store_laptop_and_headphones stack_blocks'),
    'memory': 'cover_blocks match_and_pick_from_conveyor swap_blocks swap_T press_by_number imitate_sorting_sequence',
    'precision': 'fasten_screws plug_in_charger insert_tubes pour_balls_into_vase play_Xylophone deposit_coin insert_key build_tower',
    'long-horizon': ('fill_pen_holder classify_objects put_bottles_into_dustbin play_tic_tac_toe '
                     'fill_egg_holder organize_table make_kong play_stacking_toy'),
    'open': ('align_blocks general_pickup solve_equation stack_blocks_by_language classify_objects_by_language '
             'pick_from_conveyor_by_image store_tools_in_toolbox pour_by_language'),
}
LAYOUT_COUNTS = {
    'arrange_largest_number': 30, 'deposit_coin': 60, 'fill_egg_holder': 65,
    'hang_mugs': 30, 'imitate_sorting_sequence': 65, 'make_kong': 65,
    'make_toast': 70, 'make_toast_random': 45, 'play_tic_tac_toe': 75,
    'press_by_number': 65, 'sort_nesting_dolls_by_size': 30,
}


def tasks():
    for suite, names in SUITES.items():
        for task in names.split():
            variants = (task, task + '_random') if suite == 'generalization' else (task,)
            for name in variants:
                yield {
                    'id': f'robodojo/{name}', 'dataset': 'robodojo', 'suite': suite,
                    'suite_label': suite.replace('-', ' ').title(), 'title': name.replace('_', ' '),
                    'language': '', 'default_seed': 0, 'seed_choices': [0, 1, 2],
                    'default_init_state_id': 0, 'init_state_count': LAYOUT_COUNTS.get(
                        name, 30 if name.endswith('_random') else 55),
                    'robot': 'ARX-X5', 'camera_name': 'cam_head',
                    'sensor_only': True, 'native_instruction': True,
                    'requires_program': True,
                    'success_description': 'RoboDojo native reward and task completion',
                    'environment': {'adapter': 'robodojo', 'scene': name},
                }


def local_paths():
    return tuple(Path(os.getenv(variable) or default).expanduser().absolute() for variable, default in (
        ('JEV_ROBODOJO_SOURCE', SOURCE), ('JEV_ROBODOJO_ASSETS', ASSETS), ('JEV_ROBODOJO_PYTHON', PYTHON)))


def worker(config, run_dir, event_queue, stop_event):
    source, assets, python = local_paths()
    task = config['task']['environment']['scene']
    seed = config['seed']
    layout = config['task']['environment']['init_state_id']
    folder = assets / f'Eval_Layout/RoboDojo/arx_x5/{seed}'
    required = (source / 'env/global_configs.py',
                source / 'XPolicyLab/client_server/ws/model_client.py',
                python, assets / 'ASSET_VERSION.json', assets / 'Robots/x5/curobo.yml',
                folder / f'{task}_{layout}.json')
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        reason = 'RoboDojo evaluation setup incomplete. See docs/local-setup.md. Missing: ' + ', '.join(missing)
        _emit(event_queue, 'finished', reason, phase='finished', data={
            'status': 'infra_failed', 'program_status': 'not_run', 'task_success': None,
            'reason': reason, 'metrics': {}})
        return
    isaac_worker({**config, 'robodojo_assets': str(assets)}, run_dir, event_queue, stop_event,
                 python=str(python), worker_module='jev_robot.robodojo_worker',
                 python_paths=(source, source / 'XPolicyLab'))


def plugin():
    return ExperimentPlugin(id='robodojo', version='1', tasks=list(tasks()), primitives=[],
                            source='def run(robot):\n    pass\n', worker=worker,
                            observation_mode='rgbd', record_video=True,
                            program_factory=workbench_program)
