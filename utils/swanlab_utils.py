from typing import Optional

from utils.cli import str2bool


class SwanLabLogger:
    def __init__(self, module=None, run=None):
        self.module = module
        self.run = run

    @property
    def enabled(self):
        return self.module is not None

    def log(self, data, step=None):
        if self.enabled:
            self.module.log(data, step=step)

    def finish(self):
        if self.enabled and self.run is not None:
            self.run.finish()


def add_swanlab_args(parser):
    parser.add_argument('--use_swanlab', type=str2bool, default=True)
    parser.add_argument('--swanlab_project', type=str, default='MSRL')
    parser.add_argument('--swanlab_workspace', type=str, default=None)
    parser.add_argument('--swanlab_experiment_name', type=str, default=None)
    parser.add_argument('--swanlab_description', type=str, default=None)
    parser.add_argument('--swanlab_group', type=str, default=None)
    parser.add_argument('--swanlab_mode', type=str, default=None)
    parser.add_argument('--swanlab_logdir', type=str, default='swanlog')
    parser.add_argument('--swanlab_resume', type=str, default=None)
    parser.add_argument('--swanlab_run_id', type=str, default=None)


def _build_tags(args, job_type):
    tags = [args.dataset, job_type]
    tags.append('temporal-only' if getattr(args, 'temporal_only', False) else 'full-model')
    return tags


def _build_experiment_name(args, job_type):
    if args.swanlab_experiment_name:
        return args.swanlab_experiment_name
    suffix = 't-only' if getattr(args, 'temporal_only', False) else 'full'
    return f'{args.dataset}-{job_type}-{suffix}'


def _build_config(args):
    return {
        key: value for key, value in vars(args).items()
        if key not in {'swanlab_experiment_name', 'swanlab_description', 'swanlab_group'}
    }


def init_swanlab(args, job_type: str) -> SwanLabLogger:
    if not getattr(args, 'use_swanlab', False):
        return SwanLabLogger()

    try:
        import swanlab
    except ImportError as exc:
        raise ImportError(
            'SwanLab is enabled but not installed. Install it with `pip install swanlab`.'
        ) from exc

    run = swanlab.init(
        project=args.swanlab_project,
        workspace=args.swanlab_workspace,
        experiment_name=_build_experiment_name(args, job_type),
        description=args.swanlab_description,
        job_type=job_type,
        group=args.swanlab_group,
        tags=_build_tags(args, job_type),
        config=_build_config(args),
        logdir=args.swanlab_logdir,
        mode=args.swanlab_mode,
        id=args.swanlab_run_id,
        resume=args.swanlab_resume,
        reinit=True,
    )
    return SwanLabLogger(swanlab, run)
