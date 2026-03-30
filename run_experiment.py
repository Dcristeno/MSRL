import argparse
import shlex
import subprocess
import sys

from utils.cli import str2bool


def parse_extra_args(raw_args):
    if not raw_args:
        return []
    return shlex.split(raw_args)


def build_stage_command(script_name, args, stage_name, extra_args):
    command = [args.python_executable, script_name, '--dataset', args.dataset]

    if args.gpu is not None:
        command.extend(['--gpu', str(args.gpu)])
    if args.temporal_only:
        command.extend(['--temporal_only', 'true'])

    if args.use_swanlab:
        command.extend(['--use_swanlab', 'true'])
        command.extend(['--swanlab_project', args.swanlab_project])
        if args.swanlab_workspace:
            command.extend(['--swanlab_workspace', args.swanlab_workspace])
        if args.swanlab_group:
            command.extend(['--swanlab_group', args.swanlab_group])
        if args.swanlab_mode:
            command.extend(['--swanlab_mode', args.swanlab_mode])
        if args.swanlab_logdir:
            command.extend(['--swanlab_logdir', args.swanlab_logdir])
        if args.swanlab_description:
            command.extend(['--swanlab_description', args.swanlab_description])

        experiment_name = args.swanlab_base_name or f'{args.dataset}-{"t-only" if args.temporal_only else "full"}'
        command.extend(['--swanlab_experiment_name', f'{experiment_name}-{stage_name}'])
    else:
        command.extend(['--use_swanlab', 'false'])

    command.extend(extra_args)
    return command


def run_stage(script_name, args, stage_name, extra_args):
    command = build_stage_command(script_name, args, stage_name, extra_args)
    print(f'[{stage_name}] running: {" ".join(shlex.quote(part) for part in command)}')
    completed = subprocess.run(command)
    if completed.returncode != 0:
        raise SystemExit(completed.returncode)


def main():
    parser = argparse.ArgumentParser(description='Run the full MSRL experiment pipeline with one command.')
    parser.add_argument('--dataset', default='eth', help='eth,hotel,univ,zara1,zara2,sdd')
    parser.add_argument('--gpu', type=int, default=None)
    parser.add_argument('--temporal_only', type=str2bool, default=False)

    parser.add_argument('--run_trainvae', type=str2bool, default=True)
    parser.add_argument('--run_trainsampler', type=str2bool, default=True)
    parser.add_argument('--run_test', type=str2bool, default=True)

    parser.add_argument('--python_executable', type=str, default=sys.executable)

    parser.add_argument('--use_swanlab', type=str2bool, default=True)
    parser.add_argument('--swanlab_project', type=str, default='MSRL')
    parser.add_argument('--swanlab_workspace', type=str, default=None)
    parser.add_argument('--swanlab_base_name', type=str, default=None)
    parser.add_argument('--swanlab_description', type=str, default=None)
    parser.add_argument('--swanlab_group', type=str, default=None)
    parser.add_argument('--swanlab_mode', type=str, default=None)
    parser.add_argument('--swanlab_logdir', type=str, default='swanlog')

    parser.add_argument('--trainvae_args', type=str, default='')
    parser.add_argument('--trainsampler_args', type=str, default='')
    parser.add_argument('--test_args', type=str, default='')

    args = parser.parse_args()

    if not any([args.run_trainvae, args.run_trainsampler, args.run_test]):
        raise SystemExit('Nothing to run. Set at least one of --run_trainvae/--run_trainsampler/--run_test to true.')

    if args.run_trainvae:
        run_stage('trainvae.py', args, 'train-vae', parse_extra_args(args.trainvae_args))
    if args.run_trainsampler:
        run_stage('trainsampler.py', args, 'train-sampler', parse_extra_args(args.trainsampler_args))
    if args.run_test:
        run_stage('test.py', args, 'test', parse_extra_args(args.test_args))


if __name__ == '__main__':
    main()
