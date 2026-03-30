import argparse
import os


def str2bool(value):
    if isinstance(value, bool):
        return value

    normalized = value.strip().lower()
    if normalized in {'1', 'true', 't', 'yes', 'y'}:
        return True
    if normalized in {'0', 'false', 'f', 'no', 'n'}:
        return False
    raise argparse.ArgumentTypeError(f'Expected a boolean value, got {value!r}.')


def get_checkpoint_root(dataset, temporal_only=False):
    base_dir = os.path.join('.', 'checkpoints', dataset)
    if temporal_only:
        return os.path.join(base_dir, 'ablation_t_only')
    return base_dir


def list_checkpoint_files(checkpoint_dir):
    if not os.path.isdir(checkpoint_dir):
        return []
    return sorted(
        file_name for file_name in os.listdir(checkpoint_dir)
        if file_name.endswith('.p')
    )
