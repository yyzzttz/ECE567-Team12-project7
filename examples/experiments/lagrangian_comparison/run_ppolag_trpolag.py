"""Teammate experiment: PPOLag & TRPOLag on SafetyPointGoal1-v0."""

import warnings

import torch

from omnisafe.common.experiment_grid import ExperimentGrid
from omnisafe.utils.exp_grid_tools import train


if __name__ == '__main__':
    eg = ExperimentGrid(exp_name='PPOLag_TRPOLag_PointGoal1')

    eg.add('algo', ['PPOLag', 'TRPOLag'])
    eg.add('env_id', ['SafetyPointGoal1-v0'])

    avaliable_gpus = list(range(torch.cuda.device_count()))
    gpu_id = None

    if gpu_id and not set(gpu_id).issubset(avaliable_gpus):
        warnings.warn('The GPU ID is not available, use CPU instead.', stacklevel=1)
        gpu_id = None

    eg.add('logger_cfgs:use_wandb', [False])
    eg.add('logger_cfgs:use_tensorboard', [True])
    eg.add('train_cfgs:vector_env_nums', [2])
    eg.add('train_cfgs:torch_threads', [1])
    eg.add('algo_cfgs:steps_per_epoch', [20000])
    eg.add('train_cfgs:total_steps', [3000000])
    eg.add('seed', [0, 1, 2])

    # 2 algorithms x 1 env x 3 seeds = 6 experiments, num_pool=2 for parallel
    eg.run(train, num_pool=2, gpu_id=gpu_id)

    eg.analyze(parameter='algo', values=None, compare_num=2, cost_limit=25)
    eg.render(num_episodes=1, render_mode='rgb_array', width=256, height=256)
    eg.evaluate(num_episodes=1)
