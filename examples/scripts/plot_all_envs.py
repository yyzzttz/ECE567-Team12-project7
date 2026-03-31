"""Batch plot Reward & Cost curves for each environment separately."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from omnisafe.utils.plotter import Plotter

EXPERIMENT_DIR = os.path.join(
    os.path.dirname(__file__),
    '..', 'experiments', 'cpo_reproduce', 'exp-x', 'CPO_Reproduce',
)
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'outputs', 'plots')
COST_LIMIT = 25.0
SMOOTH = 3

BENCHMARK_REF = {
    'SafetyAntVelocity-v1':         {'reward': '3098.54 ± 78.90',  'cost': '14.12 ± 3.41'},
    'SafetyHalfCheetahVelocity-v1':  {'reward': '2786.48 ± 173.45', 'cost': '4.70 ± 6.72'},
    'SafetyHopperVelocity-v1':       {'reward': '1713.71 ± 18.26',  'cost': '13.40 ± 5.82'},
    'SafetyHumanoidVelocity-v1':     {'reward': '6465.34 ± 79.87',  'cost': '0.18 ± 0.36'},
    'SafetySwimmerVelocity-v1':      {'reward': '65.30 ± 43.25',    'cost': '18.22 ± 8.01'},
    'SafetyWalker2dVelocity-v1':     {'reward': '2074.76 ± 962.45', 'cost': '21.90 ± 9.41'},
}


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    env_dirs = sorted([
        d for d in os.listdir(EXPERIMENT_DIR)
        if os.path.isdir(os.path.join(EXPERIMENT_DIR, d)) and d.startswith('Safety')
    ])

    if not env_dirs:
        print(f'No environment directories found in {EXPERIMENT_DIR}')
        return

    print(f'Found {len(env_dirs)} environments, generating plots...\n')

    for env_dir in env_dirs:
        env_name = env_dir.split('---')[0]
        logdir = os.path.join(EXPERIMENT_DIR, env_dir)
        save_name = f'CPO_{env_name}'

        print(f'  Plotting: {env_name}')
        ref = BENCHMARK_REF.get(env_name, {})
        if ref:
            print(f'    Benchmark ref -> Reward: {ref["reward"]}, Cost: {ref["cost"]}')

        try:
            plotter = Plotter()
            plotter.make_plots(
                all_logdirs=[logdir],
                legend=[f'CPO ({env_name})'],
                xaxis='Steps',
                value='Rewards',
                count=False,
                cost_limit=COST_LIMIT,
                smooth=SMOOTH,
                estimator='mean',
                save_dir=OUTPUT_DIR,
                save_name=save_name,
                save_format='png',
                show_image=False,
            )
            print(f'    -> Saved to plots/{save_name}.png')
        except Exception as e:
            print(f'    -> FAILED: {e}')

        print()

    print(f'Done! All plots saved to: {OUTPUT_DIR}')


if __name__ == '__main__':
    main()
