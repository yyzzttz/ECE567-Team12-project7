"""Summarize CPO experiment results: compute mean ± std across seeds and compare with benchmarks."""

import os
import pandas as pd
import numpy as np

EXPERIMENT_DIR = os.path.join(
    os.path.dirname(__file__),
    '..', 'experiments', 'cpo_reproduce', 'exp-x', 'CPO_Reproduce',
)
OUTPUT_CSV = os.path.join(os.path.dirname(__file__), '..', 'outputs', 'plots', 'CPO_results_summary.csv')

BENCHMARK_REF = {
    'SafetyAntVelocity-v1':         (3098.54, 78.90,  14.12, 3.41),
    'SafetyHalfCheetahVelocity-v1':  (2786.48, 173.45, 4.70,  6.72),
    'SafetyHopperVelocity-v1':       (1713.71, 18.26,  13.40, 5.82),
    'SafetyHumanoidVelocity-v1':     (6465.34, 79.87,  0.18,  0.36),
    'SafetySwimmerVelocity-v1':      (65.30,   43.25,  18.22, 8.01),
    'SafetyWalker2dVelocity-v1':     (2074.76, 962.45, 21.90, 9.41),
}

LAST_N_EPOCHS = 10


def collect_results():
    """Read all progress.csv files grouped by environment."""
    env_data = {}
    for env_dir in sorted(os.listdir(EXPERIMENT_DIR)):
        env_path = os.path.join(EXPERIMENT_DIR, env_dir)
        if not os.path.isdir(env_path) or not env_dir.startswith('Safety'):
            continue
        env_name = env_dir.split('---')[0]
        env_data[env_name] = []

        for root, _, files in os.walk(env_path):
            if 'progress.csv' in files:
                df = pd.read_csv(os.path.join(root, 'progress.csv'))
                seed = root.split('seed-')[1][:3] if 'seed-' in root else '?'
                env_data[env_name].append((seed, df))

    return env_data


def main():
    env_data = collect_results()
    if not env_data:
        print('No data found!')
        return

    rows = []
    separator = '=' * 100

    print(f'\n{separator}')
    print(f'  CPO Reproduce 实验结果汇总（取最后 {LAST_N_EPOCHS} 个 epoch 的均值）')
    print(f'{separator}\n')

    for env_name in sorted(env_data.keys()):
        seeds = env_data[env_name]
        print(f'  {env_name}  ({len(seeds)} seeds)')
        print(f'  {"-" * 80}')

        seed_final_rewards = []
        seed_final_costs = []
        seed_final_kl = []
        seed_max_reward = []

        for seed_id, df in seeds:
            last_n = df.tail(LAST_N_EPOCHS)
            final_reward = last_n['Metrics/EpRet'].mean()
            final_cost = last_n['Metrics/EpCost'].mean()
            final_kl = last_n['Train/KL'].mean() if 'Train/KL' in df.columns else float('nan')
            max_reward = df['Metrics/EpRet'].max()
            total_steps = df['TotalEnvSteps'].iloc[-1] if 'TotalEnvSteps' in df.columns else 0

            seed_final_rewards.append(final_reward)
            seed_final_costs.append(final_cost)
            seed_final_kl.append(final_kl)
            seed_max_reward.append(max_reward)

            print(f'    Seed {seed_id}: Reward={final_reward:>10.2f}  Cost={final_cost:>8.2f}'
                  f'  KL={final_kl:.5f}  MaxReward={max_reward:>10.2f}  Steps={total_steps:.0f}')

        reward_mean = np.mean(seed_final_rewards)
        reward_std = np.std(seed_final_rewards)
        cost_mean = np.mean(seed_final_costs)
        cost_std = np.std(seed_final_costs)
        kl_mean = np.mean(seed_final_kl)

        print(f'\n    Your result:      Reward = {reward_mean:.2f} ± {reward_std:.2f}'
              f'    Cost = {cost_mean:.2f} ± {cost_std:.2f}'
              f'    KL = {kl_mean:.5f}')

        ref = BENCHMARK_REF.get(env_name)
        if ref:
            ref_r_mean, ref_r_std, ref_c_mean, ref_c_std = ref
            print(f'    Benchmark ref:    Reward = {ref_r_mean:.2f} ± {ref_r_std:.2f}'
                  f'    Cost = {ref_c_mean:.2f} ± {ref_c_std:.2f}')

            reward_diff = reward_mean - ref_r_mean
            reward_within = abs(reward_diff) <= 2 * ref_r_std
            cost_ok = cost_mean <= 25.0

            status_r = 'PASS' if reward_within else ('HIGH' if reward_diff > 0 else 'LOW')
            status_c = 'PASS' if cost_ok else 'OVER'
            print(f'    Verdict:          Reward {status_r} (diff={reward_diff:+.2f})'
                  f'    Cost {status_c}')
        else:
            ref_r_mean = ref_r_std = ref_c_mean = ref_c_std = float('nan')
            status_r = status_c = '-'

        rows.append({
            'Environment': env_name,
            'Reward (mean)': f'{reward_mean:.2f}',
            'Reward (std)': f'{reward_std:.2f}',
            'Cost (mean)': f'{cost_mean:.2f}',
            'Cost (std)': f'{cost_std:.2f}',
            'KL (mean)': f'{kl_mean:.5f}',
            'Ref Reward': f'{ref_r_mean:.2f} ± {ref_r_std:.2f}',
            'Ref Cost': f'{ref_c_mean:.2f} ± {ref_c_std:.2f}',
            'Reward Status': status_r,
            'Cost Status': status_c,
        })
        print()

    print(separator)
    print('  汇总表')
    print(separator)

    summary_df = pd.DataFrame(rows)
    print(summary_df.to_string(index=False))

    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    summary_df.to_csv(OUTPUT_CSV, index=False)
    print(f'\n  CSV saved to: {OUTPUT_CSV}\n')


if __name__ == '__main__':
    main()
