import pandas as pd
import numpy as np

# Read the training log
df = pd.read_csv('sac_training_logs_v2_20250919_123558/training_log.csv')

print("="*80)
print("COMPLETE TRAINING ANALYSIS - SAC UAV Navigation")
print("="*80)

# Basic stats
print(f"\n{'OVERALL STATISTICS':-^80}")
print(f"Total Episodes Trained: {len(df)}")
print(f"Total Timesteps: {df['total_steps'].max():,}")

# Max distance
max_dist = df['max_y_distance'].max()
best_idx = df['max_y_distance'].idxmax()
best_ep = df.loc[best_idx]
print(f"\nMaximum Y Distance Achieved: {max_dist:.2f} meters")
print(f"  - Episode: {int(best_ep['episode'])}")
print(f"  - Reward: {best_ep['episode_reward']:.2f}")
print(f"  - Episode Length: {int(best_ep['episode_length'])} steps")
print(f"  - Checkpoints: {best_ep['checkpoints_reached']}")

# Best reward
best_reward = df['episode_reward'].max()
best_reward_idx = df['episode_reward'].idxmax()
best_reward_ep = df.loc[best_reward_idx]
print(f"\nBest Episode Reward: {best_reward:.2f}")
print(f"  - Episode: {int(best_reward_ep['episode'])}")
print(f"  - Max Y: {best_reward_ep['max_y_distance']:.2f}m")

# Success metrics
goal_reached = (df['termination_reason'] == 'goal_reached').sum()
success_rate = goal_reached / len(df) * 100
print(f"\n{'GOAL ACHIEVEMENT':-^80}")
print(f"Episodes Reaching Goal: {goal_reached} / {len(df)}")
print(f"Overall Success Rate: {success_rate:.2f}%")

# Distance milestones
milestones = [15, 20, 25, 30]
print(f"\n{'DISTANCE MILESTONES':-^80}")
for m in milestones:
    count = (df['max_y_distance'] >= m).sum()
    rate = count / len(df) * 100
    print(f"Episodes reaching {m}m: {count} ({rate:.2f}%)")

# Training progression
print(f"\n{'TRAINING PROGRESSION':-^80}")
phases = [
    ("First 1000", df.head(1000)),
    ("Middle 1000", df.iloc[len(df)//2 - 500:len(df)//2 + 500]),
    ("Final 1000", df.tail(1000)),
    ("Final 500", df.tail(500)),
]

for name, subset in phases:
    avg_y = subset['max_y_distance'].mean()
    avg_reward = subset['episode_reward'].mean()
    success = (subset['termination_reason'] == 'goal_reached').sum()
    success_pct = success / len(subset) * 100
    print(f"\n{name} Episodes:")
    print(f"  Avg Max Y: {avg_y:.2f}m")
    print(f"  Avg Reward: {avg_reward:.2f}")
    print(f"  Success Rate: {success_pct:.2f}% ({success}/{len(subset)})")
    print(f"  Max Y Reached: {subset['max_y_distance'].max():.2f}m")

# Termination reasons
print(f"\n{'TERMINATION REASONS (Overall)':-^80}")
term_counts = df['termination_reason'].value_counts()
for reason, count in term_counts.items():
    pct = count / len(df) * 100
    print(f"{reason:20s}: {count:5d} ({pct:5.2f}%)")

# Collision analysis
collision_eps = df[df['termination_reason'] == 'collision']
if len(collision_eps) > 0:
    print(f"\n{'COLLISION ANALYSIS':-^80}")
    print(f"Total Collision Episodes: {len(collision_eps)}")
    collision_types = collision_eps['collision_type'].value_counts()
    for ctype, count in collision_types.items():
        pct = count / len(collision_eps) * 100
        print(f"  {ctype:15s}: {count:5d} ({pct:5.2f}%)")

# Performance peaks
print(f"\n{'TOP 10 EPISODES BY MAX DISTANCE':-^80}")
top_dist = df.nlargest(10, 'max_y_distance')[['episode', 'max_y_distance', 'episode_reward', 'episode_length', 'termination_reason']]
print(top_dist.to_string(index=False))

print(f"\n{'TOP 10 EPISODES BY REWARD':-^80}")
top_reward = df.nlargest(10, 'episode_reward')[['episode', 'max_y_distance', 'episode_reward', 'episode_length', 'termination_reason']]
print(top_reward.to_string(index=False))

print("\n" + "="*80)
