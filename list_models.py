#!/usr/bin/env python3
"""
Script to list all available trained models and their information.
"""

import os
import re
import csv
from datetime import datetime

def list_available_models(model_dir="sac_training_logs_v2_20250919_123558"):
    """List all available trained models with their information."""
    
    print("📋 Available Trained Models")
    print("=" * 50)
    
    if not os.path.exists(model_dir):
        print(f"❌ Model directory not found: {model_dir}")
        return
    
    # Find all model files
    model_files = []
    for file in os.listdir(model_dir):
        if file.startswith("sac_model_ep") and file.endswith(".zip"):
            model_files.append(file)
    
    if not model_files:
        print("❌ No model files found")
        return
    
    # Extract episode numbers and sort
    episodes = []
    for file in model_files:
        match = re.search(r"ep(\d+)\.zip$", file)
        if match:
            ep_num = int(match.group(1))
            episodes.append((ep_num, file))
    
    episodes.sort(key=lambda x: x[0])
    
    print(f"Found {len(episodes)} trained models:")
    print()
    
    # Display models
    for ep_num, filename in episodes:
        file_path = os.path.join(model_dir, filename)
        file_size = os.path.getsize(file_path) / (1024 * 1024)  # MB
        mod_time = datetime.fromtimestamp(os.path.getmtime(file_path))
        
        print(f"Episode {ep_num:4d}: {filename}")
        print(f"           Size: {file_size:.1f} MB")
        print(f"           Modified: {mod_time.strftime('%Y-%m-%d %H:%M:%S')}")
        print()
    
    # Check for VecNormalize stats
    vecnormalize_path = os.path.join(model_dir, "vecnormalize_stats.pkl")
    if os.path.exists(vecnormalize_path):
        vec_size = os.path.getsize(vecnormalize_path) / 1024  # KB
        vec_time = datetime.fromtimestamp(os.path.getmtime(vecnormalize_path))
        print(f"✓ VecNormalize stats available: {vecnormalize_path}")
        print(f"  Size: {vec_size:.1f} KB")
        print(f"  Modified: {vec_time.strftime('%Y-%m-%d %H:%M:%S')}")
    else:
        print("❌ VecNormalize stats not found")
    
    print()
    
    # Check for training log
    training_log_path = os.path.join(model_dir, "training_log.csv")
    if os.path.exists(training_log_path):
        print(f"✓ Training log available: {training_log_path}")
        try:
            with open(training_log_path, 'r') as f:
                reader = csv.DictReader(f)
                rows = list(reader)
                if rows:
                    print(f"  Total episodes logged: {len(rows)}")
                    last_ep = rows[-1]
                    print(f"  Last episode: {last_ep.get('episode', 'N/A')}")
                    print(f"  Last reward: {last_ep.get('episode_reward', 'N/A')}")
                    print(f"  Last distance: {last_ep.get('max_y_distance', 'N/A')}")
        except Exception as e:
            print(f"  Error reading training log: {e}")
    else:
        print("❌ Training log not found")
    
    print()
    
    # Recommendations
    print("💡 Recommendations:")
    if episodes:
        # Find models around episode 3500
        target_ep = 3500
        closest_ep = min(episodes, key=lambda x: abs(x[0] - target_ep))
        print(f"  - For episode ~{target_ep}: Use episode {closest_ep[0]} ({closest_ep[1]})")
        
        # Find latest model
        latest_ep = max(episodes, key=lambda x: x[0])
        print(f"  - Latest model: Episode {latest_ep[0]} ({latest_ep[1]})")
        
        # Find models in different ranges
        early_models = [ep for ep in episodes if ep[0] < 1000]
        mid_models = [ep for ep in episodes if 1000 <= ep[0] < 3000]
        late_models = [ep for ep in episodes if ep[0] >= 3000]
        
        if early_models:
            print(f"  - Early training: {len(early_models)} models (episodes < 1000)")
        if mid_models:
            print(f"  - Mid training: {len(mid_models)} models (episodes 1000-2999)")
        if late_models:
            print(f"  - Late training: {len(late_models)} models (episodes >= 3000)")

def main():
    """Main function."""
    list_available_models()

if __name__ == "__main__":
    main()

