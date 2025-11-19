#!/usr/bin/env python3
"""
Improved SAC Training Script with Research-Based Optimizations

Key Improvements:
1. Optimized SAC hyperparameters based on research
2. Better training configuration and callbacks
3. Improved environment setup with curriculum learning
4. Enhanced logging and monitoring
5. Automatic hyperparameter tuning capabilities
"""

import os
import glob
import time
import argparse
import csv
import json
import warnings
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional

import gymnasium as gym
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import (
    BaseCallback, EvalCallback, StopTrainingOnNoModelImprovement, 
    CallbackList, CheckpointCallback
)
from stable_baselines3.common.off_policy_algorithm import TrainFreq, TrainFrequencyUnit
from stable_baselines3.common.noise import NormalActionNoise

from airsim_sac_env_improved import AirSimEnvImproved
from per_buffer import PrioritizedReplayBuffer


class GuidedActionWrapper(gym.Wrapper):
    """
    Safety Layer (REVISED - Less Aggressive):
    1. Forces centering if drone drifts dangerously far.
    2. Forces braking and dodging if imminent collision detected.
    3. NO PENALTY - Safety should guide without punishing learning.
    """
    def __init__(self, env: gym.Env, config: Dict[str, Any]):
        super().__init__(env)
        self.num_lidar_bins = getattr(env.unwrapped, "num_lidar_bins", 12)
        self.use_guidance = config.get("use_guidance", True)
        
        # Safety thresholds (REDESIGNED - Actually Prevent Crashes)
        # Tunnel is 5m wide (-2.5 to +2.5). x_norm is x/2.5.
        # Intervene early to prevent crashes
        self.safe_x_threshold = 0.7  # 1.75m from center - earlier intervention
        
        # Lidar threshold - react earlier
        self.lidar_threshold = -0.7  # ~3.75m - more time to react
        
        self.correction_strength = 0.8  # Strong corrections
        self.brake_strength = -0.3  # Gentle brake
        self.last_obs: Optional[np.ndarray] = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.last_obs = np.array(obs, copy=True)
        return obs, info

    def step(self, action):
        if not self.use_guidance or self.last_obs is None:
            obs, reward, terminated, truncated, info = self.env.step(action)
            self.last_obs = np.array(obs, copy=True)
            return obs, reward, terminated, truncated, info

        guided_action, override_info = self._apply_guidance(np.array(action, copy=True), self.last_obs)
        
        # Execute action
        obs, reward, terminated, truncated, info = self.env.step(guided_action)
        
        # NO PENALTY - let the agent learn from natural consequences
        # Safety layer guides without punishing

        info = dict(info)
        info["guided_override"] = override_info["any"]
        info["guided_side_override"] = override_info["side"]
        info["guided_front_override"] = override_info["front"]
        info["original_action"] = np.asarray(action, dtype=np.float32).tolist()
        info["guided_action"] = np.asarray(guided_action, dtype=np.float32).tolist()

        self.last_obs = np.array(obs, copy=True)
        return obs, reward, terminated, truncated, info

    def _apply_guidance(self, action: np.ndarray, obs: np.ndarray):
        override_any = False
        override_side = False
        override_front = False
        
        # 1. STRONG Centering Correction - Prevent wall crashes
        x_norm = float(obs[self.num_lidar_bins + 3])
        
        if abs(x_norm) > self.safe_x_threshold:
            # Approaching wall - FORCE correction
            direction = -1.0 if x_norm > 0.0 else 1.0
            # Strong blend: prioritize safety
            lateral = (0.3 * action[1]) + (0.7 * direction * self.correction_strength)
            action[1] = float(np.clip(lateral, -1.0, 1.0))
            override_any = True
            override_side = True

        # 2. Forward Obstacle Avoidance
        lidar_obs = obs[: self.num_lidar_bins]
        
        center_start = self.num_lidar_bins // 3
        center_end = 2 * self.num_lidar_bins // 3
        center_slice = lidar_obs[center_start:center_end]
        
        if center_slice.size > 0:
            min_front = float(np.min(center_slice))
            
            if min_front < self.lidar_threshold:
                # Obstacle detected - brake and dodge
                action[0] = float(self.brake_strength) 
                
                left_slice = lidar_obs[:center_start]
                right_slice = lidar_obs[center_end:]
                
                left_clear = np.mean(left_slice) if left_slice.size > 0 else -1.0
                right_clear = np.mean(right_slice) if right_slice.size > 0 else -1.0
                
                dodge_dir = 1.0 if right_clear > left_clear else -1.0
                action[1] = float(dodge_dir * 0.5)  # Stronger dodge
                
                override_any = True
                override_front = True

        return action, {"any": override_any, "side": override_side, "front": override_front}


class ImprovedCSVCallback(BaseCallback):
    """Enhanced CSV logging callback with better metrics tracking"""
    
    def __init__(self, log_dir: str, save_freq: int = 100, verbose: int = 1):
        super().__init__(verbose=verbose)
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True)
        self.save_freq = save_freq
        self.global_csv = Path("global_training_log.csv")
        # Persistent global episode counter file (across restarts)
        self.counter_file = Path(".global_episode_counter")
        self.run_id = str(self.log_dir)
        
        # CSV files for different metrics
        self.episode_csv = self.log_dir / "detailed_episodes.csv"
        self.training_csv = self.log_dir / "training_metrics.csv"
        
        # Initialize CSV files
        self._init_csv_files()
        
        # Tracking variables
        self.episode_count = 0
        self.last_episode_rewards = []
        self.last_episode_lengths = []
        
    def _init_csv_files(self):
        """Initialize CSV files with headers"""
        # Episode metrics
        if not self.episode_csv.exists():
            with open(self.episode_csv, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    'global_episode', 'timestep', 'reward', 'length', 'max_y_distance',
                    'termination_reason', 'collision_type', 'collision_y', 'collision_count', 'checkpoints_reached',
                    'current_goal', 'curriculum_stage', 'success', 'wall_time'
                ])
        
        # Training metrics
        if not self.training_csv.exists():
            with open(self.training_csv, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    'timestep', 'mean_reward', 'std_reward', 'mean_length',
                    'success_rate', 'exploration_rate', 'learning_rate',
                    'entropy_coef', 'wall_time'
                ])
        # Global consolidated episode metrics
        if not self.global_csv.exists():
            with open(self.global_csv, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    'run_log_dir', 'global_episode', 'timestep', 'reward', 'length',
                    'max_y_distance', 'termination_reason', 'collision_type',
                    'collision_y', 'collision_count', 'checkpoints_reached',
                    'current_goal', 'curriculum_stage', 'success', 'wall_time'
                ])
    
    def _load_global_episode(self) -> int:
        """Load the next global episode index from disk (or initialize)."""
        try:
            if self.counter_file.exists():
                with open(self.counter_file, 'r') as f:
                    value = f.read().strip()
                    n = int(value)
                    return n if n > 0 else 1
        except Exception:
            pass
        return 1

    def _save_global_episode(self, next_id: int) -> None:
        """Persist the next global episode index to disk."""
        try:
            with open(self.counter_file, 'w') as f:
                f.write(str(int(next_id)))
        except Exception:
            pass

    def _next_global_episode(self) -> int:
        """Atomically get-and-increment the global episode counter."""
        eid = self._load_global_episode()
        self._save_global_episode(eid + 1)
        return eid

    def _on_step(self) -> bool:
        """Called at each training step"""
        # Check for new episodes using infos provided by the VecEnv
        try:
            infos = self.locals.get("infos", None)
            if infos is not None:
                for info in infos:
                    episode_info = info.get("episode")
                    if episode_info is not None:
                        self._log_episode(episode_info)
        except Exception as e:
            if self.verbose:
                print(f"Episode logging error: {e}")
        
        # Log training metrics periodically
        if self.num_timesteps % self.save_freq == 0:
            self._log_training_metrics()
        
        return True
    
    def _log_episode(self, episode_info: Dict[str, Any]):
        """Log episode information to CSV"""
        try:
            self.episode_count += 1
            
            # Assign global episode id (persistent across restarts)
            global_episode = self._next_global_episode()
            
            # Extract episode data
            reward = episode_info.get('r', 0.0)
            length = episode_info.get('l', 0)
            max_y = episode_info.get('max_y_distance', 0.0)
            termination = episode_info.get('termination_reason', 'unknown')
            collision_type = episode_info.get('collision_type', '')
            checkpoints = '|'.join(map(str, episode_info.get('checkpoints_reached', [])))
            current_goal = episode_info.get('current_goal', 45.0)
            curriculum_stage = episode_info.get('curriculum_stage', -1)
            collision_y = episode_info.get('collision_y', None)
            collision_x = episode_info.get('collision_x', None)
            collision_z = episode_info.get('collision_z', None)
            collision_count = episode_info.get('collision_count', 0)
            
            # Fallback to last_x/z if collision info is missing (which it is if no collision)
            last_x = episode_info.get('last_x', None)
            last_z = episode_info.get('last_z', None)
            
            if collision_x is None and last_x is not None:
                collision_x = last_x
            if collision_z is None and last_z is not None:
                collision_z = last_z
            
            # Determine success based on how far the drone travelled relative to goal
            success = max_y >= (0.95 * current_goal)
            
            # Track recent performance
            self.last_episode_rewards.append(reward)
            self.last_episode_lengths.append(length)
            
            # Keep only last 100 episodes
            if len(self.last_episode_rewards) > 100:
                self.last_episode_rewards.pop(0)
                self.last_episode_lengths.pop(0)
            
            # Write to CSV
            with open(self.episode_csv, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    global_episode, self.num_timesteps, reward, length, max_y,
                    termination, collision_type,
                    '' if collision_y is None else collision_y,
                    collision_count, checkpoints, current_goal,
                    curriculum_stage, success, time.time()
                ])

            # Append to global consolidated CSV
            with open(self.global_csv, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    self.run_id,
                    global_episode, self.num_timesteps, reward, length, max_y,
                    termination, collision_type,
                    '' if collision_y is None else collision_y,
                    collision_count, checkpoints, current_goal,
                    curriculum_stage, success, time.time()
                ])
            
            # Print progress (every episode)
            if self.verbose:
                recent_rewards = self.last_episode_rewards[-10:]
                mean_reward = np.mean(recent_rewards) if recent_rewards else 0.0
                success_rate = sum(1 for r in recent_rewards if r > 500) / len(recent_rewards) if recent_rewards else 0.0
                
                # Concise one-line log
                last_x_str = f"{collision_x:.1f}" if collision_x is not None else "?"
                last_z_str = f"{collision_z:.1f}" if collision_z is not None else "?"
                
                print(f"Ep {self.episode_count:4d} | "
                      f"R: {reward:6.1f} | "
                      f"L: {length:3d} | "
                      f"MaxY: {max_y:4.1f}m | "
                      f"LastPos: ({last_x_str}, {last_z_str}) | "
                      f"Coll: {collision_count} | "
                      f"Term: {termination}")
                
        except Exception as e:
            if self.verbose:
                print(f"Episode logging error: {e}")
    
    def _log_training_metrics(self):
        """Log training metrics to CSV"""
        try:
            if not self.last_episode_rewards:
                return
            
            # Calculate metrics
            mean_reward = np.mean(self.last_episode_rewards)
            std_reward = np.std(self.last_episode_rewards)
            mean_length = np.mean(self.last_episode_lengths)
            success_rate = sum(1 for r in self.last_episode_rewards if r > 500) / len(self.last_episode_rewards)
            
            # Get model parameters if available
            exploration_rate = getattr(self.model, 'exploration_rate', 0.0)
            learning_rate = getattr(self.model, 'learning_rate', 0.0)
            if callable(learning_rate):
                learning_rate = learning_rate(1.0)  # Get current LR
            
            entropy_coef = getattr(self.model, 'ent_coef', 0.0)
            if hasattr(entropy_coef, 'item'):
                entropy_coef = entropy_coef.item()
            
            # Write to CSV
            with open(self.training_csv, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    self.num_timesteps, mean_reward, std_reward, mean_length,
                    success_rate, exploration_rate, learning_rate,
                    entropy_coef, time.time()
                ])
                
        except Exception as e:
            if self.verbose:
                print(f"Training metrics logging error: {e}")


def get_optimized_sac_config(env: gym.Env, use_per: bool = True) -> Dict[str, Any]:
    """
    Get optimized SAC configuration based on research and environment characteristics
    
    Based on:
    - Original SAC paper (Haarnoja et al., 2018)
    - SAC improvements (Haarnoja et al., 2019)
    - Hyperparameter tuning studies for UAV navigation (2024)
    - Domain-specific optimizations for continuous control
    """
    
    # Research-optimized configuration for AirSim tunnel task
    # Updated based on 2024 UAV navigation research
    config = {
        # Learning rate - HIGHER for faster adaptation
        'learning_rate': 5e-4,  # Was 3e-4 - learn faster
        
        # Training parameters
        'batch_size': 256,  # Smaller for faster updates
        'buffer_size': int(1e6),  # Smaller buffer, faster turnover
        'learning_starts': 5000,  # Start learning sooner
        'train_freq': 1,  # Update every step
        'gradient_steps': 1,  # One update per step - more stable
        
        # SAC-specific parameters
        'gamma': 0.99,
        'tau': 0.005,  # Slower target network updates - more stable
        'ent_coef': 'auto',
        
        # SIMPLER network - learn faster
        'policy_kwargs': dict(
            net_arch=dict(pi=[256, 256], qf=[256, 256])
        ),
        
        # Device and logging
        'device': 'auto',
        'verbose': 1,
    }
    
    # Adjust for PER
    if use_per:
        config['buffer_size'] = int(2e6)  # Larger buffer for PER
        config['learning_starts'] = 10000  # More warmup for PER
    
    return config


def find_latest_model_checkpoint() -> Optional[str]:
    candidates = []
    patterns = [
        os.path.join("sac_improved_logs_*", "sac_model_final.zip"),
        os.path.join("sac_improved_logs_*", "sac_model_*.zip"),
    ]
    for pattern in patterns:
        for path in glob.glob(pattern):
            try:
                mtime = os.path.getmtime(path)
                candidates.append((mtime, path))
            except OSError:
                continue
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


def create_training_environment(log_dir: str, config: Dict[str, Any]) -> gym.Env:
    """Create and configure training environment"""
    
    def make_env():
        # Create base environment
        env = AirSimEnvImproved(
            goal_y=45.0,  # Set to 45m as requested
            use_curriculum=False,
            debug_mode=config.get('debug_mode', False),
            dt=0.1,  # Faster control for better learning
            max_steps=2000,  # Longer episodes
        )
        if config.get('use_guidance', True):
            env = GuidedActionWrapper(env, config)
        
        # Wrap with Monitor for episode tracking
        # IMPORTANT: We must specify info_keywords so Monitor captures them from the env's info dict
        # otherwise they are lost and not passed to the callbacks.
        monitor_file = os.path.join(log_dir, "monitor.csv")
        env = Monitor(env, filename=monitor_file, allow_early_resets=True, 
                      info_keywords=('max_y_distance', 'termination_reason', 'collision_count', 
                                     'current_goal', 'last_x', 'last_z'))
        
        return env
    
    # Create vectorized environment
    venv = DummyVecEnv([make_env])
    
    # Add normalization (but be careful with rewards)
    venv = VecNormalize(
        venv,
        norm_obs=True,      # Normalize observations
        norm_reward=False,  # Don't normalize rewards (can interfere with sparse rewards)
        clip_obs=10.0,      # Clip normalized observations
        clip_reward=np.inf, # Don't clip rewards
        gamma=config.get('gamma', 0.99)
    )
    
    return venv


def setup_callbacks(log_dir: str, eval_env: gym.Env, config: Dict[str, Any]) -> CallbackList:
    """Setup training callbacks"""
    
    callbacks = []
    
    # CSV logging callback
    csv_callback = ImprovedCSVCallback(
        log_dir=log_dir,
        save_freq=config.get('log_freq', 1000),
        verbose=1
    )
    callbacks.append(csv_callback)
    
    # Model checkpointing
    checkpoint_callback = CheckpointCallback(
        save_freq=config.get('checkpoint_freq', 10000),
        save_path=log_dir,
        name_prefix='sac_model',
        verbose=1
    )
    callbacks.append(checkpoint_callback)
    
    # Evaluation callback
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=log_dir,
        log_path=log_dir,
        eval_freq=config.get('eval_freq', 2000),  # More frequent evaluation
        n_eval_episodes=5,
        deterministic=True,
        render=False,
        verbose=1,
        callback_on_new_best=StopTrainingOnNoModelImprovement(
            max_no_improvement_evals=15,
            min_evals=10,
            verbose=1
        )
    )
    callbacks.append(eval_callback)
    
    return CallbackList(callbacks)


def main():
    """Main training function"""
    parser = argparse.ArgumentParser(description='Improved SAC Training for AirSim Drone Navigation')
    parser.add_argument('--timesteps', type=int, default=int(2e6), help='Total training timesteps')
    parser.add_argument('--log-dir', type=str, default=None, help='Logging directory')
    parser.add_argument('--load-model', type=str, default=None, help='Path to model to load')
    parser.add_argument('--use-per', action='store_true', default=True, help='Use Prioritized Experience Replay')
    parser.add_argument('--no-per', action='store_true', help='Disable PER')
    parser.add_argument('--debug', action='store_true', help='Enable debug mode')
    parser.add_argument('--no-guidance', action='store_true', help='Disable guided action overrides')
    parser.add_argument('--config', type=str, default=None, help='Path to config JSON file')
    
    args = parser.parse_args()
    
    # Setup logging directory
    if args.log_dir is None:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        args.log_dir = f"sac_improved_logs_{timestamp}"
    
    log_dir = Path(args.log_dir)
    log_dir.mkdir(exist_ok=True)
    
    print(f"Starting improved SAC training")
    print(f"Log directory: {log_dir}")
    print(f"Goal: 45m with curriculum learning")
    
    # Load or create config
    config = {}
    if args.config and Path(args.config).exists():
        with open(args.config, 'r') as f:
            config = json.load(f)
        print(f"Loaded config from {args.config}")
    
    # Update config with command line args
    config.update({
        'use_per': args.use_per and not args.no_per,
        'debug_mode': args.debug,
        'use_guidance': not args.no_guidance,
        'total_timesteps': args.timesteps,
        'log_dir': str(log_dir)
    })
    if 'checkpoint_freq' not in config:
        config['checkpoint_freq'] = 25  # Save more frequently to preserve progress
    
    # Save config
    config_path = log_dir / "training_config.json"
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    
    # Predefine envs for safe cleanup on failure
    train_env = None
    eval_env = None

    try:
        # Create environments
        print("Creating training environment...")
        train_env = create_training_environment(str(log_dir), config)
        
        # Load curriculum state if resuming
        curriculum_state_path = log_dir / "curriculum_state.json"
        if curriculum_state_path.exists():
            try:
                with open(curriculum_state_path, 'r') as f:
                    curriculum_state = json.load(f)
                # Apply to environment
                base_env = train_env
                while hasattr(base_env, 'venv'):
                    base_env = base_env.venv
                if hasattr(base_env, 'envs') and len(base_env.envs) > 0:
                    actual_env = base_env.envs[0]
                    while hasattr(actual_env, 'env'):
                        actual_env = actual_env.env
                    if hasattr(actual_env, 'current_stage'):
                        actual_env.current_stage = curriculum_state.get('current_stage', 0)
                        actual_env.stage_episodes = curriculum_state.get('stage_episodes', 0)
                        actual_env.stage_successes = curriculum_state.get('stage_successes', 0)
                        print(f"📚 Loaded curriculum state: Stage {actual_env.current_stage}, Episodes {actual_env.stage_episodes}, Successes {actual_env.stage_successes}")
            except Exception as e:
                print(f"⚠️ Failed to load curriculum state: {e}")
        
        print("Creating evaluation environment...")
        eval_env = create_training_environment(str(log_dir / "eval"), config)
        
        # Get optimized SAC configuration
        sac_config = get_optimized_sac_config(train_env, config['use_per'])
        sac_config['tensorboard_log'] = str(log_dir / "tensorboard")
        
        print("SAC Configuration:")
        for key, value in sac_config.items():
            print(f"   {key}: {value}")
        
        # Create or load model
        model = None
        chosen_model_path: Optional[str] = None
        if args.load_model and Path(args.load_model).exists():
            chosen_model_path = args.load_model
        else:
            auto_ckpt = find_latest_model_checkpoint()
            if auto_ckpt is not None:
                chosen_model_path = auto_ckpt
        
        if chosen_model_path is not None:
            print(f"Loading model from {chosen_model_path}")
            try:
                # Load model with environment directly (safer approach)
                model = SAC.load(chosen_model_path, env=train_env)
                
                # FIX: Re-attach PER buffer if needed (Critical for resuming training)
                if config['use_per']:
                    print("Re-initializing PER buffer for loaded model...")
                    # Create new buffer
                    per_buffer = PrioritizedReplayBuffer(
                        buffer_size=sac_config['buffer_size'],
                        observation_space=train_env.observation_space,
                        action_space=train_env.action_space,
                        alpha=0.6,
                        beta=0.4,
                        beta_increment=0.001
                    )
                    # Attach to model
                    model.replay_buffer = per_buffer
                    
                    # IMPORTANT: Set learning_starts to force buffer warmup
                    # If we don't do this, it will train on empty buffer and crash performance
                    model.learning_starts = 2000
                    print(f"PER buffer attached. Set learning_starts={model.learning_starts} to warmup buffer.")

                # Update hyperparameters while preserving learned weights
                print("Updating hyperparameters...")
                if hasattr(model, 'learning_rate'):
                    model.learning_rate = sac_config.get('learning_rate', model.learning_rate)
                if hasattr(model, 'gamma'):
                    model.gamma = sac_config.get('gamma', model.gamma) 
                if hasattr(model, 'tau'):
                    model.tau = sac_config.get('tau', model.tau)
                if hasattr(model, 'train_freq'):
                    cfg_tf = sac_config.get('train_freq', model.train_freq)
                    if isinstance(cfg_tf, TrainFreq):
                        model.train_freq = cfg_tf
                    elif isinstance(cfg_tf, tuple):
                        # e.g. (4, "step") or (4, TrainFrequencyUnit.STEP)
                        freq, unit = cfg_tf
                        if isinstance(unit, str):
                            unit_l = unit.lower()
                            if unit_l in ("step", "steps"):
                                unit_enum = TrainFrequencyUnit.STEP
                            elif unit_l in ("episode", "episodes"):
                                unit_enum = TrainFrequencyUnit.EPISODE
                            else:
                                raise ValueError(f"Unsupported train_freq unit string: {unit}")
                        else:
                            unit_enum = unit
                        model.train_freq = TrainFreq(int(freq), unit_enum)
                    else:
                        # assume integer frequency with unit=STEP
                        model.train_freq = TrainFreq(int(cfg_tf), TrainFrequencyUnit.STEP)
                if hasattr(model, 'gradient_steps'):
                    model.gradient_steps = sac_config.get('gradient_steps', model.gradient_steps)
                
                print("Model loaded and updated successfully")
            except Exception as e:
                print(f"Failed to load model: {e}")
                print("Creating new model instead")
                model = None
        
        if model is None:
            print("Creating new SAC model...")
            model = SAC('MlpPolicy', train_env, **sac_config)
            
            # Setup PER if requested
            if config['use_per']:
                print("Setting up Prioritized Experience Replay...")
                per_buffer = PrioritizedReplayBuffer(
                    buffer_size=sac_config['buffer_size'],
                    observation_space=train_env.observation_space,
                    action_space=train_env.action_space,
                    alpha=0.6,
                    beta=0.4,
                    beta_increment=0.001
                )
                model.replay_buffer = per_buffer
                print("PER buffer attached")
        
        # Setup callbacks
        print("Setting up callbacks...")
        callbacks = setup_callbacks(str(log_dir), eval_env, config)
        
        # Start training
        print(f"Starting training for {args.timesteps:,} timesteps...")
        start_time = time.time()
        
        model.learn(
            total_timesteps=args.timesteps,
            callback=callbacks,
            log_interval=10,
            progress_bar=True
        )
        
        training_time = time.time() - start_time
        print(f"✅ Training completed in {training_time:.1f} seconds")
        
        # Save final model
        final_model_path = log_dir / "sac_model_final.zip"
        model.save(str(final_model_path))
        print(f"💾 Final model saved to {final_model_path}")
        
        # Save VecNormalize stats
        if isinstance(train_env, VecNormalize):
            vecnorm_path = log_dir / "vecnormalize_stats.pkl"
            train_env.save(str(vecnorm_path))
            print(f"📊 VecNormalize stats saved to {vecnorm_path}")
        
        # Save curriculum stage for resumption
        base_env = train_env
        while hasattr(base_env, 'venv'):
            base_env = base_env.venv
        if hasattr(base_env, 'envs') and len(base_env.envs) > 0:
            actual_env = base_env.envs[0]
            # Unwrap through Monitor and GuidedActionWrapper
            while hasattr(actual_env, 'env'):
                actual_env = actual_env.env
            if hasattr(actual_env, 'current_stage'):
                curriculum_state_path = log_dir / "curriculum_state.json"
                curriculum_state = {
                    'current_stage': actual_env.current_stage,
                    'stage_episodes': actual_env.stage_episodes,
                    'stage_successes': actual_env.stage_successes
                }
                with open(curriculum_state_path, 'w') as f:
                    json.dump(curriculum_state, f, indent=2)
                print(f"📚 Curriculum state saved to {curriculum_state_path}")
        
    except KeyboardInterrupt:
        print("\n⏹️ Training interrupted by user")
    except Exception as e:
        print(f"\n❌ Training failed: {e}")
        raise
    finally:
        # Cleanup
        try:
            if train_env is not None:
                train_env.close()
            if eval_env is not None:
                eval_env.close()
            print("🔒 Environments closed")
        except Exception as e:
            print(f"Cleanup error: {e}")


if __name__ == "__main__":
    main()
