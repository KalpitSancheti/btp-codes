# airsim_sac_env_improved.py
"""
Improved AirSim SAC Environment for Drone Navigation

Key Improvements:
1. Goal set to 45m with proper curriculum learning
2. Simplified and better reward function design
3. Improved observation space with proper normalization
4. Better exploration strategies and action space design
5. Optimized hyperparameters based on SAC research
6. Domain-specific improvements for drone navigation
"""

import airsim
import numpy as np
import math
import time
import gymnasium as gym
from gymnasium import spaces
from typing import Tuple, Dict, Any, Optional


class AirSimEnvImproved(gym.Env):
    """
    Improved AirSim environment for drone tunnel navigation with research-based optimizations
    """
    
    def __init__(self,
                 ip_address: str = "127.0.0.1",
                 vehicle_name: str = "SimpleFlight",
                 # Environment parameters
                 goal_y: float = 45.0,  # Final goal set to 45m
                 tunnel_width_x: float = 5.0,
                 tunnel_height: float = 5.0,
                 dt: float = 0.1,  # Reduced for better control
                 max_steps: int = 2000,  # Increased for longer episodes
                 # Flight parameters
                 max_speed: float = 3.0,  # Reduced for better control
                 max_lat_speed: float = 1.2,
                 desired_z: float = -1.5,
                 # LiDAR parameters
                 num_lidar_bins: int = 12,  # Reduced for efficiency
                 max_lidar_range: float = 25.0,  # Reduced for better local navigation
                 # Curriculum learning
                 use_curriculum: bool = True,
                 curriculum_stages: list = None,
                 # Reward parameters (simplified)
                 progress_reward_scale: float = 10.0,
                 centering_reward_scale: float = 5.0,
                 collision_penalty: float = -100.0,
                 goal_reward: float = 1000.0,
                 time_penalty: float = -0.1,
                 # Safety parameters
                 safety_margin: float = 0.8,
                 emergency_stop_distance: float = 1.0,
                 # Debug
                 debug_mode: bool = False):
        
        super().__init__()
        
        # Store parameters
        self.ip_address = ip_address
        self.vehicle_name = vehicle_name
        self.goal_y = float(goal_y)
        self.original_goal_y = float(goal_y)
        self.tunnel_half_width_x = float(tunnel_width_x) / 2.0
        self.tunnel_half_height = float(tunnel_height) / 2.0
        self.dt = float(dt)
        self.max_steps = int(max_steps)
        self.max_speed = float(max_speed)
        self.max_lat_speed = float(max_lat_speed)
        self.desired_z = float(desired_z)
        self.debug_mode = debug_mode
        
        # LiDAR parameters
        self.num_lidar_bins = int(num_lidar_bins)
        self.max_lidar_range = float(max_lidar_range)
        self.lidar_name = "LidarSensor1"
        
        # Curriculum learning setup - MUCH EASIER START
        self.use_curriculum = use_curriculum
        if curriculum_stages is None:
            # SIMPLIFIED: Easier goals, lower thresholds
            self.curriculum_stages = [
                {"goal": 10.0, "success_rate": 0.3, "min_episodes": 50},   # Very easy start
                {"goal": 15.0, "success_rate": 0.3, "min_episodes": 75},   # First obstacle
                {"goal": 25.0, "success_rate": 0.25, "min_episodes": 100},  # Window
                {"goal": 45.0, "success_rate": 0.2, "min_episodes": 150}   # Full tunnel
            ]
        else:
            self.curriculum_stages = curriculum_stages
        
        self.current_stage = 0
        self.stage_episodes = 0
        self.stage_successes = 0
        
        # Reward parameters - REDESIGNED for clarity
        self.progress_reward_scale = float(progress_reward_scale) * 2.0  # DOUBLE progress reward
        self.centering_reward_scale = float(centering_reward_scale) * 3.0  # TRIPLE centering reward
        self.collision_penalty = float(collision_penalty)
        self.goal_reward = float(goal_reward) * 1.5  # 50% more goal reward
        self.time_penalty = float(time_penalty) * 0.5  # HALF time penalty - don't rush
        
        # Safety parameters
        self.safety_margin = float(safety_margin)
        self.emergency_stop_distance = float(emergency_stop_distance)
        self.max_collisions_per_episode = int(5)
        
        # Additional safety and shaping controls (toggleable)
        self.enable_safety_override = True  # Preemptive slow + lateral bias when obstacle ahead
        self.safety_forward_clearance_thresh = 3.0  # meters
        self.safety_slowdown_factor = 0.5  # scale forward speed when at risk
        self.safety_lateral_bias_gain = 0.6  # fraction of max_lat_speed added as lateral bias

        # Zone-specific speed cap around problematic wall region
        self.enable_zone_speed_cap = True
        self.zone_y_min = 22.0
        self.zone_y_max = 27.0
        self.zone_speed_cap = 1.2  # m/s forward cap inside the zone

        # Optional reward shaping inside the wall zone
        self.enable_zone_reward_shaping = True
        self.zone_side_reward_scale = 3.0  # reward for staying off center in the zone
        self.zone_speed_penalty_scale = 2.0  # penalty for exceeding capped speed in zone

        # Reference for the critical zone (aligned with window)
        self.zone_center_y = 25.0
        self.zone_half_width = 1.5
        
        # Action space: [forward_velocity_norm, lateral_velocity_norm]
        # Normalized to [-1, 1] for better SAC performance
        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            dtype=np.float32
        )
        
        # Observation space: [lidar_bins(12) + velocity(3) + position_info(4) + goal_info(2)] = 21
        # All normalized to [-1, 1] range for better neural network performance
        obs_dim = self.num_lidar_bins + 3 + 4 + 2  # 21 total
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(obs_dim,), dtype=np.float32
        )
        
        # Checkpoints for progress tracking - MORE REWARDS
        self.checkpoints = [5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0]
        self.checkpoint_bonus = 100.0  # DOUBLED - celebrate progress!

        # Window navigation parameters (reused from original AirSimEnv)
        self.window_y_position = 25.0
        self.window_approach_zone = 3.0
        self.window_center_x = 0.0
        self.window_center_z = -1.0
        self.window_tolerance_x = 1.2
        self.window_tolerance_z = 0.8

        # Altitude shaping parameters
        self.altitude_penalty_high = 15.0
        self.altitude_penalty_low = 2.0
        self.upward_penalty_coeff = 10.0
        
        # Initialize AirSim client
        self._init_airsim()
        
        # Episode tracking
        self.episode_count = 0
        self.episode_step_count = 0
        self.episode_reward = 0.0
        self.max_y_pos_episode = 0.0
        self.last_y_pos = 0.0
        self.reached_checkpoints = set()
        
        # State tracking for better observations
        self.prev_action = np.zeros(2, dtype=np.float32)
        self.velocity_history = []
        self.collision_count = 0
        self.last_collision_step = -100
        self.last_z_pos = None
        self.goal_reached_flag = False
        
        print(f"🚁 AirSim SAC Environment Improved initialized")
        print(f"   Goal: {self.goal_y}m (curriculum: {self.use_curriculum})")
        print(f"   Action space: {self.action_space}")
        print(f"   Observation space: {self.observation_space}")
    
    def _init_airsim(self):
        """Initialize AirSim client and verify connection"""
        try:
            self.client = airsim.MultirotorClient(ip=self.ip_address)
            self.client.confirmConnection()
            self.client.enableApiControl(True, self.vehicle_name)
            self.client.armDisarm(True, self.vehicle_name)
            
            # Verify LiDAR sensor
            lidar_data = self.client.getLidarData(self.lidar_name, self.vehicle_name)
            if len(lidar_data.point_cloud) == 0:
                print("⚠️ Warning: LiDAR sensor may not be properly configured")
            
            print("✅ AirSim connection established")
            
        except Exception as e:
            print(f"❌ Failed to initialize AirSim: {e}")
            raise
    
    def _get_current_goal(self) -> float:
        """Get current goal based on curriculum stage"""
        if not self.use_curriculum:
            return self.original_goal_y
        
        if self.current_stage < len(self.curriculum_stages):
            return self.curriculum_stages[self.current_stage]["goal"]
        else:
            return self.original_goal_y
    
    def _update_curriculum(self, success: bool):
        """Update curriculum learning progress"""
        if not self.use_curriculum or self.current_stage >= len(self.curriculum_stages):
            return
        
        self.stage_episodes += 1
        if success:
            self.stage_successes += 1
        
        current_stage_info = self.curriculum_stages[self.current_stage]
        
        # Check if we can advance to next stage
        if (self.stage_episodes >= current_stage_info["min_episodes"] and
            self.stage_successes / self.stage_episodes >= current_stage_info["success_rate"]):
            
            self.current_stage += 1
            self.stage_episodes = 0
            self.stage_successes = 0
            
            new_goal = self._get_current_goal()
            print(f"🎯 Curriculum advanced to stage {self.current_stage}, new goal: {new_goal}m")
    
    def _get_lidar_observation(self) -> np.ndarray:
        """Get processed LiDAR observation with improved binning"""
        try:
            lidar_data = self.client.getLidarData(self.lidar_name, self.vehicle_name)
            
            if len(lidar_data.point_cloud) < 3:
                # Return safe default if no LiDAR data
                return np.full(self.num_lidar_bins, 0.5, dtype=np.float32)
            
            # Convert to numpy array and reshape
            points = np.array(lidar_data.point_cloud, dtype=np.float32)
            points = points.reshape(-1, 3)
            
            # Calculate distances
            distances = np.linalg.norm(points, axis=1)
            
            # Filter valid points
            valid_mask = (distances > 0.1) & (distances < self.max_lidar_range)
            if not np.any(valid_mask):
                return np.full(self.num_lidar_bins, 0.5, dtype=np.float32)
            
            valid_points = points[valid_mask]
            valid_distances = distances[valid_mask]
            
            # Calculate angles for horizontal binning
            angles = np.arctan2(valid_points[:, 0], valid_points[:, 1])  # x/y for lateral angle
            
            # Create bins
            angle_bins = np.linspace(-np.pi/2, np.pi/2, self.num_lidar_bins + 1)
            bin_indices = np.digitize(angles, angle_bins) - 1
            bin_indices = np.clip(bin_indices, 0, self.num_lidar_bins - 1)
            
            # Calculate minimum distance in each bin
            bin_distances = np.full(self.num_lidar_bins, self.max_lidar_range)
            for i in range(self.num_lidar_bins):
                bin_mask = bin_indices == i
                if np.any(bin_mask):
                    bin_distances[i] = np.min(valid_distances[bin_mask])
            
            # Normalize to [0, 1] range (0 = obstacle close, 1 = clear)
            normalized_distances = bin_distances / self.max_lidar_range
            
            # Convert to [-1, 1] range for observation space
            lidar_obs = 2.0 * normalized_distances - 1.0
            
            return lidar_obs.astype(np.float32)
            
        except Exception as e:
            if self.debug_mode:
                print(f"LiDAR error: {e}")
            return np.full(self.num_lidar_bins, 0.0, dtype=np.float32)
    
    def _lidar_bins_to_distances(self, lidar_obs: np.ndarray) -> np.ndarray:
        """Convert normalized LiDAR bins [-1, 1] to distances in meters [0, max_lidar_range]."""
        distances = np.clip((lidar_obs + 1.0) * 0.5, 0.0, 1.0) * self.max_lidar_range
        return distances.astype(np.float32)

    def _estimate_clearances(self, lidar_obs: np.ndarray) -> Dict[str, float]:
        """Estimate forward and side clearances from binned LiDAR observation."""
        try:
            d = self._lidar_bins_to_distances(lidar_obs)
            n = int(self.num_lidar_bins)
            center_left = max(0, n // 2 - 1)
            center_right = min(n - 1, n // 2)
            forward_clearance = float(np.min(d[[center_left, center_right]]))
            # Side regions exclude the two center bins
            left_region = d[:center_left] if center_left > 0 else d[:1]
            right_region = d[center_right + 1:] if (center_right + 1) < n else d[-1:]
            left_clear = float(np.mean(left_region)) if left_region.size > 0 else float(d[0])
            right_clear = float(np.mean(right_region)) if right_region.size > 0 else float(d[-1])
            return {'forward': forward_clearance, 'left': left_clear, 'right': right_clear}
        except Exception:
            return {'forward': self.max_lidar_range, 'left': self.max_lidar_range, 'right': self.max_lidar_range}

    def _apply_safety_override(self, forward_vel: float, lateral_vel: float, y_pos: float) -> Tuple[float, float]:
        """Apply runtime safety logic: speed cap in zone and dodge if obstacle ahead."""
        try:
            lidar_obs = self._get_lidar_observation()
            clear = self._estimate_clearances(lidar_obs)

            # Zone speed cap
            if self.enable_zone_speed_cap and (self.zone_y_min <= y_pos <= self.zone_y_max):
                forward_vel = min(float(forward_vel), float(self.zone_speed_cap))

            # Preemptive slow + lateral bias when forward clearance is low
            if self.enable_safety_override and clear['forward'] < float(self.safety_forward_clearance_thresh):
                forward_vel = float(forward_vel) * float(self.safety_slowdown_factor)
                lateral_boost = float(self.max_lat_speed) * float(self.safety_lateral_bias_gain)
                if clear['right'] >= clear['left']:
                    lateral_vel = float(lateral_vel) + lateral_boost
                else:
                    lateral_vel = float(lateral_vel) - lateral_boost

            # Clip
            forward_vel = float(np.clip(forward_vel, 0.0, self.max_speed))
            lateral_vel = float(np.clip(lateral_vel, -self.max_lat_speed, self.max_lat_speed))
            return forward_vel, lateral_vel
        except Exception:
            return forward_vel, lateral_vel
    
    def _get_state_observation(self) -> Tuple[np.ndarray, Dict[str, float]]:
        """Get current state observation with proper normalization"""
        try:
            state = self.client.getMultirotorState(self.vehicle_name)
            pos = state.kinematics_estimated.position
            vel = state.kinematics_estimated.linear_velocity
            
            # Position info (normalized)
            x_norm = np.clip(pos.x_val / self.tunnel_half_width_x, -1.0, 1.0)
            y_norm = np.clip(pos.y_val / self.original_goal_y, -1.0, 1.0)  # Progress toward final goal
            z_norm = np.clip((pos.z_val - self.desired_z) / 2.0, -1.0, 1.0)  # Height deviation
            
            # Velocity info (normalized)
            vx_norm = np.clip(vel.x_val / self.max_lat_speed, -1.0, 1.0)
            vy_norm = np.clip(vel.y_val / self.max_speed, -1.0, 1.0)
            vz_norm = np.clip(vel.z_val / 2.0, -1.0, 1.0)
            
            # Distance to current goal (normalized)
            current_goal = self._get_current_goal()
            dist_to_goal = max(0.0, current_goal - pos.y_val)
            dist_norm = np.clip(dist_to_goal / current_goal, 0.0, 1.0)
            dist_norm = 2.0 * dist_norm - 1.0  # Convert to [-1, 1]
            
            # Progress rate (how fast approaching goal)
            progress_rate = (pos.y_val - self.last_y_pos) / max(self.dt, 1e-6)
            progress_norm = np.clip(progress_rate / self.max_speed, -1.0, 1.0)
            
            # Tunnel centering (how well centered in tunnel)
            center_offset = abs(pos.x_val) / self.tunnel_half_width_x
            center_norm = np.clip(1.0 - center_offset, -1.0, 1.0)  # 1 = centered, -1 = at wall
            
            # Time since last collision (for exploration encouragement)
            time_since_collision = (self.episode_step_count - self.last_collision_step) / 100.0
            collision_norm = np.clip(time_since_collision, 0.0, 1.0)
            collision_norm = 2.0 * collision_norm - 1.0
            
            # Combine state observation
            state_obs = np.array([
                # Velocity (3)
                vx_norm, vy_norm, vz_norm,
                # Position info (4)
                x_norm, y_norm, z_norm, center_norm,
                # Goal info (2)
                dist_norm, progress_norm
            ], dtype=np.float32)
            
            # Additional info for reward calculation
            info = {
                'x_pos': pos.x_val,
                'y_pos': pos.y_val,
                'z_pos': pos.z_val,
                'dist_to_goal': dist_to_goal,
                'progress_rate': progress_rate,
                'center_offset': center_offset,
                'current_goal': current_goal
            }
            
            return state_obs, info
            
        except Exception as e:
            if self.debug_mode:
                print(f"State observation error: {e}")
            # Return safe defaults
            state_obs = np.zeros(9, dtype=np.float32)
            info = {
                'x_pos': 0.0, 'y_pos': 0.0, 'z_pos': self.desired_z,
                'dist_to_goal': self._get_current_goal(),
                'progress_rate': 0.0, 'center_offset': 0.0,
                'current_goal': self._get_current_goal()
            }
            return state_obs, info

    def _compute_window_navigation_reward(self, y_pos: float, x_pos: float, z_pos: float) -> float:
        """Special reward for navigating through the critical window at y ~ 25m"""
        try:
            if y_pos < (self.window_y_position - self.window_approach_zone) or y_pos > (self.window_y_position + 1.0):
                return 0.0

            x_distance_from_center = abs(x_pos - self.window_center_x)
            z_distance_from_center = abs(z_pos - self.window_center_z)

            window_alignment_reward = 0.0

            # Lateral (x) alignment
            if x_distance_from_center <= self.window_tolerance_x:
                x_alignment = 1.0 - (x_distance_from_center / self.window_tolerance_x)
                window_alignment_reward += x_alignment * 15.0
            else:
                window_alignment_reward -= min(10.0, x_distance_from_center * 5.0)

            # Vertical (z) alignment
            if z_distance_from_center <= self.window_tolerance_z:
                z_alignment = 1.0 - (z_distance_from_center / self.window_tolerance_z)
                window_alignment_reward += z_alignment * 15.0
            else:
                window_alignment_reward -= min(8.0, z_distance_from_center * 4.0)

            # Extra bonus for very close to window center
            total_distance = math.sqrt(x_distance_from_center ** 2 + z_distance_from_center ** 2)
            if total_distance < 0.5:
                window_alignment_reward += 20.0

            # Additional precision centering bonus in x
            if x_distance_from_center <= 0.3:
                precision_bonus = 8.0 * (0.3 - x_distance_from_center) / 0.3
                window_alignment_reward += precision_bonus

            # Scale reward as we approach the window along y
            approach_progress = max(0.0, self.window_approach_zone - (self.window_y_position - y_pos)) / self.window_approach_zone
            window_alignment_reward *= approach_progress

            if self.debug_mode and abs(window_alignment_reward) > 1.0:
                print(f"[WINDOW_NAV] y:{y_pos:.1f} x_dist:{x_distance_from_center:.2f} z_dist:{z_distance_from_center:.2f} reward:{window_alignment_reward:.1f}")

            return window_alignment_reward

        except Exception as e:
            if self.debug_mode:
                print(f"[WINDOW_NAV_ERROR] {e}")
            return 0.0
    
    def _get_observation(self) -> np.ndarray:
        """Get complete observation vector"""
        # Get LiDAR observation
        lidar_obs = self._get_lidar_observation()
        
        # Get state observation
        state_obs, _ = self._get_state_observation()
        
        # Combine observations
        full_obs = np.concatenate([lidar_obs, state_obs])
        
        return full_obs.astype(np.float32)
    
    def _compute_reward(self) -> Tuple[float, bool, Dict[str, Any]]:
        """Compute reward with simplified and balanced design"""
        try:
            _, state_info = self._get_state_observation()
            
            reward = 0.0
            done = False
            info = {
                'termination_reason': '',
                'collision_type': '',
                'max_y_distance': self.max_y_pos_episode,
                'checkpoints_reached': list(self.reached_checkpoints),
                'last_x': state_info['x_pos'],
                'last_y': state_info['y_pos'],
                'last_z': state_info['z_pos'],
                'collision_count': self.collision_count,
                'current_goal': self._get_current_goal()
            }
            
            y_pos = state_info['y_pos']
            x_pos = state_info['x_pos']
            z_pos = state_info['z_pos']
            current_goal = state_info['current_goal']
            
            # Update max progress
            self.max_y_pos_episode = max(self.max_y_pos_episode, y_pos)
            info['max_y_distance'] = self.max_y_pos_episode
            info['current_goal'] = current_goal
            info['curriculum_stage'] = self.current_stage
            # REDESIGNED REWARD: Simpler, Clearer Signals
            
            # 1. STRONG Forward Progress Reward (PRIMARY)
            y_progress = (y_pos - self.last_y_pos) / self.dt
            if y_progress > 0:
                reward += y_progress * self.progress_reward_scale  # Already doubled in init
            
            # 2. STRONG Centering Bonus (CRITICAL for learning)
            # Always reward for being centered - not just when < 0.5
            center_offset = abs(x_pos) / self.tunnel_half_width_x  # 0 to 1
            centering_reward = (1.0 - center_offset) * self.centering_reward_scale  # Already tripled
            reward += centering_reward
            
            # 3. Altitude shaping - gentler
            op_z = self.desired_z
            z_diff = abs(z_pos - op_z)
            if z_diff > 0.5:  # Only penalize if significantly off
                reward -= 2.0 * z_diff
            
            # 4. Small living bonus - encourage survival
            reward += 0.5

            # Upward movement penalty (moving toward ceiling)
            if self.last_z_pos is not None and z_pos < self.last_z_pos:
                z_delta_up = self.last_z_pos - z_pos
                z_penalty = -self.upward_penalty_coeff * z_delta_up
                reward += z_penalty

            # Window navigation reward near critical opening
            window_reward = self._compute_window_navigation_reward(y_pos, x_pos, z_pos)
            reward += window_reward

            # Reward shaping inside the critical wall zone (encourage side corridor and safe speed)
            if self.enable_zone_reward_shaping and (self.zone_y_min <= y_pos <= self.zone_y_max):
                side_pref = abs(x_pos) / max(1e-6, self.tunnel_half_width_x)
                reward += self.zone_side_reward_scale * side_pref
                if self.enable_zone_speed_cap:
                    progress_rate = state_info.get('progress_rate', 0.0)
                    if progress_rate > self.zone_speed_cap:
                        reward -= self.zone_speed_penalty_scale * (progress_rate - self.zone_speed_cap)
            
            # 3. Checkpoint rewards
            for checkpoint in self.checkpoints:
                if (self.last_y_pos < checkpoint <= y_pos and 
                    checkpoint not in self.reached_checkpoints):
                    self.reached_checkpoints.add(checkpoint)
                    reward += self.checkpoint_bonus
                    if self.debug_mode:
                        print(f"✅ Checkpoint reached: {checkpoint}m (+{self.checkpoint_bonus})")
            
            # 4. Goal achievement (do not terminate on goal)
            if (not self.goal_reached_flag) and y_pos >= current_goal:
                reward += self.goal_reward
                self.goal_reached_flag = True
                info['goal_reached'] = True
                if self.use_curriculum:
                    self._update_curriculum(success=True)
                print(f"🎯 Goal reached (continuing): Y={y_pos:.1f}m, Goal={current_goal}m")
            
            # 5. Collision detection and penalties
            collision_detected = False
            
            # Check tunnel boundaries
            if abs(x_pos) > self.tunnel_half_width_x - 0.1:
                collision_detected = True
                info['collision_type'] = 'wall'
            elif z_pos > -0.5 or z_pos < -3.0:  # Ground or ceiling
                collision_detected = True
                info['collision_type'] = 'ceiling' if z_pos < -3.0 else 'ground'
            
            # Check LiDAR for obstacles
            lidar_obs = self._get_lidar_observation()
            min_distance = (np.min(lidar_obs) + 1.0) / 2.0 * self.max_lidar_range  # Convert back to distance
            if min_distance < self.emergency_stop_distance:
                collision_detected = True
                info['collision_type'] = 'obstacle'
            
            if collision_detected:
                reward += self.collision_penalty
                self.collision_count += 1
                self.last_collision_step = self.episode_step_count
                info['collision_y'] = y_pos
                info['collision_x'] = x_pos
                info['collision_z'] = z_pos
                info['last_x'] = x_pos
                info['last_y'] = y_pos
                info['last_z'] = z_pos
                # print(
                #     f"[COLLISION] #{self.collision_count} "
                #     f"type={info.get('collision_type','')} "
                #     f"Y={y_pos:.2f}m maxY={self.max_y_pos_episode:.2f}m "
                #     f"goal={current_goal:.1f}m stage={self.current_stage if self.use_curriculum else -1}"
                # )
                
                if self.collision_count >= self.max_collisions_per_episode:
                    done = True
                    info['termination_reason'] = 'collision'
                    # Update curriculum (failure)
                    self._update_curriculum(success=False)
                
            # 6. Time penalty (encourage efficiency)
            reward += self.time_penalty
            
            # 7. Episode length limit
            if self.episode_step_count >= self.max_steps:
                done = True
                info['termination_reason'] = 'max_steps'
                # Update curriculum based on progress
                success = y_pos >= current_goal * 0.8  # 80% progress counts as partial success
                self._update_curriculum(success=success)
            
            # Update last position
            self.last_y_pos = y_pos
            self.last_z_pos = z_pos

            return reward, done, info
            
        except Exception as e:
            if self.debug_mode:
                print(f"Reward computation error: {e}")
            return -10.0, True, {'termination_reason': 'error', 'collision_type': 'error'}
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Execute one step in the environment"""
        self.episode_step_count += 1
        
        try:
            # Clip and process action
            action = np.clip(action, self.action_space.low, self.action_space.high)
            
            # Convert normalized action to velocities
            forward_vel = ((float(action[0]) + 1.0) / 2.0) * float(self.max_speed)  # [0, max_speed]
            lateral_vel = float(action[1]) * float(self.max_lat_speed)  # [-max_lat_speed, max_lat_speed]
            
            # Simple emergency altitude correction near window
            try:
                state = self.client.getMultirotorState(vehicle_name=self.vehicle_name)
                pos = state.kinematics_estimated.position
                if (self.window_y_position - self.window_approach_zone) <= float(pos.y_val) <= (self.window_y_position + 1.0):
                    if float(pos.z_val) < (self.window_center_z - 0.3):
                        self.client.moveToZAsync(float(self.window_center_z), velocity=2.5, timeout_sec=0.8, vehicle_name=self.vehicle_name).join()
                # Safety override: slow down and side-step if obstacle detected, and apply zone speed cap
                forward_vel, lateral_vel = self._apply_safety_override(forward_vel, lateral_vel, float(pos.y_val))
            except Exception:
                pass

            # Apply action with AirSim
            # Tunnel is along Y-axis. Drone must face Y (East).
            # Yaw = 90 degrees.
            # Body Front = +Y.
            # Body Right = -X (South).
            # Body Left = +X (North).
            
            # Forward command -> +Y velocity (vy)
            # Lateral command (Right) -> -X velocity (vx)
            
            self.client.moveByVelocityAsync(
                vx=float(-lateral_vel),  # Inverted because Right is -X
                vy=float(forward_vel),   # Forward is +Y
                vz=float(0.0),  # Maintain altitude
                duration=float(self.dt),
                yaw_mode=airsim.YawMode(is_rate=False, yaw_or_rate=90.0), # Face East (Tunnel)
                vehicle_name=self.vehicle_name
            ).join()
            
            # Small delay for physics
            time.sleep(0.01)
            
            # Get observation
            obs = self._get_observation()
            
            # Compute reward and check termination
            reward, terminated, info = self._compute_reward()
            self.episode_reward += reward
            
            # Store action for next observation
            self.prev_action = action.copy()
            
            # Add episode info if terminated
            if terminated:
                episode_info = {
                    'r': self.episode_reward,
                    'l': self.episode_step_count,
                    'max_y_distance': info.get('max_y_distance', self.max_y_pos_episode),
                    'termination_reason': info.get('termination_reason', ''),
                    'collision_type': info.get('collision_type', ''),
                    'collision_y': info.get('collision_y', None),
                    'collision_x': info.get('collision_x', None),
                    'collision_z': info.get('collision_z', None),
                    'checkpoints_reached': info.get('checkpoints_reached', list(self.reached_checkpoints)),
                    'current_goal': info.get('current_goal', self._get_current_goal()),
                    'curriculum_stage': info.get('curriculum_stage', self.current_stage if self.use_curriculum else -1),
                    'collision_count': self.collision_count
                }
                info['episode'] = episode_info
            
            return obs, reward, terminated, False, info
            
        except Exception as e:
            if self.debug_mode:
                print(f"Step error: {e}")
            # Return safe fallback
            obs = np.zeros(self.observation_space.shape, dtype=np.float32)
            return obs, -10.0, True, False, {'termination_reason': 'error'}
    
    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset environment to initial state"""
        if seed is not None:
            np.random.seed(seed)
        
        try:
            # Reset episode tracking
            self.episode_count += 1
            self.episode_step_count = 0
            self.episode_reward = 0.0
            self.max_y_pos_episode = 0.0
            self.last_y_pos = 0.0
            self.reached_checkpoints = set()
            self.prev_action = np.zeros(2, dtype=np.float32)
            self.collision_count = 0
            self.last_z_pos = None
            self.goal_reached_flag = False
            
            # Reset drone to start position with some randomization for better exploration
            start_x = float(np.random.uniform(-0.5, 0.5))  # Small random lateral offset
            start_y = float(0.0)
            start_z = float(self.desired_z + np.random.uniform(-0.2, 0.2))  # Small altitude variation
            
            # Reset drone
            self.client.reset()
            self.client.enableApiControl(True, self.vehicle_name)
            self.client.armDisarm(True, self.vehicle_name)
            
            # Move to start position
            # Also set initial orientation to 90 degrees (Face Tunnel)
            self.client.moveToPositionAsync(
                float(start_x), float(start_y), float(start_z), float(2.0), 
                yaw_mode=airsim.YawMode(is_rate=False, yaw_or_rate=90.0),
                vehicle_name=self.vehicle_name
            ).join()
            
            # Brief stabilization
            time.sleep(0.5)
            
            # Get initial observation
            obs = self._get_observation()
            
            info = {
                'episode': self.episode_count,
                'current_goal': self._get_current_goal(),
                'curriculum_stage': self.current_stage if self.use_curriculum else -1
            }
            
            if self.debug_mode:
                print(f"🔄 Episode {self.episode_count} reset, Goal: {self._get_current_goal()}m")
            
            return obs, info
            
        except Exception as e:
            print(f"Reset error: {e}")
            # Return safe fallback
            obs = np.zeros(self.observation_space.shape, dtype=np.float32)
            info = {'episode': self.episode_count, 'current_goal': self._get_current_goal()}
            return obs, info
    
    def close(self):
        """Clean up environment"""
        try:
            self.client.armDisarm(False, self.vehicle_name)
            self.client.enableApiControl(False, self.vehicle_name)
            print("🔒 AirSim environment closed")
        except Exception as e:
            print(f"Close error: {e}")
    
    def render(self, mode: str = 'human'):
        """Render environment (not implemented for AirSim)"""
        pass
    
    def seed(self, seed: Optional[int] = None):
        """Set random seed"""
        if seed is not None:
            np.random.seed(seed)
        return [seed]
