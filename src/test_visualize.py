#!/usr/bin/env python3
"""
Comprehensive 2D Testing Script with Visualization for HHPPO
============================================================

This script provides detailed testing and visualization of trained PPO_discrete models
for 2D bin packing, including step-by-step action analysis and space utilization metrics.

Features:
- Step-by-step visualization of 2D model decisions
- Detailed reward breakdown and analysis
- 2D-specific space utilization calculation
- ASCII-based 2D container visualization
- Export results to files
"""

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import json

import torch
import numpy as np
import matplotlib.pyplot as plt

# Set environment variable for OpenMP
# os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

# Add ppo_discrete to path
sys.path.append('src')

from ppo_discrete.ppo_discrete import PPO_discrete
from ppo_discrete.normalization import Normalization

from env import make_env, N_ROTS_2D, ROTATIONS_2D

class Args:
    """Arguments class for PPO_discrete 2D (needed for model loading)"""
    pass

class Model2DTester:
    """Comprehensive 2D model testing with visualization and metrics"""
    
    def __init__(self, model_path: Path, verbose: bool = True):
        self.model_path = model_path
        self.verbose = verbose
        self.results = {}
        
        # Load model
        self._load_model()
        
    def _load_model(self):
        """Load the trained 2D model and setup environment"""
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        
        if self.verbose:
            print(f"Loading 2D model from: {self.model_path}")
        
        # Load checkpoint
        self.checkpoint = torch.load(self.model_path, map_location='cpu', weights_only=False)
        self.args = self.checkpoint['args']
        
        # Create environment and agent
        self.env = make_env()
        self.agent = PPO_discrete(self.args)
        
        # Load model weights
        self.agent.actor.load_state_dict(self.checkpoint['actor_state_dict'])
        self.agent.critic.load_state_dict(self.checkpoint['critic_state_dict'])
        
        # Setup normalization
        self.state_norm = Normalization(shape=self.args.state_dim)
        if 'state_norm_dict' in self.checkpoint:
            self.state_norm.load_state_dict(self.checkpoint['state_norm_dict'])
            if self.verbose:
                print(f"  ✓ Loaded state normalization parameters")
        elif self.verbose:
            print(f"  ⚠ No state normalization parameters found in checkpoint")
        
        if self.verbose:
            print(f"✓ 2D Model loaded successfully")
            print(f"  State dimension: {self.args.state_dim}")
            print(f"  Action dimension: {self.args.action_dim}")
            if 'total_steps' in self.checkpoint:
                print(f"  Training steps: {self.checkpoint['total_steps']}")
    
    def decode_2d_action(self, action: int) -> Tuple[int, int, str, Tuple[int, int]]:
        """Decode 2D action into rotation and extreme point information"""
        rot_idx = action % N_ROTS_2D
        ep_idx = action // N_ROTS_2D
        
        # Get rotation description for 2D
        rotation_names = ["no_rot", "90_deg"]
        rot_name = rotation_names[rot_idx] if rot_idx < len(rotation_names) else f"rot_{rot_idx}"
        
        return rot_idx, ep_idx, rot_name, tuple(ROTATIONS_2D[rot_idx])
    
    def visualize_2d_step(self, step: int, action: int, reward: float, 
                         item_dims: np.ndarray, placed: bool = True):
        """Visualize a single 2D step with detailed information"""
        
        rot_idx, ep_idx, rot_name, rotation = self.decode_2d_action(action)
        
        print(f"\n{'='*50}")
        print(f"2D STEP {step}")
        print(f"{'='*50}")
        print(f"Item dimensions (W×H): {item_dims}")
        print(f"Action: {action}")
        print(f"  → Rotation: {rot_name} {rotation}")
        print(f"  → Extreme point index: {ep_idx}")
        
        if ep_idx < len(self.env.extreme_points):
            origin = self.env.extreme_points[ep_idx]
            print(f"  → Placement origin (x,y): {origin}")
        else:
            print(f"  → Invalid extreme point index (max: {len(self.env.extreme_points)-1})")
        
        print(f"Reward: {reward:.2f}")
        print(f"Placed successfully: {placed}")
        
        # Show current extreme points
        print(f"Available extreme points ({len(self.env.extreme_points)}):")
        for i, ep in enumerate(self.env.extreme_points):
            marker = "→" if i == ep_idx else " "
            print(f"  {marker} {i}: {ep}")
        
        # Calculate and show 2D utilization
        utilization = self.env.get_2d_utilization_metrics()
        print(f"Space utilization: {utilization['total_utilization']:.1%}")
        print(f"Bottom row usage: {utilization['bottom_utilization']:.1%}")
        print(f"Height usage: {utilization['height_utilization']:.1%}")
        print(f"Compactness: {utilization['compactness']:.1%}")
        
        # Show 2D container state
        print("2D Container state:")
        self.env.render()
        time.sleep(0.2)
    
    def test_2d_episode(self, episode_num: int, visualize: bool = True) -> Dict:
        """Test a single 2D episode with detailed tracking"""
        
        episode_data = {
            'episode': episode_num,
            'steps': [],
            'total_reward': 0.0,
            'items_placed': 0,
            'final_utilization': {},
            'step_rewards': [],
            'actions': [],
            'success_rate': 0.0
        }
        
        # Reset environment
        obs, _ = self.env.reset()
        s = obs
        if self.args.use_state_norm:
            s = self.state_norm(s, update=False)
        
        done = False
        step = 0
        
        if visualize:
            print(f"\n{'#'*60}")
            print(f"2D EPISODE {episode_num}")
            print(f"{'#'*60}")
            print(f"Container dimensions: {self.env.container_dims}")
        
        while not done:
            step += 1
            
            # Get current item info
            current_item = self.env.current_item
            
            # Choose action
            mask = self.env.get_action_mask()
            action = self.agent.evaluate(s, mask)  # Deterministic policy
            
            # Take step
            obs_, reward, done, _, info = self.env.step(action)

            # failed 
            if reward in (-5, -10): 
                success, ep, dims, idx = self.env.execute_heuristic(self.env.container_occ, self.env.current_item)
                # Update env manually
                self.env.current_item = self.env._sample_item_dims_2d()
                self.env._update_extreme_points_2d(ep, dims)
                # calculate next state
                obs_ = self.env._get_obs()
                if not self.env._can_place_item_anywhere(self.env.current_item):
                    done = True

            s_ = obs_
            if self.args.use_state_norm:
                s_ = self.state_norm(s_, update=False)
            
            # Track data
            episode_data['total_reward'] += reward
            episode_data['step_rewards'].append(reward)
            episode_data['actions'].append(action)
            
            # Determine if item was placed successfully
            placed_successfully = reward > -5.0  # Not a feasibility penalty
            if placed_successfully:
                episode_data['items_placed'] += 1
            
            # Store step data
            step_data = {
                'step': step,
                'action': action,
                'reward': reward,
                'item_dims': current_item.tolist() if current_item is not None else None,
                'placed': placed_successfully,
                'container_state': self.env.container_occ.copy()
            }
            episode_data['steps'].append(step_data)
            
            # Visualize if requested
            if visualize and current_item is not None:
                self.visualize_2d_step(step, action, reward, current_item, placed_successfully)
            
            s = s_
            
            # Break if too many steps (safety)
            if step > 50:  # Safety limit for 2D
                break
        
        # Calculate final metrics
        episode_data['final_utilization'] = self.env.get_2d_utilization_metrics()
        max_items = len([s for s in episode_data['steps'] if s['item_dims'] is not None])
        episode_data['success_rate'] = episode_data['items_placed'] / max_items if max_items > 0 else 0
        
        if visualize:
            print(f"\n{'='*50}")
            print(f"2D EPISODE {episode_num} SUMMARY")
            print(f"{'='*50}")
            print(f"Total steps: {step}")
            print(f"Total reward: {episode_data['total_reward']:.2f}")
            print(f"Items placed: {episode_data['items_placed']}/{max_items}")
            print(f"Success rate: {episode_data['success_rate']:.1%}")
            print(f"Final utilization: {episode_data['final_utilization']['total_utilization']:.1%}")
            print(f"Final compactness: {episode_data['final_utilization']['compactness']:.1%}")
        
        return episode_data
    
    def test_multiple_2d_episodes(self, num_episodes: int, visualize_first: int = 1) -> Dict:
        """Test multiple 2D episodes and aggregate results"""
        
        print(f"\n🧪 Testing 2D model with {num_episodes} episodes")
        print(f"   Visualizing first {visualize_first} episode(s)")
        
        all_episodes = []
        
        for ep in range(num_episodes):
            print(f"\nTesting 2D episode {ep + 1}/{num_episodes}...")
            
            # Visualize only first few episodes
            visualize = ep < visualize_first
            
            episode_data = self.test_2d_episode(ep + 1, visualize=visualize)
            all_episodes.append(episode_data)
            
            if not visualize:
                # Just show summary for non-visualized episodes
                print(f"  Episode {ep + 1}: Reward={episode_data['total_reward']:.1f}, "
                      f"Placed={episode_data['items_placed']}, "
                      f"Util={episode_data['final_utilization']['total_utilization']:.1%}")
        
        # Aggregate results
        total_rewards = [ep['total_reward'] for ep in all_episodes]
        utilizations = [ep['final_utilization']['total_utilization'] for ep in all_episodes]
        success_rates = [ep['success_rate'] for ep in all_episodes]
        items_placed = [ep['items_placed'] for ep in all_episodes]
        
        results = {
            'num_episodes': num_episodes,
            'episodes': all_episodes,
            'summary': {
                'avg_reward': np.mean(total_rewards),
                'std_reward': np.std(total_rewards),
                'min_reward': np.min(total_rewards),
                'max_reward': np.max(total_rewards),
                'avg_utilization': np.mean(utilizations),
                'std_utilization': np.std(utilizations),
                'avg_success_rate': np.mean(success_rates),
                'avg_items_placed': np.mean(items_placed),
                'total_items_placed': np.sum(items_placed)
            }
        }
        
        return results
    
    def print_2d_final_summary(self, results: Dict):
        """Print comprehensive final summary for 2D results"""
        
        summary = results['summary']
        
        print(f"\n{'🏆 2D FINAL RESULTS':=^60}")
        print(f"Episodes tested: {results['num_episodes']}")
        print(f"Model: {self.model_path.name}")
        
        print(f"\n📊 REWARD STATISTICS:")
        print(f"  Average reward: {summary['avg_reward']:.2f} ± {summary['std_reward']:.2f}")
        print(f"  Reward range: [{summary['min_reward']:.2f}, {summary['max_reward']:.2f}]")
        
        print(f"\n📦 2D PLACEMENT STATISTICS:")
        print(f"  Average items placed: {summary['avg_items_placed']:.1f}")
        print(f"  Total items placed: {summary['total_items_placed']}")
        print(f"  Average success rate: {summary['avg_success_rate']:.1%}")
        
        print(f"\n🏠 2D SPACE UTILIZATION:")
        print(f"  Average utilization: {summary['avg_utilization']:.1%} ± {summary['std_utilization']:.1%}")
        
        print(f"\n⭐ 2D PERFORMANCE GRADE:")
        if summary['avg_success_rate'] >= 0.8:
            grade = "A (Excellent for 2D)"
        elif summary['avg_success_rate'] >= 0.6:
            grade = "B (Good for 2D)"
        elif summary['avg_success_rate'] >= 0.4:
            grade = "C (Average for 2D)"
        else:
            grade = "D (Needs Improvement)"
        
        print(f"  Overall 2D grade: {grade}")
        print(f"{'='*60}")


def main():
    parser = argparse.ArgumentParser(
        description="Comprehensive 2D Testing with Visualization for HHPPO",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python src/test_visualize_2d.py --model-path logs/ppo_discrete_2d/final_model_2d.pth
  python src/test_visualize_2d.py --model-path model_2d.pth --episodes 5 --visualize 2
        """
    )
    
    parser.add_argument('--model-path', type=Path, required=True,
                       help='Path to trained 2D model file')
    parser.add_argument('--episodes', type=int, default=3,
                       help='Number of test episodes (default: 3)')
    parser.add_argument('--visualize', type=int, default=1,
                       help='Number of episodes to visualize step-by-step (default: 1)')
    parser.add_argument('--output-dir', type=Path, default=Path('test_results_2d'),
                       help='Directory to save results (default: test_results_2d)')
    parser.add_argument('--no-save', action='store_true',
                       help='Do not save results to files')
    
    args = parser.parse_args()
    
    if not args.model_path.exists():
        print(f"❌ Model not found at {args.model_path}")
        return
    
    print(f"🚀 Starting comprehensive 2D testing")
    print(f"2D Model: {args.model_path}")
    print(f"Episodes: {args.episodes}")
    print(f"Visualizing: {args.visualize} episode(s)")
    
    try:
        # Create tester and run tests
        tester = Model2DTester(args.model_path, verbose=True)
        results = tester.test_multiple_2d_episodes(args.episodes, args.visualize)
        
        # Print summary
        tester.print_2d_final_summary(results)
        
        # Save results
        if not args.no_save:
            output_dir = args.output_dir / f"test_2d_{int(time.time())}"
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # Save JSON results
            json_path = output_dir / "test_results_2d.json"
            
            # Convert numpy arrays to lists for JSON serialization
            def convert_for_json(obj):
                if isinstance(obj, np.ndarray):
                    return obj.tolist()
                elif isinstance(obj, np.integer):
                    return int(obj)
                elif isinstance(obj, np.floating):
                    return float(obj)
                elif isinstance(obj, dict):
                    return {k: convert_for_json(v) for k, v in obj.items()}
                elif isinstance(obj, list):
                    return [convert_for_json(item) for item in obj]
                else:
                    return obj
            
            json_results = convert_for_json(results)
            
            with open(json_path, 'w') as f:
                json.dump(json_results, f, indent=2)
            
            print(f"\n💾 2D Results saved to: {json_path}")
        
    except Exception as e:
        print(f"❌ Error during 2D testing: {e}")
        raise


if __name__ == '__main__':
    main()