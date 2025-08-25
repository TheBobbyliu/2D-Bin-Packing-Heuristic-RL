#!/usr/bin/env python3
"""
Algorithm Comparison Script: Heuristic EP vs RL
===============================================

This script compares the performance of the heuristic Extreme Point (EP) algorithm
with the Reinforcement Learning (PPO) algorithm on 2D bin packing tasks.

The comparison metric is final space utilization over 100 episodes.
"""

import argparse
import numpy as np
import torch
import sys
import os
from pathlib import Path
from typing import Dict, List, Tuple, Any
import json
import time
from statistics import mean, stdev
from collections import defaultdict
from ppo_discrete.normalization import Normalization

# Add ppo_discrete to path
sys.path.append('src')

from env import make_env, get_pixels_for_item_2d, MAX_STEPS
from ppo_discrete.ppo_discrete import PPO_discrete
from train import Args

class HeuristicEPAgent:
    """Heuristic Extreme Point agent that uses the environment's execute_heuristic method."""
    
    def __init__(self):
        self.name = "Heuristic EP"
    
    def run_episode(self, env, item_sequence=None):
        """
        Run a single episode using the heuristic EP algorithm.
        
        Args:
            env: Environment instance
            item_sequence: Optional predefined item sequence
            
        Returns:
            Episode results
        """
        state, info = env.reset()
        
        # Set predefined item sequence if provided
        if item_sequence is not None:
            env.item_sequence = item_sequence.copy()
            env.current_item_idx = 0
            env.current_item = env.item_sequence[env.current_item_idx]
        
        total_reward = 0
        placed_items = 0
        episode_steps = 0
        action_dict = defaultdict(int)
        
        while True:
            # Use heuristic to place current item
            if hasattr(env, 'current_item') and env.current_item is not None:
                # Use the environment's execute_heuristic method
                success, ep, dims, idx = env.execute_heuristic(env.container_occ, env.current_item)

                if success:
                    action_dict[idx] += 1
                    placed_items += 1
                    # Calculate reward manually (similar to environment's reward calculation)
                    occupied_volume = np.sum(env.container_occ)
                    total_volume = np.prod(env.container_dims)
                    utilization = occupied_volume / total_volume
                    reward = utilization * 10.0  # Simple reward based on utilization
                    total_reward += reward
                else:
                    break
            
            # Move to next item
            episode_steps += 1
            env.step_idx += 1
            env.current_item_idx += 1
            
            # Check termination conditions
            if (env.current_item_idx >= len(env.item_sequence) or 
                env.step_idx >= MAX_STEPS):
                break
            
            # Update current item
            env.current_item = env.item_sequence[env.current_item_idx]
            env._update_extreme_points_2d(ep, dims)

            # check terminate
            if not env._can_place_item_anywhere(env.current_item):
                # env.render()
                break
        
        # Calculate final metrics
        total_volume = np.prod(env.container_dims)
        occupied_volume = np.sum(env.container_occ)
        utilization = occupied_volume / total_volume if total_volume > 0 else 0.0
        # print(action_dict)
        return {
            'utilization': utilization,
            'total_reward': total_reward,
            'placed_items': placed_items,
            'episode_steps': episode_steps,
            'algorithm': 'Heuristic EP'
        }


class RLAgent:
    """Reinforcement Learning agent using trained PPO model."""
    
    def __init__(self, model_path: str):
        self.name = "RL (PPO)"
        self.model_path = model_path
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load the trained PPO model."""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model not found: {self.model_path}")
        
        # Load checkpoint
        checkpoint = torch.load(self.model_path, map_location='cpu', weights_only=False)
        args = checkpoint['args']
        self.args = args
        
        # Create model
        self.model = PPO_discrete(args)
        self.state_norm = Normalization(shape=args.state_dim)  # Trick 2: state normalization

        # Load state dicts
        self.model.actor.load_state_dict(checkpoint['actor_state_dict'])
        self.model.critic.load_state_dict(checkpoint['critic_state_dict'])
        if self.args.use_state_norm:
            self.state_norm.load_state_dict(checkpoint['state_norm_dict'])
        print("use state norm:", self.args.use_state_norm)
        
        print(f"Loaded RL model from: {self.model_path}")
    
    def run_episode(self, env, item_sequence=None):
        """
        Run a single episode using the RL agent.
        
        Args:
            env: Environment instance
            item_sequence: Optional predefined item sequence
            
        Returns:
            Episode results
        """
        state, info = env.reset()
        
        # Set predefined item sequence if provided
        if item_sequence is not None:
            env.item_sequence = item_sequence.copy()
            env.current_item_idx = 0
            env.current_item = env.item_sequence[env.current_item_idx]
        
        total_reward = 0
        placed_items = 0
        episode_steps = 0
        action_dict = defaultdict(int)
        fail_cnt = 0
        
        while True:
            if hasattr(env, 'current_item') and env.current_item is not None:
                # Change state of the env
                state[-2:] = env.current_item
                
                # norm
                if self.args.use_state_norm:
                    state = self.state_norm(state, update=False)

                # Get action from RL model with action mask
                mask = env.get_action_mask()
                action = self.model.evaluate(state, mask)
                action_dict[action] += 1

                # Take step in environment
                next_state, reward, terminated, truncated, info = env.step(action)
                
                # If fail, use the execute_heuristic method
                if reward in (-5, -10): 
                    fail_cnt += 1
                    success, ep, dims, idx = env.execute_heuristic(env.container_occ, env.current_item)
                    # Update env manually
                    # pixels = get_pixels_for_item_2d(ep, dims)
                    env.current_item = env._sample_item_dims_2d()
                    # env._update_grid_score_after_placement_2d(pixels)
                    env._update_extreme_points_2d(ep, dims)
                    # calculate next state
                    next_state = env._get_obs()
                    if not env._can_place_item_anywhere(env.current_item):
                        terminated = True
                    
                total_reward += reward
                episode_steps += 1
                
                # Count placed items (approximate)
                if reward > 0:  # Assuming positive reward means successful placement
                    placed_items += 1

                state = next_state
            
                if terminated or truncated:
                    break
        
            # Move to next item
            env.current_item_idx += 1
            
            # Check termination conditions
            if (env.current_item_idx >= len(env.item_sequence) or 
                env.step_idx >= MAX_STEPS):
                print("step:", env.step_idx)
                break
            
            # Update current item
            env.current_item = env.item_sequence[env.current_item_idx]
            if reward > 0: # only success then update
                env._update_extreme_points_2d(info["ep"], info["dims"])
        
        # print(env.current_item, env.render())

        # Calculate final metrics
        total_volume = np.prod(env.container_dims)
        occupied_volume = np.sum(env.container_occ)
        utilization = occupied_volume / total_volume if total_volume > 0 else 0.0
        print("fail rate:", fail_cnt / episode_steps)
        # print(env.current_item, reward, utilization)
        return {
            'utilization': utilization,
            'total_reward': total_reward,
            'placed_items': placed_items,
            'episode_steps': episode_steps,
            'algorithm': 'RL (PPO)'
        }
    
    def run_episode_free(self, env):
        """
        Run a single episode using the RL agent.
        
        Args:
            env: Environment instance
            item_sequence: Optional predefined item sequence
            
        Returns:
            Episode results
        """
        state, info = env.reset()
        
        total_reward = 0
        placed_items = 0
        episode_steps = 0
        fail_cnt = 0
        
        action_dict = defaultdict(int)

        done = False
        while not done:
            # State norm
            if self.args.use_state_norm:
                state = self.state_norm(state, update=False)

            # Get action from RL model with action mask
            mask = env.get_action_mask()
            action = self.model.evaluate(state, mask)
            action_dict[action] += 1
            # Take step in environment
            next_state, reward, done, truncated, info = env.step(action)
            if reward in (-5, -10): 
                fail_cnt += 1
                success, ep, dims, idx = env.execute_heuristic(env.container_occ, env.current_item)
                # Update env manually
                env.current_item = env._sample_item_dims_2d()
                env._update_extreme_points_2d(ep, dims)
                # calculate next state
                next_state = env._get_obs()
                if not env._can_place_item_anywhere(env.current_item):
                    done = True

            total_reward += reward
            episode_steps += 1
            
            state = next_state
        
        # Calculate final metrics
        total_volume = np.prod(env.container_dims)
        occupied_volume = np.sum(env.container_occ)
        utilization = occupied_volume / total_volume if total_volume > 0 else 0.0
        # print("util: {:3f}, fail rate: {:.3f}, total_steps: {:2d}".format(utilization, fail_cnt / episode_steps, episode_steps))
        # print(action_dict)
        return {
            'utilization': utilization,
            'total_reward': total_reward,
            'placed_items': placed_items,
            'episode_steps': episode_steps,
            'algorithm': 'RL (PPO)'
        }


def generate_item_sequences(num_episodes: int, num_items_per_episode: int = 30) -> List[List[np.ndarray]]:
    """Generate consistent item sequences for fair comparison."""
    sequences = []
    
    for episode in range(num_episodes):
        # Set seed for reproducibility
        # np.random.seed(episode)
        sequence = []
        rng = np.random.default_rng(episode)
        for _ in range(num_items_per_episode):
            # Generate random item dimensions (similar to environment's item generation)
            # w = np.random.randint(1, 5)  # Width between 1-4
            # h = np.random.randint(1, 5)  # Height between 1-4
            # sequence.append(np.array([w, h], dtype=np.int32))
            sequence.append(rng.integers(low=2, high=5, size=2, dtype=np.int32))
        sequences.append(sequence)
    
    return sequences


def run_comparison(heuristic_agent: HeuristicEPAgent, 
                  rl_agent: RLAgent,
                  num_episodes: int = 100) -> Dict[str, Any]:
    """
    Run comparison between heuristic and RL algorithms.
    
    Args:
        heuristic_agent: Heuristic EP agent
        rl_agent: RL agent
        num_episodes: Number of episodes to run
        
    Returns:
        Comparison results
    """
    print(f"Running comparison over {num_episodes} episodes...")
    print("=" * 60)
    
    seed = 0
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Generate consistent item sequences for fair comparison
    item_sequences = generate_item_sequences(num_episodes, 1000)
    
    heuristic_results = []
    rl_results = []
    
    # Run RL episodes
    print("Running RL (PPO) episodes...")
    env = make_env() # not using eval=True because it changes the current item
    for i, item_sequence in enumerate(item_sequences):
        if (i + 1) % 20 == 0:
            print(f"  RL Episode {i + 1}/{num_episodes}")
        
        result = rl_agent.run_episode_free(env)
        # result = rl_agent.run_episode(env, item_sequence)
        rl_results.append(result)

    # Run heuristic episodes
    print("Running Heuristic EP episodes...")
    env = make_env()
    for i, item_sequence in enumerate(item_sequences):
        if (i + 1) % 20 == 0:
            print(f"  Heuristic Episode {i + 1}/{num_episodes}")
        
        result = heuristic_agent.run_episode(env, item_sequence)
        heuristic_results.append(result)
    
    
    # Calculate statistics
    heuristic_utilizations = [r['utilization'] for r in heuristic_results]
    rl_utilizations = [r['utilization'] for r in rl_results]
    
    heuristic_rewards = [r['total_reward'] for r in heuristic_results]
    rl_rewards = [r['total_reward'] for r in rl_results]
    
    heuristic_items = [r['placed_items'] for r in heuristic_results]
    rl_items = [r['placed_items'] for r in rl_results]
    
    comparison_results = {
        'num_episodes': num_episodes,
        'heuristic': {
            'name': heuristic_agent.name,
            'utilization': {
                'mean': mean(heuristic_utilizations),
                'std': stdev(heuristic_utilizations) if len(heuristic_utilizations) > 1 else 0,
                'min': min(heuristic_utilizations),
                'max': max(heuristic_utilizations),
                'values': heuristic_utilizations
            },
            'total_reward': {
                'mean': mean(heuristic_rewards),
                'std': stdev(heuristic_rewards) if len(heuristic_rewards) > 1 else 0,
                'values': heuristic_rewards
            },
            'placed_items': {
                'mean': mean(heuristic_items),
                'std': stdev(heuristic_items) if len(heuristic_items) > 1 else 0,
                'values': heuristic_items
            }
        },
        'rl': {
            'name': rl_agent.name,
            'utilization': {
                'mean': mean(rl_utilizations),
                'std': stdev(rl_utilizations) if len(rl_utilizations) > 1 else 0,
                'min': min(rl_utilizations),
                'max': max(rl_utilizations),
                'values': rl_utilizations
            },
            'total_reward': {
                'mean': mean(rl_rewards),
                'std': stdev(rl_rewards) if len(rl_rewards) > 1 else 0,
                'values': rl_rewards
            },
            'placed_items': {
                'mean': mean(rl_items),
                'std': stdev(rl_items) if len(rl_items) > 1 else 0,
                'values': rl_items
            }
        }
    }
    
    return comparison_results


def print_results(results: Dict[str, Any]):
    """Print comparison results in a formatted way."""
    print("\n" + "=" * 60)
    print("ALGORITHM COMPARISON RESULTS")
    print("=" * 60)
    
    heuristic = results['heuristic']
    rl = results['rl']
    
    print(f"Episodes: {results['num_episodes']}")
    print()
    
    # Utilization comparison
    print("SPACE UTILIZATION:")
    print("-" * 40)
    print(f"{heuristic['name']:15} | {rl['name']:15}")
    print("-" * 40)
    print(f"Mean:     {heuristic['utilization']['mean']:.4f} | {rl['utilization']['mean']:.4f}")
    print(f"Std Dev:  {heuristic['utilization']['std']:.4f} | {rl['utilization']['std']:.4f}")
    print(f"Min:      {heuristic['utilization']['min']:.4f} | {rl['utilization']['min']:.4f}")
    print(f"Max:      {heuristic['utilization']['max']:.4f} | {rl['utilization']['max']:.4f}")
    
    # Statistical significance
    utilization_diff = rl['utilization']['mean'] - heuristic['utilization']['mean']
    print(f"\nRL vs Heuristic difference: {utilization_diff:.4f}")
    if utilization_diff > 0:
        print(f"RL performs {utilization_diff:.4f} ({utilization_diff/heuristic['utilization']['mean']*100:.2f}%) better")
    else:
        print(f"Heuristic performs {-utilization_diff:.4f} ({-utilization_diff/heuristic['utilization']['mean']*100:.2f}%) better")
    
    # Additional metrics
    print(f"\nAVERAGE TOTAL REWARD:")
    print(f"{heuristic['name']:15}: {heuristic['total_reward']['mean']:.2f}")
    print(f"{rl['name']:15}: {rl['total_reward']['mean']:.2f}")
    
    print(f"\nAVERAGE PLACED ITEMS:")
    print(f"{heuristic['name']:15}: {heuristic['placed_items']['mean']:.1f}")
    print(f"{rl['name']:15}: {rl['placed_items']['mean']:.1f}")


def save_results(results: Dict[str, Any], output_file: str):
    """Save results to JSON file."""
    # Convert numpy arrays to lists for JSON serialization
    def convert_numpy(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        return obj
    
    # Deep convert all numpy objects
    import json
    json_str = json.dumps(results, default=convert_numpy, indent=2)
    json_results = json.loads(json_str)
    
    with open(output_file, 'w') as f:
        json.dump(json_results, f, indent=2)
    
    print(f"\nResults saved to: {output_file}")


def main():
    parser = argparse.ArgumentParser(description='Compare Heuristic EP vs RL algorithms')
    parser.add_argument('--model-path', type=str, 
                       default='logs/ppo_discrete_binpack/final_model.pth',
                       help='Path to trained RL model')
    parser.add_argument('--episodes', type=int, default=500,
                       help='Number of episodes to run for comparison')
    parser.add_argument('--output', type=str, 
                       default='comparison_results.json',
                       help='Output file for results')
    
    args = parser.parse_args()
    
    print("Algorithm Comparison: Heuristic EP vs RL")
    print("=" * 60)
    
    # Create agents
    heuristic_agent = HeuristicEPAgent()
    rl_agent = RLAgent(args.model_path)

    # Run comparison
    start_time = time.time()
    
    results = run_comparison(heuristic_agent, rl_agent, args.episodes)
    
    # Print results
    print_results(results)
    
    # Save results
    save_results(results, args.output)
    
    elapsed_time = time.time() - start_time
    print(f"\nComparison completed in {elapsed_time:.2f} seconds")
    
    
    return 0


if __name__ == '__main__':
    exit(main())