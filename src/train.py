#!/usr/bin/env python3
"""
Training script using custom PPO_discrete implementation
for the 3D bin packing environment.
"""

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Union, Optional

import torch
import numpy as np
from torch.utils.tensorboard import SummaryWriter

# Add ppo_discrete to path
sys.path.append('src')

from ppo_discrete.ppo_discrete import PPO_discrete
from ppo_discrete.replaybuffer import ReplayBuffer
from ppo_discrete.normalization import Normalization, RewardScaling

from env import make_env, MAX_STEPS


# Set environment variable to handle OpenMP conflicts
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

class Args:
    """Arguments class for PPO_discrete"""
    def __init__(self):
        # Environment parameters (will be set dynamically)
        self.state_dim = None
        self.action_dim = None
        self.max_episode_steps = MAX_STEPS
        
        # Training parameters
        self.max_train_steps = 2000000  # 10000 episodes * 200 steps
        self.evaluate_freq = 3000     # Evaluate every 50 episodes
        self.save_freq = 5           # Save every 5 evaluations
        self.batch_size = 512       # Smaller batch for our environment
        self.mini_batch_size = 32
        
        # Network parameters
        self.hidden_width = 512     # Larger network for complex state space
        self.lr_a = 3e-4            # Learning rate of actor
        self.lr_c = 3e-4            # Learning rate of critic  
        self.gamma = 0.95           # Discount factor
        self.lamda = 0.95           # GAE parameter
        self.epsilon = 0.2          # PPO clip parameter
        self.K_epochs = 10          # PPO parameter
        
        # PPO tricks
        self.use_adv_norm = True     # Trick 1: advantage normalization
        self.use_state_norm = True   # Trick 2: state normalization -> revised to false because grid score is not suitable for normalization
        self.use_reward_norm = False # Trick 3: reward normalization
        self.use_reward_scaling = True # Trick 4: reward scaling
        self.entropy_coef = 0.01     # Trick 5: policy entropy
        self.use_lr_decay = True     # Trick 6: learning rate decay
        self.use_grad_clip = True    # Trick 7: gradient clip
        self.use_orthogonal_init = True # Trick 8: orthogonal initialization
        self.set_adam_eps = True     # Trick 9: set Adam epsilon=1e-5
        self.use_tanh = True         # Trick 10: tanh activation function

def evaluate_policy(args, env, agent, state_norm):
    """Evaluate the trained policy"""
    times = 10
    evaluate_reward = 0
    episode_fail_times = 0
    total_steps = 0
    for _ in range(times):
        obs, _ = env.reset()
        s = obs
        if args.use_state_norm:
            s = state_norm(s, update=False)
        done = False
        episode_reward = 0
        while not done:
            mask = env.get_action_mask()
            a = agent.evaluate(s, mask)  # Deterministic policy during evaluation
            # print("eps", env.extreme_points,"mask:", mask, "\naction:", a)
            obs_, r, done, _, info = env.step(a)
            s_ = obs_
            if args.use_state_norm:
                s_ = state_norm(s_, update=False)
            episode_reward += r
            s = s_
            total_steps += 1
        evaluate_reward += episode_reward
        episode_fail_times += env.eval_fail_cnt

    return evaluate_reward / times, episode_fail_times / times, episode_fail_times / total_steps

def train(episodes: int = 500, steps_per_ep: int = 30, gamma: float = 0.95, log_dir: Union[str, Path] = "logs/ppo"):
    """Train the HHPPO model using custom PPO_discrete implementation"""
    
    # Create environment
    env = make_env()
    env_evaluate = make_env(eval=True)  # Separate environment for evaluation
    
    # Set random seeds
    seed = 0
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    # Setup arguments
    args = Args()
    args.max_train_steps = episodes * steps_per_ep
    args.evaluate_freq = 10 * steps_per_ep
    args.state_dim = env.observation_space.shape[0]
    args.action_dim = env.action_space.n
    args.max_episode_steps = steps_per_ep
    args.gamma = gamma
    
    print("=== PPO_discrete Training Configuration ===")
    print(f"Environment: Online3DBinPackingEnv")
    print(f"State dimension: {args.state_dim}")
    print(f"Action dimension: {args.action_dim}")
    print(f"Max episode steps: {args.max_episode_steps}")
    print(f"Evaluate frequency: {args.evaluate_freq}")
    print(f"Total training steps: {args.max_train_steps}")
    print(f"Episodes: {episodes}")
    print(f"Steps per episode: {steps_per_ep}")
    print(f"gamma:{gamma}")
    print()
    
    # Create log directory
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize components
    replay_buffer = ReplayBuffer(args)
    agent = PPO_discrete(args)
    
    # Setup tensorboard with unique timestamp directory
    import datetime
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    tensorboard_dir = log_dir / f'tensorboard_{timestamp}_ep{episodes}_steps{steps_per_ep}'
    writer = SummaryWriter(log_dir=str(tensorboard_dir))
    print(f"TensorBoard logs will be saved to: {tensorboard_dir}")
    
    # Setup normalization
    state_norm = Normalization(shape=args.state_dim)  # Trick 2: state normalization
    if args.use_reward_norm:  # Trick 3: reward normalization
        reward_norm = Normalization(shape=1)
    elif args.use_reward_scaling:  # Trick 4: reward scaling
        reward_scaling = RewardScaling(shape=1, gamma=args.gamma)
    
    # Training variables
    evaluate_num = 0
    evaluate_rewards = []
    total_steps = 0
    episode_count = 0
    
    acc_failed_steps = 0
    acc_episode_steps = 0
    
    print("Starting training...")
    start_time = time.time()
    
    while total_steps < args.max_train_steps:
        # Reset environment
        obs, _ = env.reset()
        s = obs
        if args.use_state_norm:
            s = state_norm(s)
        if args.use_reward_scaling:
            reward_scaling.reset()

        episode_steps = 0
        episode_reward = 0
        done = False
        
        while not done:
            episode_steps += 1
            
            # Choose action
            mask = env.get_action_mask()
            a, a_logprob = agent.choose_action(s, mask)
            
            # Take step in environment
            obs_, r, done, _, info = env.step(a)
            s_ = obs_
            episode_reward += r

            acc_episode_steps += 1
            if r <= 0:
                acc_failed_steps += 1
            
            # Apply normalization
            if args.use_state_norm:
                s_ = state_norm(s_)
            if args.use_reward_norm:
                r = reward_norm(r)
            elif args.use_reward_scaling:
                r = reward_scaling(r)
            
            # Handle terminal states
            if done and episode_steps != args.max_episode_steps:
                dw = True  # Dead or win, no next state
            else:
                dw = False

            # Store transition
            replay_buffer.store(s, a, a_logprob, r, s_, dw, done, mask)
            s = s_
            total_steps += 1
            
            # Update when batch is full
            if replay_buffer.count == args.batch_size:
                agent.update(replay_buffer, total_steps)
                replay_buffer.count = 0
            
            # Evaluate policy periodically
            if total_steps % args.evaluate_freq == 0:
                evaluate_num += 1
                evaluate_reward, env_fail_times, env_fail_proportion = evaluate_policy(args, env_evaluate, agent, state_norm)
                evaluate_rewards.append(evaluate_reward)
                
                env_evaluate.render()

                elapsed_time = time.time() - start_time
                print(f"Eval {evaluate_num}: Steps {total_steps}, Reward {evaluate_reward:.1f}, Fail cnt: {env_fail_times:.1f} Time {elapsed_time:.1f}s")
                
                # Log to tensorboard
                writer.add_scalar('Evaluate/Reward', evaluate_reward, global_step=total_steps)
                writer.add_scalar('Evaluate/FailCount', env_fail_times, global_step=total_steps)
                writer.add_scalar('Evaluate/FailProb', env_fail_proportion, global_step=total_steps)
                writer.add_scalar('Evaluate/Episode', episode_count, global_step=total_steps)
                writer.add_scalar('Evaluate/Utilization', env_evaluate.container_occ.sum() / env_evaluate.container_occ.size, global_step=total_steps)
                
                # Save model periodically
                if evaluate_num % args.save_freq == 0:
                    model_path = log_dir / f"model_steps_{total_steps}.pth"
                    save_dict = {
                        'actor_state_dict': agent.actor.state_dict(),
                        'critic_state_dict': agent.critic.state_dict(),
                        'state_norm_dict': state_norm.state_dict(),
                        'args': args,
                        'evaluate_rewards': evaluate_rewards,
                        'total_steps': total_steps
                    }
                    if args.use_reward_scaling:
                        save_dict['reward_scaling_dict'] = reward_scaling.state_dict()
                    torch.save(save_dict, model_path)
                    print(f"Model saved to {model_path}")
        
        episode_count += 1
        if episode_count % 50 == 0:
            elapsed_time = time.time() - start_time
            print(f"******** Episode {episode_count}, Steps {total_steps}, Last reward {episode_reward:.1f}, Fail steps: {acc_failed_steps} {(acc_failed_steps / acc_episode_steps):.2f}, Time {elapsed_time:.1f}s")
            acc_episode_steps = 0
            acc_failed_steps = 0

    # Save final model
    final_model_path = log_dir / "final_model.pth"
    save_dict = {
        'actor_state_dict': agent.actor.state_dict(),
        'critic_state_dict': agent.critic.state_dict(),
        'state_norm_dict': state_norm.state_dict(),
        'args': args,
        'evaluate_rewards': evaluate_rewards,
        'total_steps': total_steps
    }
    if args.use_reward_scaling:
        save_dict['reward_scaling_dict'] = reward_scaling.state_dict()
    torch.save(save_dict, final_model_path)
    
    # Save evaluation results
    results_path = log_dir / "evaluation_results.npy"
    np.save(results_path, np.array(evaluate_rewards))
    
    elapsed_time = time.time() - start_time
    print(f"\n=== Training Complete ===")
    print(f"Total time: {elapsed_time:.1f} seconds")
    print(f"Total steps: {total_steps}")
    print(f"Total episodes: {episode_count}")
    print(f"Final model saved to: {final_model_path}")
    print(f"Evaluation results saved to: {results_path}")
    
    if evaluate_rewards:
        print(f"Best evaluation reward: {max(evaluate_rewards):.1f}")
        print(f"Final evaluation reward: {evaluate_rewards[-1]:.1f}")
    
    writer.close()
    return final_model_path

def test(model_path: Path, episodes: int = 10):
    """Test the trained model"""
    
    if not model_path.exists():
        print(f"Model file not found: {model_path}")
        return False
    
    print(f"Loading model from {model_path}")
    
    # Load model and arguments
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
    args = checkpoint['args']
    
    # Create environment and agent
    env = make_env(eval=True)
    agent = PPO_discrete(args)
    
    # Load model weights
    agent.actor.load_state_dict(checkpoint['actor_state_dict'])
    agent.critic.load_state_dict(checkpoint['critic_state_dict'])
    
    # Setup normalization (assume it was used during training)
    state_norm = Normalization(shape=args.state_dim)
    if 'state_norm_dict' in checkpoint:
        state_norm.load_state_dict(checkpoint['state_norm_dict'])
        print("Loaded state normalization parameters")
    else:
        print("Warning: No state normalization parameters found in checkpoint")
    
    print(f"\n=== Testing PPO_discrete Model ===")
    print(f"Model: {model_path}")
    print(f"Test episodes: {episodes}")
    print("Starting evaluation...")
    
    rewards = []
    for ep in range(episodes):
        obs, _ = env.reset()
        s = obs
        if args.use_state_norm:
            s = state_norm(s, update=False)
        done = False
        ep_r = 0.0
        step = 0
        
        while not done:
            a = agent.evaluate(s)  # Deterministic action selection
            obs_, r, done, _, info = env.step(a)
            s_ = obs_
            if args.use_state_norm:
                s_ = state_norm(s_, update=False)
            ep_r += r
            s = s_
            step += 1
            
        rewards.append(ep_r)
        print(f"Episode {ep + 1}: Steps {step}, Reward {ep_r:.1f}")
    
    mean_reward = np.mean(rewards)
    std_reward = np.std(rewards)
    
    print(f"\n=== Test Results ===")
    print(f"Average reward: {mean_reward:.1f} ± {std_reward:.1f}")
    print(f"Min reward: {np.min(rewards):.1f}")
    print(f"Max reward: {np.max(rewards):.1f}")
    
    return True

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PPO_discrete for Online 3D Bin-Packing")
    parser.add_argument("--train", action="store_true", help="train the PPO_discrete agent")
    parser.add_argument("--test", action="store_true", help="evaluate a saved agent")
    parser.add_argument("--episodes", type=int, default=500, help="train episodes")
    parser.add_argument("--steps-per-ep", type=int, default=30, help="steps/episode during training")
    parser.add_argument("--model-path", type=Path, default="logs/ppo_discrete_binpack/final_model.pth", help="model path for testing")
    parser.add_argument("--gamma", type=float, default=0.95)
    args = parser.parse_args()

    if args.train:
        train(args.episodes, args.steps_per_ep, args.gamma)
    elif args.test:
        test(args.model_path, episodes=10)
    else:
        parser.print_help()