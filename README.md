# Hybrid Heuristic Proximal Policy Optimization (HHPPO)

An revision of Hybrid Heuristic Proximal Policy Optimization for online 2D bin-packing tasks, based on Hu et al. (2024). This project integrates heuristic algorithms with deep reinforcement learning (PPO) to solve 2D bin-packing problems efficiently.

## What is HHPPO?

HHPPO combines traditional heuristic methods (like Deepest-Bottom-Left-with-Fill scoring) with modern deep reinforcement learning to solve the challenging problem of 3D bin packing. The system:

- Uses a **2D grid representation** for container space
- Employs **extreme points** as dynamic placement candidates
- Integrates **DBLF (Deepest-Bottom-Left-with-Fill) heuristic** for optimal placement decisions
- Applies **PPO implementation** for enhanced learning
- Handles **partial support constraints** ensuring realistic item placement

## Training and Testing

### Dependencies

Install the required dependencies:

```bash
pip install torch numpy matplotlib gymnasium
```

### Training Models

#### Custom PPO_discrete (Recommended)
```bash
# Train
python src/train.py --train --episodes 3000 --steps-per-ep 256 --gamma 0.95
```

### Testing Trained Models

#### Testing Models
```bash
# Test
python src/train.py --test --model-path ./logs/ppo/final_model.pth

# Visualize 2D-bin-packing
python src/test_visualize.py --model-path ./logs/ppo/final_model.pth

# Compare with Heuristic model
python src/compare_algorithms.py --model-path ./logs/ppo/final_model.pth
```

## Training Curve Monitoring

### TensorBoard Integration

The training process automatically logs metrics to TensorBoard. To monitor training progress:

```bash
tensorboard --logdir logs/ppo/
```

Navigate to `http://localhost:6006` to view:
- **Reward curves** over training episodes
- **Loss metrics** for actor and critic networks
- **Learning rate schedules**
- **Policy entropy** and other optimization metrics

### Monitoring Training Progress

During training, the console displays:
```
Episode 50/200 - Avg Reward: 120.5 - Steps: 1500 - Time: 45.2s
```

Key metrics to monitor:
- **Average Reward**: Should steadily increase
- **Reward Standard Deviation**: Should stabilize over time
- **Episode Length**: Indicates model learning to place more items

## Project Structure

```
├── src/                    # Source code
│   ├── env.py             # 2D bin-packing environment
│   ├── train.py  # Custom PPO training
│   ├── test_visualize.py  # Comprehensive testing with visualization
│   └── ppo_discrete/      # PPO implementation with optimizations
└── logs/                  # Training logs and saved models
```

## Performance

### Comparison with heuristic algorithm
| Model | Space Utilization | 
| ---- | ---- |
| Heuristic EP | 85.53% | 
| Reinforcement Learning | 83.71% | 