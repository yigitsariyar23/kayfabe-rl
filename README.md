# Kayfabe Agent: Professional Wrestling RL Environment

[![Tests](https://img.shields.io/badge/tests-11%20passed-green)](https://github.com/yigitsariyar23/kayfabe-rl)
[![Python](https://img.shields.io/badge/python-3.8+-blue)](https://python.org)
[![Gymnasium](https://img.shields.io/badge/gymnasium-0.29+-orange)](https://gymnasium.farama.org)

An event-driven reinforcement learning environment that simulates professional wrestling matches, where an AI agent learns to maximize crowd entertainment through strategic move selection and narrative pacing.

## 🎯 Overview

**Kayfabe Agent** is a single-agent PPO implementation that trains wrestlers to create entertaining matches by optimizing:

- **Crowd Excitement** (pop reactions)
- **Narrative Flow** (match pacing and phases)
- **Move Diversity** (avoiding repetitive actions)
- **Strategic Timing** (saving finishers for climactic moments)

Unlike traditional competitive RL, the goal is **entertainment optimization**, not victory.

## 🏗️ Architecture

- **21-feature observation space** capturing wrestler states, crowd reactions, and match context
- **25 discrete actions** representing authentic wrestling moves
- **Procedural combo system** that discovers entertaining move sequences automatically
- **Stochastic opponent** with configurable cooperation levels
- **Event-driven execution** with dynamic match phases

## 🚀 Quick Start

### Prerequisites

```bash
Python 3.8+
pip install -r requirements.txt
```

### Basic Training Run

```bash
# Train a new agent
python train.py --config configs/default.yaml

# Visualize a trained match
python visualize_match.py --model checkpoints/best_model.zip
```

## 📖 Detailed Usage Guide

### 1. Installation & Setup

#### Clone and Install Dependencies

```bash
git clone <repository-url>
cd kayfabe-agent
pip install -r requirements.txt
```

#### Virtual Environment (Recommended)

```bash
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# or
.venv\Scripts\activate     # Windows
pip install -r requirements.txt
```

#### Verify Installation

```bash
# Run tests to ensure everything works
python -m pytest tests/ -v

# Quick environment test
python -c "from environment.wrestling_env import WrestlingEnv; env = WrestlingEnv(); print('✅ Environment ready!')"
```

### 2. Configuration

#### Configuration File Structure

The `configs/default.yaml` contains all training parameters:

```yaml
environment:
  initial_stamina: 100
  initial_health: 100
  cooperation_range: [0.6, 0.95]

training:
  algorithm: "PPO"
  device: "auto" # GPU acceleration: "auto", "cuda", "cpu", or "cuda:0"
  gpu_memory_fraction: 0.8 # GPU memory usage (0.0-1.0)
  learning_rate_actor: 0.0003
  total_timesteps: 3000000
  num_parallel_envs: 8
  batch_size: 2048

evaluation:
  eval_frequency: 50000
  num_eval_episodes: 20

logging:
  use_tensorboard: true
  checkpoint_frequency: 100000
```

#### Key Configuration Parameters

| Parameter             | Description                           | Default     |
| --------------------- | ------------------------------------- | ----------- |
| `total_timesteps`     | Total training steps (3M recommended) | 3,000,000   |
| `num_parallel_envs`   | Parallel environments for training    | 8           |
| `cooperation_range`   | Opponent cooperation level range      | [0.6, 0.95] |
| `learning_rate_actor` | PPO actor learning rate               | 0.0003      |
| `batch_size`          | PPO batch size                        | 2048        |

| Parameter                                   | Description                       | Default     |
| ------------------------------------------- | --------------------------------- | ----------- |
| `curriculum_learning.enabled`               | Enable curriculum learning        | true        |
| `curriculum_learning.initial_cooperation`   | Starting opponent difficulty      | [0.8, 0.95] |
| `curriculum_learning.final_cooperation`     | Final opponent difficulty         | [0.4, 0.8]  |
| `curriculum_learning.curriculum_steps`      | Steps to reach final difficulty   | 500000      |
| `curriculum_learning.performance_threshold` | Reward threshold for acceleration | 50.0        |

### 🎓 Curriculum Learning

Kayfabe Agent implements **curriculum learning** to improve training stability and final performance:

- **Progressive Difficulty**: Starts with cooperative opponents, gradually increases challenge
- **Performance-Based Adjustment**: Difficulty increases faster if agent performs well
- **Smooth Transitions**: Linear interpolation between difficulty levels

#### How It Works

1. **Easy Start**: High cooperation opponents (easy to beat, focus on learning basics)
2. **Gradual Increase**: Cooperation decreases over training (opponents become more challenging)
3. **Performance Boost**: If agent exceeds reward threshold, difficulty increases faster
4. **Final Challenge**: Low cooperation opponents (requires full strategy mastery)

#### Benefits

- **Faster Learning**: Agent masters fundamentals before facing complex scenarios
- **Better Convergence**: Avoids getting stuck in local optima early in training
- **Higher Final Performance**: Agent learns robust strategies against varied opponents

#### Configuration

```yaml
training:
  curriculum_learning:
    enabled: true # Enable/disable curriculum
    initial_cooperation: [0.8, 0.95] # Easy opponents (high cooperation)
    final_cooperation: [0.4, 0.8] # Hard opponents (low cooperation)
    curriculum_steps: 500000 # Steps to reach final difficulty
    performance_threshold: 50.0 # Reward threshold for acceleration
```

### Why No GPU Acceleration?

**TL;DR**: GPU training with Stable-Baselines3 and MLP policies is **slower** than CPU training due to data transfer overhead.

#### Technical Explanation

Stable-Baselines3 (SB3) is optimized for **CNN-based policies** (vision tasks), where GPU acceleration provides significant speedup. However, for **MLP policies** (like our 21-feature wrestling environment), the computational benefits of GPU are outweighed by:

1. **Data Transfer Bottleneck**: Small neural networks create frequent CPU↔GPU data transfers
2. **Memory Latency**: GPU memory access patterns aren't optimized for small batch sizes
3. **Overhead Costs**: CUDA kernel launch overhead exceeds computation time for simple networks

#### Performance Comparison

- **MLP Policy on GPU**: ~30-50% slower than CPU
- **CNN Policy on GPU**: ~5-10x faster than CPU
- **Our Use Case**: CPU training is optimal for the current architecture

#### When GPU Would Help

GPU acceleration becomes beneficial with:

- Large neural networks (CNNs, Transformers)
- High-dimensional observation spaces (images, complex state representations)
- Large batch sizes that can saturate GPU compute units

#### Alternative Frameworks

If you need GPU acceleration, consider:

- **Ray RLlib**: Better GPU utilization for distributed training
- **Custom PyTorch**: Direct implementation for complex architectures
- **CNN-based policies**: For vision or high-dimensional inputs

### 3. Training

#### Basic Training

```bash
# Train with default configuration
python train.py --config configs/default.yaml

# Train with custom checkpoint directory
python train.py --config configs/default.yaml --checkpoint-dir my_training_run
```

#### Training Options

```bash
python train.py [OPTIONS]

Options:
  --config CONFIG          Path to configuration file (default: configs/default.yaml)
  --checkpoint-dir DIR     Directory to save checkpoints (default: checkpoints/)
  --framework FRAMEWORK    RL framework: 'sb3' or 'rllib' (default: sb3)
```

#### Training Output

During training, you'll see:

```
Kayfabe Agent - Single-Agent Wrestling Training
==================================================
Configuration: configs/default.yaml
Checkpoint directory: checkpoints/
Framework: sb3
Total timesteps: 3,000,000

Starting training for 3,000,000 timesteps...
Using 8 parallel environments
...
Timesteps: 100,000/3,000,000
  Episode reward mean: 45.23
  Episode length mean: 23.45
  Saved checkpoint to checkpoints/checkpoint_100000_steps.zip
...
```

#### Monitoring Training

```bash
# View TensorBoard logs
tensorboard --logdir runs/

# Then open http://localhost:6006 in your browser
```

### 4. Evaluation & Visualization

#### Evaluate Trained Model

```bash
# Evaluate model performance
python visualize_match.py --model checkpoints/final_model.zip --num-episodes 10
```

#### Visualize Single Match

```bash
# Watch a single match with detailed output
python visualize_match.py --model checkpoints/best_model.zip --num-episodes 1
```

#### Visualization Options

```bash
python visualize_match.py [OPTIONS]

Options:
  --model MODEL            Path to trained model (.zip for SB3, dir for RLlib)
  --config CONFIG          Configuration file (default: configs/default.yaml)
  --framework FRAMEWORK    Framework used: 'sb3' or 'rllib' (default: sb3)
  --num-episodes N         Number of matches to visualize (default: 1)
  --save                   Save match data to file
  --output FILE            Output file path (default: match_visualizations.txt)
  --analyze                Show detailed strategy analysis
  --stochastic             Use stochastic policy (random sampling)
```

#### Sample Output

```
MATCH #1 - Babyface
================================================================================
Role: Babyface
Crowd Expectation: Medium
Opponent Cooperation: 0.73
--------------------------------------------------------------------------------
Event | Move                    | Reward    | Crowd    | Phase      | Stamina
--------------------------------------------------------------------------------
1     | IRISH_WHIP             | 1.20      | 50.6     | Opening    | 95
2     | CLOTHESLINE            | 8.45      | 59.1     | Opening    | 90
3     | PLAY_TO_CROWD          | 6.30      | 65.4     | Opening    | 90
4     | SUPLEX                 | 10.25     | 75.7     | Heat       | 82
5     | PIN_ATTEMPT            | 12.80     | 88.5     | Heat       | 77
  🎯 NEAR-FALL! (Total: 1)
...
```

### 5. Match Analysis

#### Strategy Analysis

Use the `--analyze` flag to get detailed insights:

```bash
python visualize_match.py --model checkpoints/best_model.zip --analyze --num-episodes 5
```

This provides:

- **Move diversity metrics**
- **Phase distribution analysis**
- **High-pop moment identification**
- **Combo sequence analysis**

#### Understanding Match Dynamics

**Match Phases:**

- **Opening (0-20%)**: Feeling out, establishing characters
- **Heat (20-60%)**: Main action, tension building
- **Comeback (60-85%)**: Dramatic reversal, near-falls
- **Finish (85-100%)**: Climax, finisher sequences

**Roles:**

- **Heel (0)**: Villain - boos are good, taunts generate "heat"
- **Babyface (1)**: Hero - cheers are good, comebacks generate big pops

### 6. Custom Training Configurations

#### Quick Training (for testing)

```yaml
# configs/quick_train.yaml
training:
  total_timesteps: 100000 # Reduced for quick iteration
  num_parallel_envs: 4
  batch_size: 1024

evaluation:
  eval_frequency: 10000
```

#### High-Quality Training

```yaml
# configs/high_quality.yaml
training:
  total_timesteps: 10000000 # 10M for better convergence
  num_parallel_envs: 16
  learning_rate_actor: 0.0001
  batch_size: 4096
```

### 7. Troubleshooting

#### Common Issues

**1. Import Errors**

```bash
# Ensure you're in the virtual environment
source .venv/bin/activate
pip install -r requirements.txt
```

**2. CUDA/GPU Issues**

```bash
# Force CPU training if GPU issues
# Edit config to add: device: 'cpu'
```

**3. Memory Issues**

```bash
# Reduce parallel environments
# Edit config: num_parallel_envs: 2
```

**4. Training Not Converging**

- Check TensorBoard for reward trends
- Try adjusting learning rates
- Ensure opponent cooperation range is appropriate

#### Debug Mode

```bash
# Run single environment test
python -c "
from environment.wrestling_env import WrestlingEnv
env = WrestlingEnv()
obs, info = env.reset()
print('Initial observation shape:', obs.shape)
print('Agent role:', 'Heel' if info['role'] == 'Heel' else 'Babyface')
"
```

### 8. Advanced Usage

#### Custom Opponent Behavior

Modify `cooperation_range` in config:

- `[0.9, 0.95]`: Very cooperative (easy training)
- `[0.5, 0.7]`: Challenging opponent
- `[0.1, 0.3]`: Very difficult (adversarial)

#### Environment Customization

```python
from environment.wrestling_env import WrestlingEnv

# Custom configuration
config = {
    'cooperation_range': [0.8, 0.9],
    'initial_stamina': 120,
    'initial_health': 120
}

env = WrestlingEnv(config=config)
```

#### Analyzing Training Results

```python
# Load and analyze saved model
from stable_baselines3 import PPO

model = PPO.load("checkpoints/best_model.zip")
# Use visualize_match.py for analysis
```

### 9. File Structure

```
kayfabe-agent/
├── environment/           # Core environment code
│   ├── wrestling_env.py  # Main Gymnasium environment
│   ├── constants.py      # Actions, moves, and properties
│   ├── opponent.py       # Opponent behavior simulation
│   └── __pycache__/
├── configs/              # Configuration files
│   └── default.yaml      # Default training parameters
├── tests/                # Unit tests
│   └── test_wrestling_env.py
├── checkpoints/          # Saved models (created during training)
├── runs/                 # TensorBoard logs (created during training)
├── train.py             # Training script
├── visualize_match.py   # Evaluation and visualization
├── requirements.txt     # Python dependencies
├── README.md           # This file
└── project_brief.md    # Detailed technical documentation
```

### 10. Performance Tips

#### Training Optimization

1. **GPU Usage**: Ensure CUDA is available for faster training
2. **Parallel Environments**: Use more environments for sample efficiency
3. **Batch Size**: Larger batches generally improve stability
4. **Learning Rate**: Start with 3e-4, adjust based on convergence

#### Memory Management

- **RAM**: ~8GB recommended for 8 parallel environments
- **GPU**: ~2GB VRAM for training, ~500MB for inference
- **Disk**: ~10GB for checkpoints and logs

### 11. Contributing

#### Code Style

- Follow PEP 8 guidelines
- Add docstrings to all public functions
- Include type hints
- Add tests for new features

#### Adding New Moves

1. Add to `constants.py` MOVE_PROPERTIES
2. Update stamina costs in `wrestling_env.py`
3. Add to action enum in `constants.py`
4. Update tests

### 12. License & Attribution

This project implements the research described in `project_brief.md`. For academic use, please cite:

```
@misc{kayfabe-agent,
  title={Kayfabe Agent: Entertainment Optimization in Professional Wrestling RL},
  author={Your Name},
  year={2024}
}
```

---

## 🎪 Show Time!

Ready to train your wrestling AI? Start with:

```bash
python train.py --config configs/default.yaml
```

Then watch the entertainment unfold:

```bash
python visualize_match.py --model checkpoints/final_model.zip --analyze
```

**May the best kayfabe win!** 💪🤼‍♂️</content>
</xai:function_call">The README.md file has been created with comprehensive usage instructions for training, running, and controlling the Kayfabe Agent. The guide covers everything from quick start to advanced usage, troubleshooting, and performance tips.
