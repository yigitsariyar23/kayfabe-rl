"""
Training script for Kayfabe Agent
Single-Agent PPO training for wrestling simulation
"""

import argparse
import yaml
from pathlib import Path
import numpy as np
import gymnasium as gym

# Import your environment
from environment.wrestling_env import WrestlingEnv

# Try Stable-Baselines3 first (simpler for single-agent)
try:
    from stable_baselines3.common.callbacks import BaseCallback
    USING_SB3 = True
except ImportError:
    USING_SB3 = False
    print("Warning: Stable-Baselines3 not installed. Install with: pip install stable-baselines3")


class CurriculumScheduler:
    """
    Curriculum learning scheduler for dynamic difficulty adjustment.

    Gradually decreases opponent cooperation (increases difficulty) based on:
    1. Training progress (linear schedule)
    2. Agent performance (adaptive adjustment)
    3. Near-fall achievement (prioritize pin-building strategies)
    """

    def __init__(self, config: dict):
        """Initialize curriculum scheduler with configuration."""
        self.curriculum_config = config.get('training', {}).get('curriculum_learning', {})
        self.enabled = self.curriculum_config.get('enabled', False)

        if not self.enabled:
            self.current_cooperation = config['training'].get('cooperation_range', [0.6, 0.95])
            return

        # Curriculum parameters
        self.initial_cooperation = self.curriculum_config.get('initial_cooperation', [0.8, 0.95])
        self.final_cooperation = self.curriculum_config.get('final_cooperation', [0.4, 0.8])
        self.curriculum_steps = self.curriculum_config.get('curriculum_steps', 500000)
        self.performance_threshold = self.curriculum_config.get('performance_threshold', 50.0)
        self.near_fall_threshold = self.curriculum_config.get('near_fall_threshold', 2.0)  # Near-falls per episode
        self.evaluation_window = self.curriculum_config.get('evaluation_window', 10000)
        self.min_cooperation_decrease = self.curriculum_config.get('min_cooperation_decrease', 0.05)

        # Initialize state
        self.current_cooperation = self.initial_cooperation.copy()
        self.total_steps = 0
        self.last_evaluation_step = 0
        self.recent_rewards = []
        self.recent_near_falls = []  # Track near-fall performance
        self.curriculum_progress = 0.0

        print("🎓 Curriculum Learning Enabled:")
        print(f"   Initial cooperation: {self.initial_cooperation}")
        print(f"   Final cooperation: {self.final_cooperation}")
        print(f"   Curriculum duration: {self.curriculum_steps:,} steps")

    def get_current_cooperation_range(self) -> list:
        """Get the current cooperation range for opponent difficulty."""
        if not self.enabled:
            return self.current_cooperation
        return self.current_cooperation

    def update_curriculum(self, total_steps: int, recent_reward: float = None, recent_near_falls: float = None) -> bool:
        """
        Update curriculum difficulty based on training progress and performance.

        Args:
            total_steps: Total training steps completed
            recent_reward: Recent average reward (optional, for performance-based adjustment)
            recent_near_falls: Recent average near-falls per episode (prioritize pin-building)

        Returns:
            bool: True if difficulty was adjusted
        """
        if not self.enabled:
            return False

        self.total_steps = total_steps
        difficulty_changed = False

        # Update curriculum progress (0.0 to 1.0)
        self.curriculum_progress = min(1.0, total_steps / self.curriculum_steps)

        # Linear curriculum progression
        progress_factor = self.curriculum_progress
        new_cooperation = [
            self.initial_cooperation[0] + progress_factor * (self.final_cooperation[0] - self.initial_cooperation[0]),
            self.initial_cooperation[1] + progress_factor * (self.final_cooperation[1] - self.initial_cooperation[1])
        ]

        # Performance-based adjustment (if reward data available)
        if recent_reward is not None:
            self.recent_rewards.append(recent_reward)
            if len(self.recent_rewards) > 10:  # Keep last 10 evaluations
                self.recent_rewards.pop(0)

            avg_recent_reward = sum(self.recent_rewards) / len(self.recent_rewards)

            # If agent is performing well above threshold, accelerate difficulty increase
            if avg_recent_reward > self.performance_threshold:
                # Slightly decrease cooperation more aggressively
                performance_boost = min(0.1, (avg_recent_reward - self.performance_threshold) / 100.0)
                new_cooperation[0] = max(self.final_cooperation[0],
                                       new_cooperation[0] - performance_boost)
                new_cooperation[1] = max(self.final_cooperation[1],
                                       new_cooperation[1] - performance_boost)

        # Near-fall based adjustment (prioritize pin-building strategies)
        if recent_near_falls is not None:
            self.recent_near_falls.append(recent_near_falls)
            if len(self.recent_near_falls) > 5:  # Keep last 5 evaluations for near-falls
                self.recent_near_falls.pop(0)

            avg_recent_near_falls = sum(self.recent_near_falls) / len(self.recent_near_falls)

            # If agent is achieving good near-fall numbers, accelerate difficulty increase
            if avg_recent_near_falls >= self.near_fall_threshold:
                near_fall_boost = min(0.08, (avg_recent_near_falls - self.near_fall_threshold) * 0.1)
                new_cooperation[0] = max(self.final_cooperation[0],
                                       new_cooperation[0] - near_fall_boost)
                new_cooperation[1] = max(self.final_cooperation[1],
                                       new_cooperation[1] - near_fall_boost)

        # Apply minimum cooperation decrease to prevent oscillation
        if total_steps - self.last_evaluation_step >= self.evaluation_window:
            old_cooperation = self.current_cooperation.copy()
            self.current_cooperation = new_cooperation

            # Check if difficulty actually changed significantly
            cooperation_change = abs(sum(old_cooperation) - sum(new_cooperation)) / 2
            if cooperation_change >= self.min_cooperation_decrease:
                difficulty_changed = True
                self.last_evaluation_step = total_steps

                print("📈 Curriculum Update:")
                print(f"   Step: {total_steps:,}")
                print(f"   Progress: {self.curriculum_progress:.1%}")
                print(".2f")
                if recent_reward is not None:
                    print(".1f")
                if recent_near_falls is not None:
                    print(".1f")
        return difficulty_changed

    def get_curriculum_status(self) -> dict:
        """Get current curriculum status for logging."""
        if not self.enabled:
            return {"enabled": False}

        return {
            "enabled": True,
            "progress": self.curriculum_progress,
            "current_cooperation": self.current_cooperation,
            "initial_cooperation": self.initial_cooperation,
            "final_cooperation": self.final_cooperation,
            "total_steps": self.total_steps,
            "avg_recent_reward": sum(self.recent_rewards) / len(self.recent_rewards) if self.recent_rewards else None,
            "avg_recent_near_falls": sum(self.recent_near_falls) / len(self.recent_near_falls) if self.recent_near_falls else None,
            "near_fall_threshold": self.near_fall_threshold
        }


class CurriculumCallback(BaseCallback):
    """
    Callback for updating curriculum difficulty during training.
    """

    def __init__(self, curriculum_scheduler: CurriculumScheduler, config: dict,
                 train_env, eval_env, verbose: int = 0):
        super().__init__(verbose)
        self.curriculum_scheduler = curriculum_scheduler
        self.config = config
        self.train_env = train_env
        self.eval_env = eval_env
        self.last_log_step = 0
        self.environments_recreated = False

    def _on_step(self) -> bool:
        """Update curriculum on each step."""
        current_step = self.num_timesteps

        # Get recent reward and near-fall data for curriculum adjustment
        recent_reward = None
        recent_near_falls = None
        if hasattr(self.locals, 'infos') and self.locals['infos']:
            # Try to extract episode reward and near-falls from the most recent info
            for info in reversed(self.locals['infos']):
                if 'episode' in info and 'r' in info['episode']:
                    recent_reward = info['episode']['r']
                if 'near_falls' in info:
                    recent_near_falls = info['near_falls']
                # Break if we have both pieces of information
                if recent_reward is not None and recent_near_falls is not None:
                    break

        # Update curriculum
        difficulty_changed = self.curriculum_scheduler.update_curriculum(
            current_step, recent_reward, recent_near_falls
        )

        # If difficulty changed significantly, we could recreate environments here
        # For now, we'll rely on the reset() method to pick up new cooperation ranges

        # Log curriculum status periodically
        if current_step - self.last_log_step >= 50000:  # Every 50k steps
            status = self.curriculum_scheduler.get_curriculum_status()
            if status["enabled"]:
                print("\n📊 Curriculum Status:")
                print(f"   Progress: {status['progress']:.1%}")
                print(".2f")
                if status.get('avg_recent_reward') is not None:
                    print(".1f")
                if status.get('avg_recent_near_falls') is not None:
                    print(".1f")
            self.last_log_step = current_step

        return True


class DynamicCooperationEnv(gym.Wrapper):
    """
    Wrapper that allows dynamic adjustment of opponent cooperation during training.
    """

    def __init__(self, env, curriculum_scheduler: CurriculumScheduler):
        super().__init__(env)
        self.curriculum_scheduler = curriculum_scheduler
        self._update_cooperation_range()

    def _update_cooperation_range(self):
        """Update the environment's cooperation range from curriculum scheduler."""
        if hasattr(self.env, 'opponent_controller'):
            cooperation_range = self.curriculum_scheduler.get_current_cooperation_range()
            self.env.opponent_controller.cooperation_range = cooperation_range

    def reset(self, **kwargs):
        """Reset environment and update cooperation range."""
        self._update_cooperation_range()
        return self.env.reset(**kwargs)

    def step(self, action):
        """Step environment (cooperation range already updated in reset)."""
        return self.env.step(action)

# Try Stable-Baselines3 first (simpler for single-agent)
try:
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
    from stable_baselines3.common.monitor import Monitor
    USING_SB3 = True
except ImportError:
    USING_SB3 = False

# Fallback to RLlib
try:
    import ray
    from ray.rllib.algorithms.ppo import PPOConfig
    USING_RLLIB = True
except ImportError:
    USING_RLLIB = False
    if not USING_SB3:
        print("Warning: Neither Stable-Baselines3 nor Ray RLlib installed.")


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file"""
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        if config is None:
            raise ValueError(f"Configuration file {config_path} is empty or invalid")
        return config
    except FileNotFoundError:
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    except yaml.YAMLError as e:
        raise ValueError(f"Error parsing YAML configuration: {e}")
    except Exception as e:
        raise RuntimeError(f"Unexpected error loading configuration: {e}")


def validate_config(config: dict):
    """Validate that required configuration keys exist"""
    required_keys = ['training', 'environment', 'evaluation', 'logging']
    for key in required_keys:
        if key not in config:
            raise ValueError(f"Missing required configuration section: '{key}'")

    # Validate training section has required keys
    training_required = ['total_timesteps', 'learning_rate_actor', 'batch_size', 'gamma']
    for key in training_required:
        if key not in config['training']:
            raise ValueError(f"Missing required training configuration: '{key}'")


def _setup_training_environment_sb3(config: dict, curriculum_scheduler: CurriculumScheduler = None):
    """Set up training and evaluation environments for SB3."""
    env_config = config.get('environment', {})

    # Use curriculum scheduler's cooperation range if available, otherwise use config
    if curriculum_scheduler and curriculum_scheduler.enabled:
        env_config['cooperation_range'] = curriculum_scheduler.get_current_cooperation_range()
        env_config['curriculum_scheduler'] = curriculum_scheduler  # Pass scheduler to env
    else:
        env_config['cooperation_range'] = config['training'].get('cooperation_range', [0.6, 0.95])

    # Create vectorized training environment
    train_env = make_vec_env(
        WrestlingEnv,
        n_envs=config['training'].get('num_parallel_envs', 8),
        env_kwargs={'config': env_config}
    )

    # Create evaluation environment
    eval_env = Monitor(WrestlingEnv(config=env_config))

    return train_env, eval_env, env_config


def _create_ppo_model_sb3(config: dict, env):
    """Create PPO model with configuration."""
    return PPO(
        'MlpPolicy',
        env,
        learning_rate=config['training']['learning_rate_actor'],
        n_steps=config['training'].get('n_steps', 2048),
        batch_size=config['training']['batch_size'],
        n_epochs=config['training']['num_epochs'],
        gamma=config['training']['gamma'],
        gae_lambda=config['training']['gae_lambda'],
        clip_range=config['training']['clip_ratio'],
        ent_coef=config['training']['entropy_coefficient'],
        vf_coef=config['training']['value_loss_coefficient'],
        max_grad_norm=config['training']['max_grad_norm'],
        tensorboard_log=config['logging'].get('tensorboard_log_dir', './runs'),
        verbose=1,
        device='cpu'
    )


def _setup_callbacks_sb3(config: dict, checkpoint_dir: str, eval_env):
    """Set up training callbacks."""
    checkpoint_callback = CheckpointCallback(
        save_freq=config['logging']['checkpoint_frequency'],
        save_path=checkpoint_dir,
        name_prefix='checkpoint'
    )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=checkpoint_dir,
        log_path=checkpoint_dir,
        eval_freq=config['evaluation']['eval_frequency'],
        deterministic=True,
        render=False
    )

    return [checkpoint_callback, eval_callback]


def _check_progress_bar_dependencies():
    """Check if progress bar dependencies are available."""
    try:
        import tqdm
        import rich
        return True
    except ImportError:
        print("Note: Progress bar disabled (tqdm/rich not installed). Install with: pip install tqdm rich")
        return False


def train_sb3(config: dict, checkpoint_dir: str = None):
    """
    Train using Stable-Baselines3 (Recommended for single-agent)
    """
    if not USING_SB3:
        raise ImportError("Stable-Baselines3 not installed")

    # Initialize curriculum scheduler
    curriculum_scheduler = CurriculumScheduler(config)

    # Set up environments
    train_env, eval_env, _ = _setup_training_environment_sb3(config, curriculum_scheduler)

    # Create model
    model = _create_ppo_model_sb3(config, train_env)

    # Set up callbacks
    base_callbacks = _setup_callbacks_sb3(config, checkpoint_dir, eval_env)

    # Add curriculum callback if curriculum learning is enabled
    if curriculum_scheduler.enabled:
        curriculum_callback = CurriculumCallback(
            curriculum_scheduler, config, train_env, eval_env, verbose=1
        )
        callbacks = base_callbacks + [curriculum_callback]
    else:
        callbacks = base_callbacks

    # Training configuration
    total_timesteps = config['training']['total_timesteps']
    num_parallel_envs = config['training'].get('num_parallel_envs', 8)

    print(f"Starting training for {total_timesteps:,} timesteps...")
    print(f"Using {num_parallel_envs} parallel environments")

    if curriculum_scheduler.enabled:
        print("🎓 Curriculum Learning: ACTIVE")
        print(f"   Starting cooperation: {curriculum_scheduler.initial_cooperation}")
        print(f"   Target cooperation: {curriculum_scheduler.final_cooperation}")
    else:
        print("🎓 Curriculum Learning: DISABLED")

    # Train model
    use_progress_bar = _check_progress_bar_dependencies()
    model.learn(
        total_timesteps=total_timesteps,
        callback=callbacks,
        progress_bar=use_progress_bar
    )

    # Save final model
    final_path = Path(checkpoint_dir) / 'final_model'
    model.save(str(final_path))
    print(f"\nTraining complete! Final model saved to {final_path}")

    return model


def _create_rllib_config(config: dict):
    """Create PPO configuration for Ray RLlib."""
    env_config = config.get('environment', {})
    env_config['cooperation_range'] = config['training'].get('cooperation_range', [0.6, 0.95])

    return (
        PPOConfig()
        .environment(WrestlingEnv, env_config=env_config)
        .framework("torch")
        .training(
            train_batch_size=config['training']['batch_size'],
            sgd_minibatch_size=config['training']['minibatch_size'],
            num_sgd_iter=config['training']['num_epochs'],
            lr=config['training']['learning_rate_actor'],
            gamma=config['training']['gamma'],
            lambda_=config['training']['gae_lambda'],
            clip_param=config['training']['clip_ratio'],
            entropy_coeff=config['training']['entropy_coefficient'],
            vf_loss_coeff=config['training']['value_loss_coefficient'],
            max_grad_norm=config['training']['max_grad_norm'],
        )
        .rollouts(
            num_rollout_workers=config['training']['num_parallel_envs'],
            num_envs_per_worker=1,
        )
        .resources(
            num_gpus=0,  # CPU-only training
        )
    )


def _log_training_progress(result: dict, timesteps: int, total_timesteps: int):
    """Log training progress metrics."""
    print(f"\nTimesteps: {timesteps:,}/{total_timesteps:,}")
    print(f"  Episode reward mean: {result.get('episode_reward_mean', 0):.2f}")
    print(f"  Episode length mean: {result.get('episode_len_mean', 0):.2f}")


def _handle_training_checkpoint(algo, timesteps: int, checkpoint_freq: int, checkpoint_dir: str):
    """Handle checkpoint saving during training."""
    if timesteps % checkpoint_freq == 0:
        checkpoint_path = algo.save(checkpoint_dir)
        print(f"  Saved checkpoint to {checkpoint_path}")


def _handle_training_evaluation(algo, timesteps: int, eval_freq: int, config: dict):
    """Handle evaluation during training."""
    if timesteps % eval_freq == 0:
        eval_results = evaluate_policy_rllib(algo, config)
        print(f"  Evaluation - Avg reward: {eval_results['avg_reward']:.2f}")


def train_rllib(config: dict, checkpoint_dir: str = None):
    """
    Train using Ray RLlib (Alternative for single-agent)
    """
    if not USING_RLLIB:
        raise ImportError("Ray RLlib not installed")

    # Initialize curriculum scheduler
    curriculum_scheduler = CurriculumScheduler(config)

    ray.init()

    # Create and build algorithm
    ppo_config = _create_rllib_config(config)
    algo = ppo_config.build()

    # Training configuration
    total_timesteps = config['training']['total_timesteps']
    checkpoint_freq = config['logging']['checkpoint_frequency']
    eval_freq = config['evaluation']['eval_frequency']

    timesteps = 0
    print(f"Starting training for {total_timesteps:,} timesteps...")

    # Training loop
    while timesteps < total_timesteps:
        result = algo.train()
        timesteps = result['num_env_steps_trained']

        # Log progress and handle checkpoints/evaluation
        _log_training_progress(result, timesteps, total_timesteps)
        _handle_training_checkpoint(algo, timesteps, checkpoint_freq, checkpoint_dir)
        _handle_training_evaluation(algo, timesteps, eval_freq, config)

    # Save final model
    final_path = algo.save(checkpoint_dir)
    print(f"\nTraining complete! Final model saved to {final_path}")

    algo.stop()
    ray.shutdown()

    return algo


def evaluate_policy_sb3(model, config: dict, num_episodes: int = 10) -> dict:
    """Evaluate trained policy (SB3) - Enhanced with near-fall focused metrics"""
    env_config = config.get('environment', {})
    env_config['cooperation_range'] = config['training'].get('cooperation_range', [0.6, 0.95])
    env = WrestlingEnv(config=env_config)

    rewards = []
    crowd_excitements = []
    near_falls = []
    episode_lengths = []
    pin_attempts = []
    unique_moves = []

    for episode in range(num_episodes):
        obs, info = env.reset()
        done = False
        episode_reward = 0
        episode_crowd = []
        episode_events = 0
        episode_pin_attempts = 0
        episode_moves = set()

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            # Ensure action is a scalar (convert from array if needed)
            action_scalar = int(action) if hasattr(action, '__iter__') else action
            obs, reward, terminated, truncated, info = env.step(action_scalar)

            episode_reward += reward
            episode_crowd.append(info['crowd_excitement'])
            episode_events += 1

            # Track pin attempts (PIN_ATTEMPT action = 22)
            if action_scalar == 22:  # PIN_ATTEMPT
                episode_pin_attempts += 1

            # Track unique moves used
            episode_moves.add(action_scalar)

            done = terminated or truncated

        rewards.append(episode_reward)
        crowd_excitements.append(np.mean(episode_crowd))
        near_falls.append(info['near_falls'])
        episode_lengths.append(episode_events)
        pin_attempts.append(episode_pin_attempts)
        unique_moves.append(len(episode_moves))

    # Calculate near-fall focused metrics
    avg_near_falls = np.mean(near_falls)
    avg_episode_length = np.mean(episode_lengths)
    near_fall_efficiency = avg_near_falls / avg_episode_length if avg_episode_length > 0 else 0
    pin_success_rate = avg_near_falls / np.mean(pin_attempts) if np.mean(pin_attempts) > 0 else 0

    return {
        'avg_reward': np.mean(rewards),
        'std_reward': np.std(rewards),
        'avg_crowd_excitement': np.mean(crowd_excitements),
        'avg_near_falls': avg_near_falls,
        'near_fall_efficiency': near_fall_efficiency,  # Near-falls per event
        'pin_attempt_success_rate': pin_success_rate,  # Near-falls per pin attempt
        'avg_unique_moves': np.mean(unique_moves),
        'avg_episode_length': avg_episode_length
    }


def evaluate_policy_rllib(algo, config: dict, num_episodes: int = 10) -> dict:
    """Evaluate trained policy (RLlib) - Enhanced with near-fall focused metrics"""
    env_config = config.get('environment', {})
    env_config['cooperation_range'] = config['training'].get('cooperation_range', [0.6, 0.95])
    env = WrestlingEnv(config=env_config)

    rewards = []
    near_falls = []
    episode_lengths = []
    pin_attempts = []
    unique_moves = []

    for episode in range(num_episodes):
        obs, info = env.reset()
        done = False
        episode_reward = 0
        episode_events = 0
        episode_pin_attempts = 0
        episode_moves = set()

        while not done:
            action = algo.compute_single_action(obs)
            # Ensure action is a scalar (convert from array if needed)
            action_scalar = int(action) if hasattr(action, '__iter__') else action
            obs, reward, terminated, truncated, info = env.step(action_scalar)

            episode_reward += reward
            episode_events += 1

            # Track pin attempts (PIN_ATTEMPT action = 22)
            if action_scalar == 22:  # PIN_ATTEMPT
                episode_pin_attempts += 1

            # Track unique moves used
            episode_moves.add(action_scalar)

            done = terminated or truncated

        rewards.append(episode_reward)
        near_falls.append(info['near_falls'])
        episode_lengths.append(episode_events)
        pin_attempts.append(episode_pin_attempts)
        unique_moves.append(len(episode_moves))

    # Calculate near-fall focused metrics
    avg_near_falls = np.mean(near_falls)
    avg_episode_length = np.mean(episode_lengths)
    near_fall_efficiency = avg_near_falls / avg_episode_length if avg_episode_length > 0 else 0
    pin_success_rate = avg_near_falls / np.mean(pin_attempts) if np.mean(pin_attempts) > 0 else 0

    return {
        'avg_reward': np.mean(rewards),
        'std_reward': np.std(rewards),
        'avg_near_falls': avg_near_falls,
        'near_fall_efficiency': near_fall_efficiency,  # Near-falls per event
        'pin_attempt_success_rate': pin_success_rate,  # Near-falls per pin attempt
        'avg_unique_moves': np.mean(unique_moves),
        'avg_episode_length': avg_episode_length
    }


def main():
    parser = argparse.ArgumentParser(description="Train Kayfabe Agent (Single-Agent PPO)")
    parser.add_argument(
        '--config',
        type=str,
        default='configs/default.yaml',
        help='Path to configuration file'
    )
    parser.add_argument(
        '--checkpoint-dir',
        type=str,
        default='checkpoints/',
        help='Directory to save checkpoints'
    )
    parser.add_argument(
        '--framework',
        type=str,
        choices=['sb3', 'rllib'],
        default='sb3',
        help='RL framework to use (sb3 or rllib)'
    )
    args = parser.parse_args()
    
    # Load and validate configuration
    config = load_config(args.config)
    validate_config(config)
    
    # Create checkpoint directory
    Path(args.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("Kayfabe Agent - Single-Agent Wrestling Training")
    print("=" * 60)
    print(f"Configuration: {args.config}")
    print(f"Checkpoint directory: {args.checkpoint_dir}")
    print(f"Framework: {args.framework}")
    print(f"Total timesteps: {config['training']['total_timesteps']:,}")
    print("=" * 60)
    
    # Train
    try:
        if args.framework == 'sb3' and USING_SB3:
            model = train_sb3(config, checkpoint_dir=args.checkpoint_dir)
        elif args.framework == 'rllib' and USING_RLLIB:
            model = train_rllib(config, checkpoint_dir=args.checkpoint_dir)
        else:
            print(f"Error: {args.framework} not available.")
            if args.framework == 'sb3':
                print("Install with: pip install stable-baselines3")
            else:
                print("Install with: pip install ray[rllib]")
            return
    except Exception as e:
        print(f"Training failed: {e}")
        raise
    
    print("\nTraining complete!")
    
    # Quick evaluation
    print("\nRunning evaluation...")
    if args.framework == 'sb3' and USING_SB3:
        eval_results = evaluate_policy_sb3(model, config, num_episodes=20)
    else:
        eval_results = evaluate_policy_rllib(model, config, num_episodes=20)
    
    print("Evaluation Results:")
    print(f"  Average reward: {eval_results['avg_reward']:.2f} ± {eval_results.get('std_reward', 0):.2f}")
    if 'avg_crowd_excitement' in eval_results:
        print(f"  Average crowd excitement: {eval_results['avg_crowd_excitement']:.2f}")
    if 'avg_near_falls' in eval_results:
        print(f"  Average near-falls: {eval_results['avg_near_falls']:.2f}")
        print(f"  Near-fall efficiency: {eval_results.get('near_fall_efficiency', 0):.3f} (per event)")
        if 'pin_attempt_success_rate' in eval_results and eval_results['pin_attempt_success_rate'] > 0:
            print(f"  Pin success rate: {eval_results['pin_attempt_success_rate']:.2f}")
        print(f"  Average unique moves: {eval_results.get('avg_unique_moves', 0):.1f}")
        print(f"  Average episode length: {eval_results.get('avg_episode_length', 0):.1f} events")


if __name__ == "__main__":
    main()
