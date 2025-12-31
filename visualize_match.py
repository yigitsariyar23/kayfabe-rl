"""
Visualize and analyze trained wrestling matches
Load a trained model and watch it perform
"""

import argparse
import yaml
import numpy as np
from pathlib import Path
from typing import Dict, List
from collections import Counter

# Import environment
from environment.wrestling_env import WrestlingEnv, Action, MatchPhase

# Try to load trained models
try:
    from stable_baselines3 import PPO
    USING_SB3 = True
except ImportError:
    USING_SB3 = False

try:
    import ray
    from ray.rllib.algorithms.ppo import PPO as RLlibPPO
    USING_RLLIB = True
except ImportError:
    USING_RLLIB = False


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


def load_model(model_path: str, framework: str = 'sb3'):
    """Load trained model"""
    if framework not in ['sb3', 'rllib']:
        raise ValueError(f"Unsupported framework: {framework}. Must be 'sb3' or 'rllib'")

    if framework == 'sb3' and USING_SB3:
        try:
            # Force CPU for visualization (avoids GPU warning)
            import torch
            model = PPO.load(model_path, device='cpu')
            return model, 'sb3'
        except Exception as e:
            raise RuntimeError(f"Failed to load SB3 model from {model_path}: {e}")

    elif framework == 'rllib' and USING_RLLIB:
        try:
            algo = RLlibPPO.from_checkpoint(model_path)
            return algo, 'rllib'
        except Exception as e:
            raise RuntimeError(f"Failed to load RLlib model from {model_path}: {e}")
    else:
        available_frameworks = []
        if USING_SB3:
            available_frameworks.append('sb3')
        if USING_RLLIB:
            available_frameworks.append('rllib')

        if not available_frameworks:
            raise ImportError("Neither Stable-Baselines3 nor Ray RLlib are installed. "
                            "Install with: pip install stable-baselines3 or pip install ray[rllib]")
        else:
            raise ValueError(f"Framework {framework} not available. Available frameworks: {available_frameworks}")


def get_action_name(action: int) -> str:
    """Convert action integer to name"""
    return Action(action).name


def format_move_name(move: str) -> str:
    """Format move name for display"""
    return move.replace('_', ' ').title()


def get_phase_name(phase: int) -> str:
    """Convert phase integer to name"""
    return MatchPhase(phase).name if isinstance(phase, int) else str(phase)


def _setup_visualization_environment(config: dict):
    """Set up environment configuration for visualization."""
    env_config = config.get('environment', {})
    env_config['cooperation_range'] = config['training'].get('cooperation_range', [0.6, 0.95])
    return env_config


def _initialize_episode_data(episode_num: int, env, info: dict):
    """Initialize data structure for a single episode."""
    return {
        'episode': episode_num + 1,
        'role': info.get('role', 'Unknown'),
        'events': [],
        'total_reward': 0.0,
        'final_crowd_excitement': 0.0,
        'near_falls': 0,
        'moves_used': set(),
        'match_ended': False,
        'crowd_expectation': ['Short', 'Medium', 'Long'][env.crowd_expectation_duration]
    }


def _print_match_header(episode_num: int, episode_data: dict, env):
    """Print match header information."""
    print("\n" + "=" * 80)
    print(f"MATCH #{episode_num + 1} - {episode_data['role']}")
    print("=" * 80)
    print(f"Role: {episode_data['role']}")
    print(f"Crowd Expectation: {episode_data['crowd_expectation']}")
    print(f"Opponent Cooperation: {env.opponent.cooperation_level:.2f}")
    print("-" * 80)
    print(f"{'Event':<6} | {'Move':<25} | {'Reward':<8} | {'Crowd':<6} | {'Phase':<10} | {'Stamina':<8}")
    print("-" * 80)


def _get_model_action(model, model_type: str, obs, config: dict):
    """Get action from the trained model."""
    if model_type == 'sb3':
        action, _ = model.predict(obs, deterministic=not config.get('stochastic', False))
    else:  # rllib
        action = model.compute_single_action(obs)
    return action


def _process_match_event(env, action: int, episode_data: dict, event_count: int):
    """Process a single match event and update episode data."""
    # Get current phase
    current_phase = env.state.get('match_phase', 0)
    phase_name = get_phase_name(current_phase)

    # Check if new near-fall occurred
    current_near_falls = env.state.get('near_fall_count', 0)
    previous_near_falls = episode_data['near_falls']
    new_near_fall = current_near_falls > previous_near_falls

    # Update near-fall count
    episode_data['near_falls'] = current_near_falls

    return phase_name, new_near_fall


def _record_event_data(episode_data: dict, event_count: int, action: int, reward: float,
                      info: dict, phase_name: str, env):
    """Record event data in episode history."""
    event_data = {
        'event': event_count,
        'action': get_action_name(action),
        'reward': reward,
        'crowd_excitement': info.get('crowd_excitement', 0),
        'pop': info.get('pop', 0),
        'match_phase': phase_name,
        'agent_stamina': env.state.get('agent_stamina', 0),
        'opponent_health': env.state.get('opponent_health', 100),
        'agent_health': env.state.get('agent_health', 100)
    }
    episode_data['events'].append(event_data)
    return event_data


def _print_event_info(event_count: int, action: int, reward: float, info: dict,
                     phase_name: str, env, new_near_fall: bool):
    """Print information for a single event."""
    move_name = format_move_name(get_action_name(action))
    print(f"{event_count:6d} | {move_name:<25} | {reward:8.2f} | "
          f"{info.get('crowd_excitement', 0):6.1f} | {phase_name:<10} | "
          f"{env.state.get('agent_stamina', 0):8.0f}")

    # Highlight key moments
    if abs(info.get('pop', 0)) > 15:
        pop_value = info.get('pop', 0)
        pop_emoji = "⚡" if pop_value > 0 else "🔥"
        print(f"  {pop_emoji} BIG {'POP' if pop_value > 0 else 'HEAT'}! {abs(pop_value):.1f}")
    if new_near_fall:
        current_near_falls = info.get('near_falls', 0)
        print(f"  🎯 NEAR-FALL! (Total: {current_near_falls})")


def _print_episode_summary(episode_num: int, episode_data: dict, event_count: int):
    """Print summary for a completed episode."""
    print("-" * 80)
    print(f"MATCH #{episode_num + 1} SUMMARY")
    print("-" * 80)
    print(f"Total Events: {event_count}")
    print(f"Total Reward: {episode_data['total_reward']:.2f}")
    print(f"Final Crowd Excitement: {episode_data['final_crowd_excitement']:.1f}/100")
    print(f"Near-Falls: {episode_data['near_falls']}")
    print(f"Unique Moves Used: {len(episode_data['moves_used'])}")
    print(f"Match Ended: {'Successfully' if episode_data['match_ended'] else 'Truncated (Event Limit)'}")
    print("=" * 80)


def visualize_match(
    model,
    model_type: str,
    config: dict,
    num_episodes: int = 1,
    render: bool = True,
    save_to_file: bool = False,
    output_file: str = None
):
    """
    Visualize matches from trained model

    Args:
        model: Trained model
        model_type: 'sb3' or 'rllib'
        config: Configuration dict
        num_episodes: Number of matches to visualize
        render: Whether to print to console
        save_to_file: Whether to save to file
        output_file: Output file path
    """
    env_config = _setup_visualization_environment(config)
    all_episodes_data = []

    for episode_num in range(num_episodes):
        env = WrestlingEnv(config=env_config)
        obs, info = env.reset()

        episode_data = _initialize_episode_data(episode_num, env, info)
        done = False
        event_count = 0

        if render:
            _print_match_header(episode_num, episode_data, env)

        while not done:
            # Get and execute action
            action = _get_model_action(model, model_type, obs, config)
            obs, reward, terminated, truncated, info = env.step(action)

            event_count += 1

            # Update episode data
            episode_data['total_reward'] += reward
            episode_data['final_crowd_excitement'] = info.get('crowd_excitement', 0)
            episode_data['near_falls'] = info.get('near_falls', 0)
            episode_data['moves_used'].add(get_action_name(action))
            episode_data['match_ended'] = terminated or truncated

            # Process event details
            phase_name, new_near_fall = _process_match_event(env, action, episode_data, event_count)
            _record_event_data(episode_data, event_count, action, reward, info, phase_name, env)

            # Render event if requested
            if render:
                _print_event_info(event_count, action, reward, info, phase_name, env, new_near_fall)

            done = terminated or truncated

        # Finalize episode data and print summary
        episode_data['moves_used'] = list(episode_data['moves_used'])
        all_episodes_data.append(episode_data)

        if render:
            _print_episode_summary(episode_num, episode_data, event_count)
    
    # Overall statistics
    if render and num_episodes > 1:
        print("\n" + "=" * 80)
        print("OVERALL STATISTICS")
        print("=" * 80)
        avg_reward = np.mean([ep['total_reward'] for ep in all_episodes_data])
        avg_crowd = np.mean([ep['final_crowd_excitement'] for ep in all_episodes_data])
        avg_near_falls = np.mean([ep['near_falls'] for ep in all_episodes_data])
        avg_events = np.mean([len(ep['events']) for ep in all_episodes_data])
        avg_moves = np.mean([len(ep['moves_used']) for ep in all_episodes_data])
        
        print(f"Average Reward: {avg_reward:.2f}")
        print(f"Average Crowd Excitement: {avg_crowd:.1f}/100")
        print(f"Average Near-Falls: {avg_near_falls:.1f}")
        print(f"Average Events per Match: {avg_events:.1f}")
        print(f"Average Unique Moves: {avg_moves:.1f}")
        print("=" * 80)
    
    # Save to file if requested
    if save_to_file:
        output_path = Path(output_file) if output_file else Path('match_visualizations.txt')
        with open(output_path, 'w') as f:
            for episode_data in all_episodes_data:
                f.write(f"\n{'='*80}\n")
                f.write(f"MATCH #{episode_data['episode']} - {episode_data['role']}\n")
                f.write(f"{'='*80}\n")
                f.write(f"Role: {episode_data['role']}\n")
                f.write(f"Crowd Expectation: {episode_data['crowd_expectation']}\n")
                f.write(f"Total Events: {len(episode_data['events'])}\n")
                f.write(f"Total Reward: {episode_data['total_reward']:.2f}\n")
                f.write(f"Final Crowd Excitement: {episode_data['final_crowd_excitement']:.1f}/100\n")
                f.write(f"Near-Falls: {episode_data['near_falls']}\n")
                f.write(f"Unique Moves: {len(episode_data['moves_used'])}\n")
                f.write(f"\nEvent Log:\n")
                f.write(f"{'-'*80}\n")
                f.write(f"{'Event':<6} | {'Move':<25} | {'Reward':<8} | {'Crowd':<6} | {'Phase':<10}\n")
                f.write(f"{'-'*80}\n")
                for event in episode_data['events']:
                    f.write(f"{event['event']:6d} | {format_move_name(event['action']):<25} | "
                           f"{event['reward']:8.2f} | {event['crowd_excitement']:6.1f} | "
                           f"{event['match_phase']:<10}\n")
        print(f"\nMatch data saved to {output_path}")
    
    return all_episodes_data


def analyze_match_strategy(episode_data: Dict) -> Dict:
    """Analyze the strategy used in a match"""
    events = episode_data['events']
    
    # Count move types
    move_counts = Counter([e['action'] for e in events])
    most_common = move_counts.most_common(5)
    
    # Analyze phase distribution
    phase_distribution = Counter([e['match_phase'] for e in events])
    
    # Find high-pop moments
    high_pop_events = [e for e in events if abs(e.get('pop', 0)) > 15]
    
    # Analyze move diversity by phase
    moves_by_phase = {}
    for event in events:
        phase = event['match_phase']
        if phase not in moves_by_phase:
            moves_by_phase[phase] = []
        moves_by_phase[phase].append(event['action'])
    
    # Calculate average crowd excitement by phase
    crowd_by_phase = {}
    for event in events:
        phase = event['match_phase']
        if phase not in crowd_by_phase:
            crowd_by_phase[phase] = []
        crowd_by_phase[phase].append(event['crowd_excitement'])
    
    avg_crowd_by_phase = {phase: np.mean(crowd) for phase, crowd in crowd_by_phase.items()}
    
    return {
        'most_common_moves': most_common,
        'phase_distribution': dict(phase_distribution),
        'high_pop_moments': len(high_pop_events),
        'move_diversity': len(move_counts),
        'moves_by_phase': {k: len(set(v)) for k, v in moves_by_phase.items()},
        'avg_crowd_by_phase': avg_crowd_by_phase
    }


def main():
    parser = argparse.ArgumentParser(description="Visualize trained wrestling matches")
    parser.add_argument(
        '--model',
        type=str,
        required=True,
        help='Path to trained model (checkpoint directory for RLlib, .zip file for SB3)'
    )
    parser.add_argument(
        '--config',
        type=str,
        default='configs/default.yaml',
        help='Path to configuration file'
    )
    parser.add_argument(
        '--framework',
        type=str,
        choices=['sb3', 'rllib'],
        default='sb3',
        help='Framework used for training (sb3 or rllib)'
    )
    parser.add_argument(
        '--num-episodes',
        type=int,
        default=1,
        help='Number of matches to visualize'
    )
    parser.add_argument(
        '--save',
        action='store_true',
        help='Save match data to file'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output file path (default: match_visualizations.txt)'
    )
    parser.add_argument(
        '--analyze',
        action='store_true',
        help='Show strategy analysis'
    )
    parser.add_argument(
        '--stochastic',
        action='store_true',
        help='Use stochastic policy (random sampling) instead of deterministic'
    )
    
    args = parser.parse_args()
    
    # Load and validate configuration
    config = load_config(args.config)
    config['stochastic'] = args.stochastic

    # Basic validation
    if 'training' not in config:
        raise ValueError("Configuration missing 'training' section")
    if 'environment' not in config:
        raise ValueError("Configuration missing 'environment' section")
    
    # Load model
    print(f"Loading model from {args.model}...")
    try:
        model, model_type = load_model(args.model, args.framework)
        print("Model loaded successfully!")
    except Exception as e:
        print(f"Error loading model: {e}")
        print("\nTips:")
        print("  - For SB3: Use path to .zip file (e.g., checkpoints/best_model.zip)")
        print("  - For RLlib: Use checkpoint directory path")
        print("  - Check that the framework matches your training setup")
        return
    
    # Visualize matches
    episodes_data = visualize_match(
        model,
        model_type,
        config,
        num_episodes=args.num_episodes,
        render=True,
        save_to_file=args.save,
        output_file=args.output
    )
    
    # Strategy analysis
    if args.analyze and episodes_data:
        print("\n" + "=" * 80)
        print("STRATEGY ANALYSIS")
        print("=" * 80)
        for episode_data in episodes_data:
            strategy = analyze_match_strategy(episode_data)
            print(f"\nMatch #{episode_data['episode']} ({episode_data['role']}):")
            print(f"  Move Diversity: {strategy['move_diversity']} unique moves")
            print(f"  High-Pop Moments: {strategy['high_pop_moments']}")
            print(f"  Most Common Moves:")
            for move, count in strategy['most_common_moves']:
                print(f"    - {format_move_name(move)}: {count} times ({count/len(episode_data['events'])*100:.1f}%)")
            print(f"  Phase Distribution:")
            for phase, count in strategy['phase_distribution'].items():
                print(f"    - {phase}: {count} events")
            print(f"  Unique Moves by Phase:")
            for phase, unique_count in strategy['moves_by_phase'].items():
                print(f"    - {phase}: {unique_count} unique moves")
            if strategy['avg_crowd_by_phase']:
                print(f"  Average Crowd Excitement by Phase:")
                for phase, avg_crowd in strategy['avg_crowd_by_phase'].items():
                    print(f"    - {phase}: {avg_crowd:.1f}/100")


if __name__ == "__main__":
    main()
