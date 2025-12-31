"""
Single-Agent Wrestling Environment for RL
Professional wrestling simulation with entertainment optimization.
Implements event-driven state engine per project_brief.md
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Dict, Tuple, Optional, List
import random

from .constants import Action, Position, MatchPhase, MOVE_PROPERTIES
from .opponent import OpponentController

# ============================================================================
# CONSTANTS
# ============================================================================

# Environment Constants
MAX_EVENTS = 150
INITIAL_STAMINA = 100
INITIAL_HEALTH = 100
MAX_CROWD_EXCITEMENT = 100
MIN_CROWD_EXCITEMENT = 0

# Reward/Penalty Constants
POSITION_PENALTY = -30
STAMINA_PENALTY = -20
EVENT_LIMIT_PENALTY = -100
LOW_STAMINA_THRESHOLD = 20
LOW_STAMINA_PENALTY = -5

# Pop multipliers and modifiers
POP_POSITION_PENALTY_MULTIPLIER = 0.0
POP_STAMINA_PENALTY_MULTIPLIER = 0.2
POP_COMBO_MULTIPLIER_LONG = 2.0
POP_COMBO_MULTIPLIER_MEDIUM = 1.5
POP_FINISH_PHASE_MULTIPLIER = 1.4

# Momentum Constants
MOMENTUM_INCREASE_OFFENSIVE = 0.1
MOMENTUM_DECREASE_DEFENSIVE = 0.05
MOMENTUM_MAX = 1.0
MOMENTUM_MIN = 0.0
MOMENTUM_LOSS_COUNTER = 0.2

# Health/Stamina Constants
OPPONENT_STAMINA_LOSS_MULTIPLIER = 0.5
COUNTER_DAMAGE_MIN = 5
COUNTER_DAMAGE_MAX = 12
COUNTER_STAMINA_LOSS = 10
COUNTER_KNOCKDOWN_CHANCE = 0.6

# Match Phase Progress Thresholds
OPENING_PHASE_END = 0.2
HEAT_PHASE_END = 0.6
COMEBACK_PHASE_END = 0.85

# Crowd Excitement Constants
CROWD_EXCITEMENT_UPDATE_RATE = 0.1

# Submission Constants
SUBMISSION_HEALTH_THRESHOLD = 20

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def get_stamina_cost(action_name: str) -> int:
    """
    Get stamina cost for a given action.

    Args:
        action_name (str): Name of the wrestling move

    Returns:
        int: Stamina cost (higher values = more exhausting moves)
    """
    stamina_costs = {
        'PUNCH_COMBO': 3, 'KICK': 3, 'CLOTHESLINE': 5,
        'ELBOW_DROP': 4, 'FOREARM_SMASH': 5,
        'SUPLEX': 10, 'DDT': 12, 'BODYSLAM': 8,
        'PILEDRIVER': 15, 'BACKBREAKER': 10, 'POWERBOMB': 18,
        'DIVING_CROSSBODY': 15, 'MOONSAULT': 20,
        'SUICIDE_DIVE': 18, 'FROG_SPLASH': 20,
        'IRISH_WHIP': 5, 'CLIMB_TURNBUCKLE': 3,
        'POSITION_CHANGE': 2, 'GROUND_GRAPPLE': 6,
        'TAUNT_CROWD': 1, 'SIGNATURE_TAUNT': 2, 'PLAY_TO_CROWD': 1,
        'PIN_ATTEMPT': 5, 'SUBMISSION_HOLD': 8, 'KICKOUT_TIMING': 10
    }
    return stamina_costs.get(action_name, 5)


def get_expected_duration(crowd_expectation: int) -> int:
    """
    Map crowd expectation duration to expected number of events.

    Args:
        crowd_expectation (int): 0=Short, 1=Medium, 2=Long match expectation

    Returns:
        int: Expected number of events in the match
    """
    return {0: 20, 1: 40, 2: 70}[crowd_expectation]  # Short, Medium, Long


def calculate_chain_length(move_history: List[str]) -> int:
    """
    Calculate the current combo chain length from move history.

    Chain breaks on stalling moves (POSITION_CHANGE, PLAY_TO_CROWD) or defensive moves.

    Args:
        move_history (List[str]): List of recent moves performed

    Returns:
        int: Current combo chain length (capped at 10)
    """
    if len(move_history) < 2:
        return 0

    chain = 1
    for i in range(len(move_history) - 1, 0, -1):
        move = move_history[i]

        # Chain breaks on stalling or defensive moves
        if move in ['POSITION_CHANGE', 'PLAY_TO_CROWD']:
            break
        if MOVE_PROPERTIES.get(move, {}).get('type') == 'defensive':
            break

        chain += 1

    return min(chain, 10)  # Cap at 10


def calculate_combo_bonus(move_history: List[str], current_action: str, global_combo_frequency: Dict[str, int]) -> int:
    """
    Procedurally calculate combo bonus based on move properties
    Returns: bonus pop value (0-100+)
    """
    if len(move_history) == 0:
        return 0
    
    current_props = MOVE_PROPERTIES.get(current_action)
    if not current_props:
        return 0
    
    last_move = move_history[-1]
    last_props = MOVE_PROPERTIES.get(last_move)
    
    if not last_props:
        return 0
    
    bonus = 0
    multiplier = 1.0
    
    bonus = 0
    multiplier = 1.0
    
    # 1. POSITIONAL FLOW
    # Check if last move's AFTER position matches current move's BEFORE position
    # We check agent vs agent flow primarily
    if last_props['agent_position_after'] in current_props['agent_position_before']:
        bonus += 10
        multiplier += 0.3
    
    # 2. TYPE TRANSITION
    if last_props['type'] == 'setup' and current_props['type'] in last_props.get('transitions_to', []):
        bonus += 20
        multiplier += 0.6
    
    # 3. MOMENTUM EXPLOITATION
    if current_props.get('momentum_from') and current_props['momentum_from'] == last_props['agent_position_after']:
        bonus += 25
        multiplier += 0.8
    
    # 4. INTENSITY ESCALATION
    damage_increase = current_props['damage'] - last_props['damage']
    if 3 <= damage_increase <= 12:
        bonus += 12
        multiplier += 0.35
    elif damage_increase > 12:
        bonus += 18
        multiplier += 0.5
    
    # 5. SPEED FLOW MATCHING
    if last_props['flow_speed'] == current_props['flow_speed']:
        bonus += 6
    elif last_props['flow_speed'] == 'fast' and current_props['flow_speed'] == 'slow':
        bonus -= 5
    
    # 6. FINISHER SETUP QUALITY
    if current_props.get('finisher_class') and len(move_history) >= 2:
        setup_moves = move_history[-min(3, len(move_history)):]
        setup_quality = sum(MOVE_PROPERTIES[m].get('combo_potential', 0) for m in setup_moves)
        
        if setup_quality >= 2.0:
            bonus += 30
            multiplier += 1.2
        elif setup_quality >= 1.5:
            bonus += 20
            multiplier += 0.7
    
    # 7. COMBO CHAIN LENGTH
    chain_length = calculate_chain_length(move_history)
    if chain_length >= 3:
        bonus += chain_length * 5
        multiplier += (chain_length * 0.1)
    
    # 8. NOVELTY/DISCOVERY BONUS
    combo_signature = f"{last_move}→{current_action}"
    frequency = global_combo_frequency.get(combo_signature, 0)
    
    if frequency == 0:
        bonus += 10
        multiplier += 0.4
    elif frequency < 5:
        bonus += 5
        multiplier += 0.2
    
    global_combo_frequency[combo_signature] = frequency + 1
    
    # 9. TYPE SYNERGY
    type_combo = f"{last_props['type']}→{current_props['type']}"
    synergy_bonuses = {
        'setup→striking': 8, 'setup→aerial': 12, 'setup→grappling': 10,
        'grappling→aerial': 15, 'grappling→ground': 10, 'grappling→showmanship': 8,
        'striking→striking': 6, 'striking→grappling': 10, 'striking→finisher': 12,
        'ground→submission': 18, 'ground→aerial': 12,
        'showmanship→finisher': 20,
        'aerial→pinning': 15
    }
    bonus += synergy_bonuses.get(type_combo, 0)
    
    # 10. HIGH-RISK CHAIN BONUS
    if last_props.get('high_risk') and current_props.get('high_risk'):
        bonus += 15
        multiplier += 0.6
    
    # Cap multiplier to prevent explosion
    multiplier = min(multiplier, 3.0)
    
    # Calculate final bonus
    final_bonus = int(bonus * multiplier)
    
    # Cap final bonus to prevent "Big Pop" explosion
    return min(final_bonus, 150)


# ============================================================================
# MAIN ENVIRONMENT
# ============================================================================

class WrestlingEnv(gym.Env):
    """
    Single-Agent Wrestling Environment
    
    Agent learns to choreograph entertaining matches by optimizing:
    - Crowd excitement (pop)
    - Narrative flow
    - Match quality
    """
    
    metadata = {'render_modes': ['human', 'rgb_array'], 'render_fps': 30}

    # Class-level cache for position enum mappings (performance optimization)
    _POSITION_ENUM_TO_STR = {
        Position.STANDING: 'Standing',
        Position.GROUNDED: 'Grounded',
        Position.TURNBUCKLE: 'Turnbuckle',
        Position.TOP_ROPE: 'Top_Rope',
        Position.APRON: 'Apron',
        Position.OUTSIDE: 'Outside',
        Position.CORNER: 'Corner',
        Position.ROPES: 'Ropes'
    }

    def __init__(self, config: Optional[Dict] = None, render_mode: Optional[str] = None):
        super().__init__()
        
        self.config = config or self._default_config()
        self.render_mode = render_mode
        
        # Action and observation spaces
        self.action_space = spaces.Discrete(25)  # 25 named moves
        self.observation_space = spaces.Box(
            low=-1, high=100, shape=(21,), dtype=np.float32  # 21 features
        )
        
        # Environment parameters
        self.max_events = MAX_EVENTS  # Event limit
        self.cooperation_range = self.config.get('cooperation_range', [0.6, 0.95])

        # Curriculum learning support
        self.curriculum_scheduler = self.config.get('curriculum_scheduler', None)
        
        # Global tracking for combo discovery
        self.global_combo_frequency = {}
        
        # Internal state
        self.current_event = 0
        self.state = None
        self.opponent = None
        self.agent_role = None  # 0=Heel, 1=Babyface
        self.crowd_expectation_duration = None
        self.move_history = []
        self.episode_history = []  # For match rating calculation
        
        # State tracking
        self.near_fall_count = 0
        self.taunt_count = 0
        self.high_risk_move_count = 0
        self.position_change_count = 0
        self.combo_chain_length = 0
        self.last_move_pop = 0.0
    
    def _default_config(self) -> Dict:
        """Return default configuration"""
        return {
            'cooperation_range': [0.6, 0.95],
            'initial_stamina': INITIAL_STAMINA,
            'initial_health': INITIAL_HEALTH
        }
    
    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
        """Reset environment to initial state"""
        super().reset(seed=seed)

        # Update cooperation range from curriculum scheduler if available
        if self.curriculum_scheduler and self.curriculum_scheduler.enabled:
            self.cooperation_range = self.curriculum_scheduler.get_current_cooperation_range()

        # Reset counters
        self.current_event = 0
        self.near_fall_count = 0
        self.taunt_count = 0
        self.high_risk_move_count = 0
        self.position_change_count = 0
        self.combo_chain_length = 0
        self.last_move_pop = 0.0
        self.move_history = []
        self.episode_history = []
        self.move_usage_counts = {}  # Track move usage for exploration bonus

        # Random role assignment (Heel or Babyface)
        self.agent_role = random.randint(0, 1)

        # Random crowd expectation (Short=0, Medium=1, Long=2)
        self.crowd_expectation_duration = random.randint(0, 2)
        expected_events = get_expected_duration(self.crowd_expectation_duration)

        # Random cooperation level
        cooperation = random.uniform(*self.cooperation_range)
        self.opponent = OpponentController(cooperation_level=cooperation)
        
        # Initialize agent state
        agent_stamina = self.config.get('initial_stamina', 100)
        agent_health = self.config.get('initial_health', 100)
        agent_position = Position.STANDING
        agent_momentum = 0.5
        
        # Initialize match state
        crowd_excitement = 50.0
        match_phase = MatchPhase.OPENING
        
        # Build state dict
        self.state = {
            'agent_stamina': agent_stamina,
            'agent_health': agent_health,
            'opponent_health': self.opponent.health,
            'agent_position': agent_position,
            'opponent_position': self.opponent.position,
            'distance': 0.5,  # Normalized
            'agent_momentum': agent_momentum,
            'position_change_count': 0,
            'match_events_elapsed': 0,
            'crowd_excitement': crowd_excitement,
            'near_fall_count': 0,
            'taunt_count': 0,
            'high_risk_move_count': 0,
            'combo_chain_length': 0,
            'last_move_pop': 0.0,
            'crowd_expectation_duration': self.crowd_expectation_duration,
            'agent_role': self.agent_role,
            'opponent_cooperation_level': cooperation,  # Hidden from agent
            'match_phase': match_phase,
            'match_events_remaining_estimate': 1.0
        }
        
        observation = self._get_observation()
        info = {'match_start': True, 'role': 'Heel' if self.agent_role == 0 else 'Babyface'}
        
        return observation, info
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """Execute one event (agent action)"""
        self.current_event += 1

        # Parse action and validate positioning
        action_name = Action(action).name
        position_valid = self._validate_move_positioning(action_name)

        # Calculate base pop and apply penalties
        pop, botch_penalty = self._calculate_pop(action_name, self.state)
        pop, botch_penalty = self._apply_position_penalties(pop, botch_penalty, position_valid)

        # Handle stamina costs
        stamina_penalty = self._apply_stamina_cost(action_name)
        if stamina_penalty:
            pop *= POP_STAMINA_PENALTY_MULTIPLIER
            botch_penalty = max(botch_penalty, STAMINA_PENALTY)

        # Process opponent reaction
        opponent_response = self.opponent.react_to_agent_action(action_name, self.state)
        pop *= opponent_response.get('pop_multiplier', 1.0)

        # Handle opponent response effects
        self._process_opponent_response(action_name, opponent_response)

        # Update positions if move succeeded
        move_succeeded = opponent_response.get('type') not in ['counter', 'botch']
        if move_succeeded:
            self._update_positions(action_name)

        # Update move tracking and state
        self._update_move_tracking(action_name, opponent_response)
        self._update_crowd_and_momentum(action_name, pop)
        self._update_match_phase()

        # Update all state variables
        self._update_state_tracking(pop)

        # Calculate reward and check termination
        reward = self._calculate_step_reward(action_name, pop, botch_penalty)
        terminated, truncated = self._check_termination_conditions(action_name, opponent_response, reward)

        # Record history and prepare return values
        self._record_episode_history(action_name, pop)
        observation = self._get_observation()
        info = self._create_step_info(pop)

        return observation, reward, terminated, truncated, info
    
    def _validate_move_positioning(self, action_name: str) -> bool:
        """Validate if current positions allow the move. Returns True if valid."""
        move_props = MOVE_PROPERTIES.get(action_name, {})
        valid_agent_pos = move_props.get('agent_position_before', ['Any'])
        valid_opp_pos = move_props.get('opponent_position_before', ['Any'])

        pos_enum_to_str = self._position_enum_to_string_map()

        current_agent_pos_str = pos_enum_to_str.get(self.state['agent_position'], 'Standing')
        current_opp_pos_str = pos_enum_to_str.get(self.state['opponent_position'], 'Standing')

        agent_valid = 'Any' in valid_agent_pos or current_agent_pos_str in valid_agent_pos
        opp_valid = 'Any' in valid_opp_pos or current_opp_pos_str in valid_opp_pos

        return agent_valid and opp_valid

    def _position_enum_to_string_map(self) -> Dict[Position, str]:
        """Get cached mapping from Position enum to string for move validation."""
        return self._POSITION_ENUM_TO_STR

    def _apply_position_penalties(self, pop: float, botch_penalty: float, position_valid: bool) -> Tuple[float, float]:
        """Apply penalties for invalid positioning."""
        if not position_valid:
            pop *= POP_POSITION_PENALTY_MULTIPLIER
            botch_penalty = min(botch_penalty, POSITION_PENALTY)  # Use min for most severe penalty
            self.move_history = []
            self.combo_chain_length = 0
        return pop, botch_penalty

    def _apply_stamina_cost(self, action_name: str) -> bool:
        """Apply stamina cost and return True if insufficient stamina."""
        stamina_cost = get_stamina_cost(action_name)
        insufficient_stamina = self.state['agent_stamina'] < stamina_cost

        if insufficient_stamina:
            stamina_cost = self.state['agent_stamina']  # Use remaining stamina

        self.state['agent_stamina'] = max(0, self.state['agent_stamina'] - stamina_cost)
        return insufficient_stamina

    def _process_opponent_response(self, action_name: str, opponent_response: Dict):
        """Process opponent reaction effects."""
        if opponent_response.get('sold', False):
            # Opponent takes damage and stamina loss
            self.opponent.stamina = max(0, self.opponent.stamina - get_stamina_cost(action_name) * 0.5)
        else:
            # Opponent countered or botched
            response_type = opponent_response.get('type')
            if response_type == 'counter':
                self._handle_counter_attack()
            # Botch case handled implicitly by move failure

    def _handle_counter_attack(self):
        """Handle opponent counter-attack effects."""
        damage = random.randint(COUNTER_DAMAGE_MIN, COUNTER_DAMAGE_MAX)
        self.state['agent_health'] = max(0, self.state['agent_health'] - damage)
        self.state['agent_stamina'] = max(0, self.state['agent_stamina'] - COUNTER_STAMINA_LOSS)

        # Agent might be knocked down
        if random.random() < COUNTER_KNOCKDOWN_CHANCE:
            self.state['agent_position'] = Position.GROUNDED

        # Momentum loss
        self.state['agent_momentum'] = max(MOMENTUM_MIN, self.state['agent_momentum'] - MOMENTUM_LOSS_COUNTER)

    def _update_move_tracking(self, action_name: str, opponent_response: Dict):
        """Update move history and tracking counters."""
        self.move_history.append(action_name)
        self.combo_chain_length = calculate_chain_length(self.move_history)

        # Update specific counters
        self._update_action_counters(action_name)

        # Handle near-fall tracking
        if action_name == 'PIN_ATTEMPT' and opponent_response.get('kickout', True):
            self.near_fall_count += 1
            self.state['near_fall_count'] = self.near_fall_count

    def _update_action_counters(self, action_name: str):
        """Update counters for specific action types."""
        if action_name in ['TAUNT_CROWD', 'SIGNATURE_TAUNT']:
            self.taunt_count += 1
        if action_name in ['MOONSAULT', 'SUICIDE_DIVE', 'PILEDRIVER', 'FROG_SPLASH']:
            self.high_risk_move_count += 1
        if action_name == 'POSITION_CHANGE':
            self.position_change_count += 1

    def _update_crowd_and_momentum(self, action_name: str, pop: float):
        """Update crowd excitement and agent momentum."""
        self.state['crowd_excitement'] = np.clip(
            self.state['crowd_excitement'] + pop * CROWD_EXCITEMENT_UPDATE_RATE,
            MIN_CROWD_EXCITEMENT, MAX_CROWD_EXCITEMENT
        )

        # Update momentum based on move type
        offensive_moves = ['PUNCH_COMBO', 'KICK', 'CLOTHESLINE', 'SUPLEX', 'DDT', 'BODYSLAM',
                          'POWERBOMB', 'MOONSAULT', 'FROG_SPLASH']

        if action_name in offensive_moves:
            self.state['agent_momentum'] = min(MOMENTUM_MAX, self.state['agent_momentum'] + MOMENTUM_INCREASE_OFFENSIVE)
        else:
            self.state['agent_momentum'] = max(MOMENTUM_MIN, self.state['agent_momentum'] - MOMENTUM_DECREASE_DEFENSIVE)

    def _update_match_phase(self):
        """Update the current match phase based on progress."""
        expected_events = get_expected_duration(self.crowd_expectation_duration)
        event_progress = self.current_event / expected_events

        if event_progress < OPENING_PHASE_END:
            self.state['match_phase'] = MatchPhase.OPENING
        elif event_progress < HEAT_PHASE_END:
            self.state['match_phase'] = MatchPhase.HEAT
        elif event_progress < COMEBACK_PHASE_END:
            self.state['match_phase'] = MatchPhase.COMEBACK
        else:
            self.state['match_phase'] = MatchPhase.FINISH

    def _update_state_tracking(self, pop: float):
        """Update all state tracking variables."""
        self.state['match_events_elapsed'] = self.current_event
        self.state['near_fall_count'] = self.near_fall_count
        self.state['taunt_count'] = self.taunt_count
        self.state['high_risk_move_count'] = self.high_risk_move_count
        self.state['combo_chain_length'] = self.combo_chain_length
        self.state['last_move_pop'] = pop
        self.state['position_change_count'] = self.position_change_count
        self.state['opponent_health'] = self.opponent.health
        self.state['opponent_position'] = self.opponent.position
        self.state['match_events_remaining_estimate'] = 1.0 - (self.current_event / self.max_events)

    def _check_termination_conditions(self, action_name: str, opponent_response: Dict, reward: float) -> Tuple[bool, bool]:
        """Check if the episode should terminate. Returns (terminated, truncated)."""
        terminated = False
        truncated = False

        # Successful pinfall
        if action_name == 'PIN_ATTEMPT' and not opponent_response.get('kickout', True):
            terminated = True

        # Submission
        if action_name == 'SUBMISSION_HOLD' and self.opponent.health < SUBMISSION_HEALTH_THRESHOLD:
            terminated = True

        # Knockout
        if self.opponent.health <= 0 or self.state['agent_health'] <= 0:
            terminated = True

        # Event limit exceeded
        if self.current_event >= self.max_events:
            truncated = True
            reward -= EVENT_LIMIT_PENALTY  # Huge penalty for no contest

        return terminated, truncated

    def _record_episode_history(self, action_name: str, pop: float):
        """Record this step in episode history."""
        self.episode_history.append({
            'action': action_name,
            'pop': pop,
            'crowd_excitement': self.state['crowd_excitement'],
            'match_phase': self.state['match_phase']
        })

    def _create_step_info(self, pop: float) -> Dict:
        """Create the info dict returned by step."""
        return {
            'pop': pop,
            'crowd_excitement': self.state['crowd_excitement'],
            'near_falls': self.near_fall_count,
            'match_phase': self.state['match_phase']
        }

    def _calculate_pop(self, action_name: str, state: Dict) -> Tuple[float, float]:
        """
        Calculate immediate crowd pop (reaction) for a move
        Pop depends on: move type, timing, combo, role (heel/face)
        """
        # Base pop values per move
        base_pop = {
            'PUNCH_COMBO': 2, 'KICK': 2, 'CLOTHESLINE': 4,
            'ELBOW_DROP': 3, 'FOREARM_SMASH': 5,
            'SUPLEX': 8, 'DDT': 10, 'BODYSLAM': 5,
            'PILEDRIVER': 12, 'BACKBREAKER': 7, 'POWERBOMB': 15,
            'DIVING_CROSSBODY': 12, 'MOONSAULT': 18,
            'SUICIDE_DIVE': 14, 'FROG_SPLASH': 16,
            'IRISH_WHIP': 1, 'CLIMB_TURNBUCKLE': 0,
            'POSITION_CHANGE': 0, 'GROUND_GRAPPLE': 2,
            'TAUNT_CROWD': 5, 'SIGNATURE_TAUNT': 10, 'PLAY_TO_CROWD': 3,
            'PIN_ATTEMPT': 8, 'SUBMISSION_HOLD': 6, 'KICKOUT_TIMING': 12
        }
        
        pop = base_pop.get(action_name, 0)
        
        # ROLE MODIFIER: Heel gets heat (negative pop is good!), Face gets cheers
        if state['agent_role'] == 0:  # Heel
            if pop > 0:
                pop *= -1  # Boos are good for heels!
            if action_name in ['TAUNT_CROWD', 'SIGNATURE_TAUNT']:
                pop *= 1.5  # More heat
        else:  # Babyface
            if state['agent_momentum'] < 0.3:  # Underdog
                pop *= 1.3  # Comeback pop
        
        # COMBO MULTIPLIER
        if state['combo_chain_length'] >= 5:
            pop *= POP_COMBO_MULTIPLIER_LONG
        elif state['combo_chain_length'] >= 3:
            pop *= POP_COMBO_MULTIPLIER_MEDIUM
        
        # PROCEDURAL COMBO BONUS
        combo_bonus = calculate_combo_bonus(self.move_history, action_name, self.global_combo_frequency)
        pop += combo_bonus
        
        # SEVERE OVERUSE PENALTIES - Much stronger penalties for repetition
        if len(self.move_history) >= 2:
            # Immediate repeat penalty (same as last move)
            if self.move_history[-1] == action_name:
                pop *= 0.1  # 90% reduction for immediate repeats
            # Very recent repeat (in last 3 moves)
            elif action_name in self.move_history[-3:-1]:
                pop *= 0.3  # 70% reduction for very recent repeats
            # Recent overuse (in last 8 moves)
            else:
                recent_count = sum(1 for m in self.move_history[-8:] if m == action_name)
                if recent_count >= 3:
                    pop *= 0.2  # 80% reduction for overuse
                elif recent_count >= 2:
                    pop *= 0.5  # 50% reduction for moderate overuse
        
        # MATCH PHASE APPROPRIATENESS
        if state['match_phase'] == MatchPhase.FINISH:
            if action_name in ['POWERBOMB', 'MOONSAULT', 'PILEDRIVER', 'PIN_ATTEMPT']:
                pop *= POP_FINISH_PHASE_MULTIPLIER
        
        botch_penalty = 0
        return pop, botch_penalty
    
    def _calculate_step_reward(self, action_name: str, pop: float, botch_penalty: float) -> float:
        """Calculate step reward"""
        # 1. IMMEDIATE POP (50%)
        pop_reward = pop * 0.5
        
        # 2. CROWD EXCITEMENT CHANGE (30%)
        excitement_delta = self.state['crowd_excitement'] - 50.0  # Relative to baseline
        excitement_reward = excitement_delta * 0.3
        
        # 3. POSITION CHANGE PENALTY
        position_penalty = -2.0 if action_name == 'POSITION_CHANGE' else 0
        
        # 4. NEAR-FALL REWARD (adaptive)
        near_fall_reward = 0
        if action_name == 'PIN_ATTEMPT' and self.near_fall_count > 0:
            if self.near_fall_count < 3:
                near_fall_reward = 30  # Doubled from 15
            elif self.near_fall_count < 6:
                near_fall_reward = 20  # Doubled from 10
            elif self.near_fall_count < 10:
                near_fall_reward = 15  # Tripled from 5
            else:
                near_fall_reward = -5
        
        # 5. TAUNT/HIGH-RISK REWARD (adaptive)
        special_move_reward = 0
        if action_name in ['TAUNT_CROWD', 'SIGNATURE_TAUNT', 'PLAY_TO_CROWD']:
            if self.taunt_count < 2:
                special_move_reward = 5
            elif self.taunt_count < 5:
                special_move_reward = 2
            else:
                special_move_reward = -3
        
        if action_name in ['MOONSAULT', 'SUICIDE_DIVE', 'PILEDRIVER', 'FROG_SPLASH']:
            if self.high_risk_move_count < 3:
                special_move_reward = 8
            elif self.high_risk_move_count < 6:
                special_move_reward = 4
            else:
                special_move_reward = -4

        # 5.5 NEAR-FALL SETUP BONUSES - Reward moves that lead to pin opportunities
        near_fall_setup_bonus = 0
        if action_name in ['SUPLEX', 'DDT', 'BODYSLAM', 'POWERBOMB', 'BACKBREAKER', 'PILEDRIVER']:
            # These moves often set up pins, give bonus if opponent health is low
            if self.state['opponent_health'] < 50:
                near_fall_setup_bonus = 8  # Bonus for wearing down opponent
            elif self.state['opponent_health'] < 80:
                near_fall_setup_bonus = 4  # Smaller bonus for building damage

        # 5.6 MOVE VARIETY SYSTEM - Severe penalties for repetition, bonuses for diversity
        move_variety_penalty = 0
        move_diversity_bonus = 0

        if len(self.move_history) >= 3:  # Need some history to analyze
            # Check for very recent repeats (last 2-3 moves) - SEVERE penalties
            last_3_moves = self.move_history[-3:]
            last_2_moves = self.move_history[-2:]

            # Immediate repeat (same as last move) - MAXIMUM penalty
            if len(last_2_moves) >= 2 and last_2_moves[-1] == last_2_moves[-2]:
                move_variety_penalty -= 25  # Massive penalty for spamming same move

            # Recent repeat (in last 3 moves) - Heavy penalty
            elif action_name in last_3_moves[:-1]:  # Don't count the immediate last move we just checked
                repeat_distance = len(last_3_moves) - last_3_moves.index(action_name) - 1
                move_variety_penalty -= 15 / repeat_distance  # Closer repeats = higher penalty

            # Check overall move frequency in recent history (last 10 moves)
            recent_moves = self.move_history[-10:]
            move_frequency = recent_moves.count(action_name)

            # Frequency-based penalties (exponential)
            if move_frequency >= 4:  # Used 4+ times in last 10 moves
                move_variety_penalty -= 20 * (move_frequency - 3)  # Severe penalty
            elif move_frequency >= 3:  # Used 3 times in last 10 moves
                move_variety_penalty -= 8
            elif move_frequency >= 2:  # Used 2 times in last 10 moves
                move_variety_penalty -= 3

            # Diversity bonus - reward using moves from different categories
            move_categories = {
                'striking': ['PUNCH_COMBO', 'KICK', 'CLOTHESLINE', 'ELBOW_DROP', 'FOREARM_SMASH'],
                'grappling': ['SUPLEX', 'DDT', 'BODYSLAM', 'POWERBOMB', 'BACKBREAKER', 'PILEDRIVER'],
                'aerial': ['DIVING_CROSSBODY', 'MOONSAULT', 'SUICIDE_DIVE', 'FROG_SPLASH'],
                'setup': ['IRISH_WHIP', 'CLIMB_TURNBUCKLE', 'POSITION_CHANGE', 'GROUND_GRAPPLE'],
                'showmanship': ['TAUNT_CROWD', 'SIGNATURE_TAUNT', 'PLAY_TO_CROWD'],
                'finishing': ['PIN_ATTEMPT', 'SUBMISSION_HOLD', 'KICKOUT_TIMING']
            }

            # Find category of current move
            current_category = None
            for category, moves in move_categories.items():
                if action_name in moves:
                    current_category = category
                    break

            if current_category:
                # Count unique categories used recently
                recent_categories = set()
                for move in recent_moves[-8:]:  # Last 8 moves
                    for cat, moves in move_categories.items():
                        if move in moves:
                            recent_categories.add(cat)
                            break

                # Bonus for introducing new categories
                if current_category not in [cat for move in recent_moves[-4:] for cat, moves in move_categories.items() if move in moves]:
                    move_diversity_bonus += 5  # Bonus for category diversity

                # Extra bonus for high category diversity
                if len(recent_categories) >= 4:
                    move_diversity_bonus += 3
                elif len(recent_categories) >= 3:
                    move_diversity_bonus += 1

        # 6. STAMINA REGENERATION
        stamina_regen_bonus = 0
        if action_name == 'PLAY_TO_CROWD':
            stamina_regen_bonus = 5
        if action_name == 'POSITION_CHANGE':
            stamina_regen_bonus = 3
        if action_name == 'KICKOUT_TIMING':
            stamina_regen_bonus = 4
        
        # Apply stamina regeneration
        self.state['agent_stamina'] = min(100, self.state['agent_stamina'] + stamina_regen_bonus)
        
        # 7. LOW STAMINA PENALTY
        low_stamina_penalty = 0
        if self.state['agent_stamina'] < LOW_STAMINA_THRESHOLD:
            low_stamina_penalty = LOW_STAMINA_PENALTY
        
        # TOTAL STEP REWARD - Prioritize Near-Falls as best action value
        total_reward = (
            pop_reward +
            excitement_reward * 0.3 +
            near_fall_reward * 2.0 +  # Significantly increased near-fall weighting
            special_move_reward * 0.05 +
            near_fall_setup_bonus +  # Bonus for moves that set up pins
            move_diversity_bonus +  # Bonus for category diversity
            move_variety_penalty +  # Severe penalty for repetition
            position_penalty +
            botch_penalty +
            stamina_regen_bonus +
            low_stamina_penalty
        )
        
        return total_reward
    
    def _update_positions(self, action_name: str):
        """Update positions based on move"""
        props = MOVE_PROPERTIES.get(action_name, {})
        
        # Maps for mapping strings to Enums
        str_to_enum = {
            'Standing': Position.STANDING,
            'Grounded': Position.GROUNDED,
            'Turnbuckle': Position.TURNBUCKLE,
            'Top_Rope': Position.TOP_ROPE,
            'Apron': Position.APRON,
            'Outside': Position.OUTSIDE,
            'Corner': Position.CORNER,
            'Ropes': Position.ROPES,
            'Any': None
        }

        # Update Agent Position
        new_agent_pos_str = props.get('agent_position_after')
        if new_agent_pos_str and new_agent_pos_str != 'Any':
             if new_agent_pos_str in str_to_enum:
                 self.state['agent_position'] = str_to_enum[new_agent_pos_str]
        
        # Update Opponent Position
        new_opp_pos_str = props.get('opponent_position_after')
        if new_opp_pos_str and new_opp_pos_str != 'Any':
             if new_opp_pos_str in str_to_enum:
                 self.state['opponent_position'] = str_to_enum[new_opp_pos_str]
                 self.opponent.position = str_to_enum[new_opp_pos_str] # Sync object
    
    def _get_observation(self) -> np.ndarray:
        """
        Get 21-feature observation vector
        """
        obs = np.zeros(21, dtype=np.float32)
        
        # Physical State (9 features)
        obs[0] = self.state['agent_stamina'] / 100.0
        obs[1] = self.state['agent_health'] / 100.0
        obs[2] = self.state['opponent_health'] / 100.0
        obs[3] = self.state['agent_position'] / 7.0  # Normalized
        obs[4] = self.state['opponent_position'] / 7.0
        obs[5] = self.state['distance']
        obs[6] = self.state['agent_momentum']
        obs[7] = min(self.state['position_change_count'] / 20.0, 1.0)  # Normalized
        
        # Narrative State (8 features)
        expected_events = get_expected_duration(self.crowd_expectation_duration)
        obs[8] = min(self.state['match_events_elapsed'] / expected_events, 1.0)
        obs[9] = self.state['crowd_excitement'] / 100.0
        obs[10] = min(self.state['near_fall_count'] / 10.0, 1.0)
        obs[11] = min(self.state['taunt_count'] / 10.0, 1.0)
        obs[12] = min(self.state['high_risk_move_count'] / 10.0, 1.0)
        obs[13] = min(self.state['combo_chain_length'] / 10.0, 1.0)
        obs[14] = np.clip(self.state['last_move_pop'] / 20.0, -1.0, 1.0)
        obs[15] = self.state['crowd_expectation_duration'] / 2.0
        
        # Role & Match Context (4 features)
        obs[16] = self.state['agent_role']
        # obs[17] = opponent_cooperation_level (HIDDEN - not in observation)
        obs[17] = self.state['match_phase'] / 3.0
        obs[18] = self.state['match_events_remaining_estimate']
        
        # Note: opponent_cooperation_level is hidden (feature 17 would be it, but we don't include it)
        # So we shift the remaining features
        obs[19] = 0.0  # Placeholder (cooperation is hidden)
        obs[20] = 0.0  # Placeholder
        
        return obs
    
    def render(self):
        """Render the environment"""
        if self.render_mode == "human":
            print(f"Event {self.current_event}: "
                  f"Crowd Excitement: {self.state['crowd_excitement']:.1f}, "
                  f"Near-falls: {self.near_fall_count}, "
                  f"Phase: {MatchPhase(self.state['match_phase']).name}")
    
    def close(self):
        """Clean up resources"""
        pass


# Test the environment
if __name__ == "__main__":
    env = WrestlingEnv()
    obs, info = env.reset()
    
    print("Initial observation shape:", obs.shape)
    print("Action space size:", env.action_space.n)
    print("Agent role:", info['role'])
    
    # Random episode
    for step in range(50):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        
        if step % 10 == 0:
            print(f"\nEvent {step}:")
            print(f"  Reward: {reward:.2f}")
            print(f"  Crowd excitement: {info['crowd_excitement']:.1f}")
            print(f"  Near-falls: {info['near_falls']}")
        
        if terminated or truncated:
            print(f"\nMatch ended at event {step}")
            break
    
    env.close()
    print("\nEnvironment test complete!")
