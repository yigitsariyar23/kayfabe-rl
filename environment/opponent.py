import random
from typing import Dict
from .constants import Position, MOVE_PROPERTIES, MatchPhase

# Constants for opponent behavior
SELL_DAMAGE_POP_MULTIPLIER = 1.5
GROUNDED_CHANCE_ON_SELL = 0.7
DEFAULT_DAMAGE = 5
KICKOUT_HIGH_PROB = 0.95
KICKOUT_LOW_PROB = 0.7
NEAR_FALL_THRESHOLD = 5

class OpponentController:
    """
    Simulates opponent behavior with stochastic cooperation levels.

    The opponent can cooperate (sell moves) or resist based on a cooperation
    probability, making matches more realistic and challenging.

    Attributes:
        cooperation_level (float): Probability [0,1] of opponent cooperating with agent moves
        health (float): Opponent's current health (0-100)
        stamina (float): Opponent's current stamina (0-100)
        position (Position): Opponent's current position
    """

    def __init__(self, cooperation_level: float = 0.8):
        """
        Initialize opponent controller.

        Args:
            cooperation_level (float): Probability [0,1] of opponent cooperating with agent moves.
                                     Higher values make matches easier, lower values more challenging.
        """
        if not 0.0 <= cooperation_level <= 1.0:
            raise ValueError("Cooperation level must be between 0.0 and 1.0")

        self.cooperation_level = cooperation_level
        self.health = 100.0
        self.stamina = 100.0
        self.position = Position.STANDING
    
    def react_to_agent_action(self, agent_action: str, state: Dict) -> Dict:
        """
        Determine opponent response to agent's action based on cooperation level.

        Args:
            agent_action (str): The action performed by the agent
            state (Dict): Current environment state

        Returns:
            Dict: Response containing reaction type, damage multipliers, etc.
        """
        # Cooperation check - decide whether to work with or against the agent
        if random.random() > self.cooperation_level:
            return self._non_cooperative_response(agent_action)

        # Cooperative response - opponent helps create entertaining match
        offensive_moves = ['PUNCH_COMBO', 'KICK', 'CLOTHESLINE', 'ELBOW_DROP', 'FOREARM_SMASH',
                          'SUPLEX', 'DDT', 'BODYSLAM', 'PILEDRIVER', 'BACKBREAKER', 'POWERBOMB',
                          'DIVING_CROSSBODY', 'MOONSAULT', 'SUICIDE_DIVE', 'FROG_SPLASH']

        if agent_action in offensive_moves:
            return self._sell_damage(agent_action)
        elif agent_action == 'PIN_ATTEMPT':
            return self._kickout_timing(state)
        elif agent_action in ['IRISH_WHIP', 'CLIMB_TURNBUCKLE']:
            return self._position_for_followup()
        else:
            return self._neutral_response()
    
    def _sell_damage(self, move: str) -> Dict:
        """Exaggerate impact of agent's move"""
        props = MOVE_PROPERTIES.get(move, {})
        damage = props.get('damage', DEFAULT_DAMAGE)
        self.health = max(0, self.health - damage)
        self.position = Position.GROUNDED if random.random() < GROUNDED_CHANCE_ON_SELL else Position.STANDING
        return {'sold': True, 'pop_multiplier': SELL_DAMAGE_POP_MULTIPLIER}

    def _non_cooperative_response(self, move: str) -> Dict:
        """Opponent doesn't cooperate (stochastic)"""
        response = random.choice(['counter', 'no_sell', 'botch'])
        return {'sold': False, 'pop_multiplier': 0.3, 'type': response}
    
    def _kickout_timing(self, state: Dict) -> Dict:
        """Decide whether to kick out of pin"""
        near_fall_count = state.get('near_fall_count', 0)
        kickout_prob = KICKOUT_HIGH_PROB if near_fall_count < NEAR_FALL_THRESHOLD else KICKOUT_LOW_PROB

        if random.random() < kickout_prob:
            return {'kickout': True, 'drama': True}
        else:
            return {'kickout': False, 'match_over': True}
    
    def _position_for_followup(self) -> Dict:
        """Position for agent's follow-up move"""
        return {'positioned': True, 'pop_multiplier': 1.0}
    
    def _neutral_response(self) -> Dict:
        """Neutral response"""
        return {'sold': False, 'pop_multiplier': 1.0}
    
    def take_turn(self, state: Dict) -> str:
        """
        Generate opponent's offensive action when they have control.

        Args:
            state (Dict): Current environment state

        Returns:
            str: Action name for opponent to perform
        """
        agent_momentum = state.get('agent_momentum', 0.5)

        if agent_momentum > 0.6:
            return 'BLOCK'  # Defensive when agent is dominant
        else:
            return self._offensive_action(state)
    
    def _offensive_action(self, state: Dict) -> str:
        """Opponent performs an attack"""
        match_phase = state.get('match_phase', MatchPhase.HEAT)
        
        if match_phase == MatchPhase.OPENING:
            moves = ['PUNCH_COMBO', 'KICK', 'IRISH_WHIP']
        elif match_phase == MatchPhase.FINISH:
            moves = ['POWERBOMB', 'MOONSAULT', 'PIN_ATTEMPT']
        else:
            moves = ['SUPLEX', 'CLOTHESLINE', 'KICK', 'DDT']
        
        return random.choice(moves)
