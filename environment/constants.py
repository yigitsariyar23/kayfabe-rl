from enum import IntEnum

# ============================================================================
# ACTION SPACE - 25 Named Wrestling Moves
# ============================================================================

class Action(IntEnum):
    """25 discrete wrestling moves"""
    # Striking Moves (5)
    PUNCH_COMBO = 0
    KICK = 1
    CLOTHESLINE = 2
    ELBOW_DROP = 3
    FOREARM_SMASH = 4
    
    # Grapple Moves (6)
    SUPLEX = 5
    DDT = 6
    BODYSLAM = 7
    PILEDRIVER = 8
    BACKBREAKER = 9
    POWERBOMB = 10
    
    # Aerial/High-Risk Moves (4)
    DIVING_CROSSBODY = 11
    MOONSAULT = 12
    SUICIDE_DIVE = 13
    FROG_SPLASH = 14
    
    # Positional/Setup (4)
    IRISH_WHIP = 15
    CLIMB_TURNBUCKLE = 16
    POSITION_CHANGE = 17
    GROUND_GRAPPLE = 18
    
    # Showmanship (3)
    TAUNT_CROWD = 19
    SIGNATURE_TAUNT = 20
    PLAY_TO_CROWD = 21
    
    # Pinning/Submissions (3)
    PIN_ATTEMPT = 22
    SUBMISSION_HOLD = 23
    KICKOUT_TIMING = 24


# ============================================================================
# POSITION ENUM
# ============================================================================

class Position(IntEnum):
    """8 position states"""
    STANDING = 0
    GROUNDED = 1
    TURNBUCKLE = 2
    TOP_ROPE = 3
    APRON = 4
    OUTSIDE = 5
    CORNER = 6
    ROPES = 7


# ============================================================================
# MATCH PHASE ENUM
# ============================================================================

class MatchPhase(IntEnum):
    """Match narrative phases"""
    OPENING = 0
    HEAT = 1
    COMEBACK = 2
    FINISH = 3


# ============================================================================
# MOVE PROPERTIES - Procedural Combo System
# ============================================================================

# UPDATED SCHEMA:
# agent_position_before: List[str] - Valid positions for agent
# opponent_position_before: List[str] - Valid positions for opponent
# agent_position_after: str - Resulting position for agent
# opponent_position_after: str - Resulting position for opponent

MOVE_PROPERTIES = {
    # Striking moves
    'PUNCH_COMBO': {
        'type': 'striking', 'damage': 3, 
        'agent_position_before': ['Standing'], 'opponent_position_before': ['Standing', 'Corner'],
        'agent_position_after': 'Standing', 'opponent_position_after': 'Standing',
        'flow_speed': 'fast', 'combo_potential': 0.4,
        'transitions_to': ['striking', 'grappling']
    },
    'KICK': {
        'type': 'striking', 'damage': 4, 
        'agent_position_before': ['Standing'], 'opponent_position_before': ['Standing', 'Grounded', 'Corner'],
        'agent_position_after': 'Standing', 'opponent_position_after': 'Standing',
        'flow_speed': 'fast', 'combo_potential': 0.5,
        'transitions_to': ['striking', 'grappling']
    },
    'CLOTHESLINE': {
        'type': 'striking', 'damage': 6, 
        'agent_position_before': ['Standing', 'Ropes'], 'opponent_position_before': ['Standing'],
        'agent_position_after': 'Standing', 'opponent_position_after': 'Grounded',
        'flow_speed': 'fast', 'combo_potential': 0.6,
        'momentum_from': 'Ropes', 'transitions_to': ['ground', 'aerial']
    },
    'ELBOW_DROP': {
        'type': 'striking', 'damage': 5, 
        'agent_position_before': ['Standing', 'Grounded'], 'opponent_position_before': ['Grounded'],
        'agent_position_after': 'Grounded', 'opponent_position_after': 'Grounded',
        'flow_speed': 'medium', 'combo_potential': 0.5,
        'transitions_to': ['ground', 'pinning']
    },
    'FOREARM_SMASH': {
        'type': 'striking', 'damage': 6, 
        'agent_position_before': ['Standing'], 'opponent_position_before': ['Standing', 'Corner', 'Ropes'],
        'agent_position_after': 'Standing', 'opponent_position_after': 'Standing',
        'flow_speed': 'fast', 'combo_potential': 0.6,
        'transitions_to': ['striking', 'grappling', 'finisher']
    },
    
    # Grappling moves
    'SUPLEX': {
        'type': 'grappling', 'damage': 8, 
        'agent_position_before': ['Standing'], 'opponent_position_before': ['Standing'],
        'agent_position_after': 'Grounded', 'opponent_position_after': 'Grounded',
        'flow_speed': 'medium', 'combo_potential': 0.7,
        'transitions_to': ['ground', 'aerial', 'pinning']
    },
    'DDT': {
        'type': 'grappling', 'damage': 10, 
        'agent_position_before': ['Standing'], 'opponent_position_before': ['Standing'],
        'agent_position_after': 'Grounded', 'opponent_position_after': 'Grounded',
        'flow_speed': 'fast', 'combo_potential': 0.8,
        'transitions_to': ['pinning', 'aerial', 'showmanship']
    },
    'BODYSLAM': {
        'type': 'grappling', 'damage': 7, 
        'agent_position_before': ['Standing'], 'opponent_position_before': ['Standing'],
        'agent_position_after': 'Standing', 'opponent_position_after': 'Grounded',
        'flow_speed': 'medium', 'combo_potential': 0.7,
        'transitions_to': ['aerial', 'ground', 'showmanship']
    },
    'PILEDRIVER': {
        'type': 'grappling', 'damage': 15, 
        'agent_position_before': ['Standing'], 'opponent_position_before': ['Standing', 'Grounded'], # Can pick up
        'agent_position_after': 'Grounded', 'opponent_position_after': 'Grounded',
        'flow_speed': 'slow', 'combo_potential': 0.9,
        'finisher_class': True, 'transitions_to': ['pinning']
    },
    'BACKBREAKER': {
        'type': 'grappling', 'damage': 9, 
        'agent_position_before': ['Standing'], 'opponent_position_before': ['Standing'],
        'agent_position_after': 'Standing', 'opponent_position_after': 'Grounded',
        'flow_speed': 'medium', 'combo_potential': 0.7,
        'transitions_to': ['ground', 'submission', 'aerial']
    },
    'POWERBOMB': {
        'type': 'grappling', 'damage': 16, 
        'agent_position_before': ['Standing'], 'opponent_position_before': ['Standing', 'Grounded'],
        'agent_position_after': 'Standing', 'opponent_position_after': 'Grounded',
        'flow_speed': 'slow', 'combo_potential': 0.95,
        'finisher_class': True, 'transitions_to': ['pinning']
    },
    
    # Aerial moves
    'DIVING_CROSSBODY': {
        'type': 'aerial', 'damage': 11, 
        'agent_position_before': ['Top_Rope'], 'opponent_position_before': ['Standing'],
        'agent_position_after': 'Grounded', 'opponent_position_after': 'Grounded',
        'flow_speed': 'fast', 'combo_potential': 0.85,
        'requires_setup': True, 'transitions_to': ['pinning', 'ground']
    },
    'MOONSAULT': {
        'type': 'aerial', 'damage': 17, 
        'agent_position_before': ['Top_Rope'], 'opponent_position_before': ['Grounded'],
        'agent_position_after': 'Grounded', 'opponent_position_after': 'Grounded',
        'flow_speed': 'medium', 'combo_potential': 0.95,
        'finisher_class': True, 'requires_setup': True, 'transitions_to': ['pinning']
    },
    'SUICIDE_DIVE': {
        'type': 'aerial', 'damage': 13, 
        'agent_position_before': ['Ropes'], 'opponent_position_before': ['Outside'],
        'agent_position_after': 'Outside', 'opponent_position_after': 'Outside',
        'flow_speed': 'fast', 'combo_potential': 0.9,
        'high_risk': True, 'transitions_to': ['striking', 'showmanship']
    },
    'FROG_SPLASH': {
        'type': 'aerial', 'damage': 16, 
        'agent_position_before': ['Top_Rope'], 'opponent_position_before': ['Grounded'],
        'agent_position_after': 'Grounded', 'opponent_position_after': 'Grounded',
        'flow_speed': 'medium', 'combo_potential': 0.9,
        'finisher_class': True, 'requires_setup': True, 'transitions_to': ['pinning']
    },
    
    # Setup/Positional
    'IRISH_WHIP': {
        'type': 'setup', 'damage': 1, 
        'agent_position_before': ['Standing'], 'opponent_position_before': ['Standing'],
        'agent_position_after': 'Standing', 'opponent_position_after': 'Ropes',
        'flow_speed': 'fast', 'combo_potential': 0.8,
        'creates_momentum': True, 'transitions_to': ['striking', 'aerial']
    },
    'CLIMB_TURNBUCKLE': {
        'type': 'setup', 'damage': 0, 
        'agent_position_before': ['Standing', 'Apron'], 'opponent_position_before': ['Any'],
        'agent_position_after': 'Top_Rope', 'opponent_position_after': 'Any',
        'flow_speed': 'slow', 'combo_potential': 0.75,
        'transitions_to': ['aerial']
    },
    'POSITION_CHANGE': {
        'type': 'setup', 'damage': 0, 
        'agent_position_before': ['Any'], 'opponent_position_before': ['Any'],
        'agent_position_after': 'Standing', 'opponent_position_after': 'Any',
        'flow_speed': 'fast', 'combo_potential': 0.3,
        'transitions_to': ['any']
    },
    'GROUND_GRAPPLE': {
        'type': 'ground', 'damage': 4, 
        'agent_position_before': ['Standing', 'Grounded'], 'opponent_position_before': ['Grounded'],
        'agent_position_after': 'Grounded', 'opponent_position_after': 'Grounded',
        'flow_speed': 'medium', 'combo_potential': 0.6,
        'transitions_to': ['submission', 'ground']
    },
    
    # Showmanship
    'TAUNT_CROWD': {
        'type': 'showmanship', 'damage': 0, 
        'agent_position_before': ['Any'], 'opponent_position_before': ['Any'],
        'agent_position_after': 'Standing', 'opponent_position_after': 'Any',
        'flow_speed': 'slow', 'combo_potential': 0.5,
        'transitions_to': ['any']
    },
    'SIGNATURE_TAUNT': {
        'type': 'showmanship', 'damage': 0, 
        'agent_position_before': ['Standing', 'Top_Rope'], 'opponent_position_before': ['Any'],
        'agent_position_after': 'Standing', 'opponent_position_after': 'Any',
        'flow_speed': 'slow', 'combo_potential': 0.7,
        'transitions_to': ['finisher', 'grappling']
    },
    'PLAY_TO_CROWD': {
        'type': 'showmanship', 'damage': 0, 
        'agent_position_before': ['Any'], 'opponent_position_before': ['Any'],
        'agent_position_after': 'Standing', 'opponent_position_after': 'Any',
        'flow_speed': 'slow', 'combo_potential': 0.4,
        'transitions_to': ['any']
    },
    
    # Pinning/Submission
    'PIN_ATTEMPT': {
        'type': 'pinning', 'damage': 0, 
        'agent_position_before': ['Standing', 'Grounded'], 'opponent_position_before': ['Grounded'],
        'agent_position_after': 'Grounded', 'opponent_position_after': 'Grounded',
        'flow_speed': 'slow', 'combo_potential': 0.5,
        'transitions_to': []
    },
    'SUBMISSION_HOLD': {
        'type': 'submission', 'damage': 8, 
        'agent_position_before': ['Standing', 'Grounded'], 'opponent_position_before': ['Grounded'],
        'agent_position_after': 'Grounded', 'opponent_position_after': 'Grounded',
        'flow_speed': 'slow', 'combo_potential': 0.7,
        'finisher_class': True, 'transitions_to': []
    },
    'KICKOUT_TIMING': {
        'type': 'defensive', 'damage': 0, 
        'agent_position_before': ['Grounded'], 'opponent_position_before': ['Any'],
        'agent_position_after': 'Standing', 'opponent_position_after': 'Any',
        'flow_speed': 'fast', 'combo_potential': 0.6,
        'transitions_to': ['any']
    }
}
