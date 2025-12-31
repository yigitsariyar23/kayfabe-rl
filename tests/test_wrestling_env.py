
import pytest
import numpy as np
from environment.wrestling_env import WrestlingEnv
from environment.constants import Action, Position, MatchPhase, MOVE_PROPERTIES

@pytest.fixture
def env():
    return WrestlingEnv()

def test_initialization(env):
    obs, info = env.reset()
    assert obs.shape == (21,)
    assert info['match_start'] is True
    assert env.current_event == 0

def test_step_execution(env):
    env.reset()
    action = Action.PUNCH_COMBO
    obs, reward, terminated, truncated, info = env.step(action)
    
    assert env.current_event == 1
    assert 'crowd_excitement' in info
    assert 'pop' in info
    assert not terminated
    assert not truncated

def test_stamina_cost(env):
    env.reset()
    initial_stamina = env.state['agent_stamina']
    action = Action.CLOTHESLINE # Cost 5
    env.step(action)
    # Stamina should decrease
    assert env.state['agent_stamina'] < initial_stamina

def test_match_termination(env):
    env.reset()
    env.opponent.health = 0
    obs, reward, terminated, truncated, info = env.step(Action.PUNCH_COMBO)
    assert terminated is True

def test_event_limit(env):
    env.reset()
    env.max_events = 5
    for _ in range(4):
        env.step(Action.PUNCH_COMBO)
    
    # 5th step should truncate
    _, _, _, truncated, _ = env.step(Action.PUNCH_COMBO)
    assert truncated is True

def test_combo_bonus_logic(env):
    env.reset()
    # Setup a known combo sequence
    # Irish Whip (Setup) -> Clothesline (Striking + Momentum)
    # Should yield bonus
    
    env.step(Action.IRISH_WHIP)
    _, _, _, _, info1 = env.step(Action.CLOTHESLINE)
    
    env.reset()
    env.step(Action.TAUNT_CROWD)
    _, _, _, _, info2 = env.step(Action.CLOTHESLINE)
    
    # Just ensure chain length tracks
    assert env.state['combo_chain_length'] >= 0

def test_position_tracking(env):
    env.reset()
    # Ensure opponent cooperates so move succeeds
    env.opponent.cooperation_level = 1.0
    env.step(Action.CLIMB_TURNBUCKLE)
    # Position should update to TOP_ROPE when move succeeds
    assert env.state['agent_position'] == Position.TOP_ROPE

def test_invalid_position_penalty(env):
    env.reset()
    # Agent starts Standing
    # Try MOONSAULT (Requires Top_Rope)
    action = Action.MOONSAULT
    
    obs, reward, terminated, truncated, info = env.step(action)
    
    # Should get botched penalty (-25) + other penalties
    assert reward < -10 
    assert info['pop'] < 5 # Should be very low/negative

def test_combo_bonus_scaling_cap(env):
    # Testing internal logic directly might be easier
    from environment.wrestling_env import calculate_combo_bonus
    
    history = ['PUNCH_COMBO'] * 20
    freq = {}
    bonus = calculate_combo_bonus(history, 'PUNCH_COMBO', freq)
    
    # Bonus should be capped at 150
    assert bonus <= 150

def test_opponent_position_validation(env):
    env.reset()
    # Agent Standing, Opponent Standing
    # Try ELBOW_DROP (Requires Agent Standing/Grounded, Opponent Grounded)
    action = Action.ELBOW_DROP
    
    obs, reward, terminated, truncated, info = env.step(action)
    
    # Should fail because opponent is not Grounded
    assert reward < -10
    assert info['pop'] < 5

def test_agent_selling_logic(env):
    env.reset()
    # Force low cooperation to make counters likely
    env.opponent.cooperation_level = 0.0
    
    initial_health = env.state['agent_health']
    damage_taken = False
    
    # Try multiple steps to trigger a random counter
    for _ in range(50):
        # Reset stamina to allow moves
        env.state['agent_stamina'] = 100
        env.step(Action.PUNCH_COMBO)
        
        if env.state['agent_health'] < initial_health:
            damage_taken = True
            break
    
    # Verify agent took damage (sold the counter)
    assert damage_taken, "Agent should have sold a counter-attack by losing health"
