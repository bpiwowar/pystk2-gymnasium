import gymnasium as gym
import pytest
import pystk2

from pystk2_gymnasium import AgentSpec
from pystk2_gymnasium.envs import kart_action_space, kart_observation_space


def test_look_back_is_opt_in():
    assert "look_back" not in kart_action_space().spaces
    assert "look_back" not in kart_observation_space(True)["action"].spaces
    if not hasattr(pystk2.Action, "look_back"):
        with pytest.raises(ValueError, match="Action.look_back"):
            gym.make("supertuxkart/full-v0", enable_look_back=True)


@pytest.mark.skipif(
    not hasattr(pystk2.Action, "look_back"), reason="requires Action.look_back"
)
def test_look_back_through_multiplayer_subprocess():
    # Shuffle two player karts and an AI kart on the grid.
    agents = [AgentSpec(), AgentSpec(use_ai=True), AgentSpec()]
    env = gym.make(
        "supertuxkart/multi-full-v0",
        agents=agents,
        num_kart=4,
        track="lighthouse",
        enable_look_back=True,
    )
    try:
        obs, _ = env.reset(seed=42)
        assert env.observation_space["1"]["action"].contains(obs["1"]["action"])
        assert "look_back" in obs["1"]["action"]
        for rear_seat in ("0", "2", None):
            actions = env.action_space.sample()
            for seat, action in actions.items():
                action.update(
                    look_back=int(seat == rear_seat), fire=int(seat == rear_seat)
                )
            env.step(actions)
            for seat in ("0", "2"):
                kart = env.unwrapped.kart_indices[int(seat)]
                control = env.unwrapped._stk.get_kart_action(kart)
                assert control.look_back == (seat == rear_seat)
    finally:
        env.close()
