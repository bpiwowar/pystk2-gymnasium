import gymnasium as gym
import numpy as np
import pytest
import pystk2

from pystk2_gymnasium import AgentSpec, ConstantSizedObservations
from pystk2_gymnasium.envs import kart_observation_space
from pystk2_gymnasium.utils import rotate_batch


def test_availability_is_opt_in():
    assert "items_available" not in kart_observation_space(False).spaces
    if not hasattr(pystk2.Item, "available"):
        with pytest.raises(ValueError, match="Item.available"):
            gym.make("supertuxkart/full-v0", include_item_availability=True)


@pytest.mark.skipif(
    not hasattr(pystk2.Item, "available"), reason="requires Item.available"
)
def test_availability_stays_aligned_for_each_kart():
    agents = [AgentSpec(use_ai=True), AgentSpec(use_ai=True)]
    env = gym.make(
        "supertuxkart/multi-full-v0",
        track="lighthouse",
        num_kart=4,
        agents=agents,
        include_item_availability=True,
    )
    try:
        obs, _ = env.reset(seed=42)
        seen_available = set()
        collected = set()
        for _ in range(500):
            world = env.unwrapped.world
            boxes = [
                item for item in world.items if item.type == pystk2.Item.Type.BONUS_BOX
            ]
            for seat, kart_index in enumerate(env.unwrapped.kart_indices):
                view = obs[str(seat)]
                flags = view["items_available"]
                assert env.observation_space[str(seat)]["items_available"].contains(
                    flags
                )
                assert (
                    len(flags) == len(view["items_position"]) == len(view["items_type"])
                )
                kart = world.karts[kart_index]
                locations = np.array([box.location for box in boxes]) - kart.location
                relative = rotate_batch(locations, kart.rotation)
                for box, pos in zip(boxes, relative):
                    index = np.argmin(
                        np.linalg.norm(view["items_position"] - pos, axis=1)
                    )
                    np.testing.assert_allclose(
                        view["items_position"][index], pos, atol=1e-4
                    )
                    assert view["items_type"][index] == box.type.value
                    assert flags[index] == box.available
            available = {box.id for box in boxes if box.available}
            if collected & available:
                return
            collected.update(seen_available - available)
            seen_available = available
            obs, *_ = env.step(env.action_space.sample())
        pytest.fail("No gift box completed a cooldown")
    finally:
        env.close()


@pytest.mark.skipif(
    not hasattr(pystk2.Item, "available"), reason="requires Item.available"
)
@pytest.mark.parametrize("state_items", [2, 64])
def test_fixed_width_availability(state_items):
    env = gym.make(
        "supertuxkart/full-v0", track="lighthouse", include_item_availability=True
    )
    try:
        obs, _ = env.reset(seed=42)
        wrapper = ConstantSizedObservations(env, state_items=state_items)
        flags = wrapper.observation(obs)["items_available"]
        expected = np.zeros(state_items, dtype=int)
        kept = obs["items_available"][:state_items]
        expected[: len(kept)] = kept
        np.testing.assert_array_equal(flags, expected)
        assert wrapper.observation_space["items_available"].contains(flags)

        empty = dict(obs, items_type=(), items_position=(), items_available=())
        padded = wrapper.observation(empty)
        np.testing.assert_array_equal(padded["items_available"], np.zeros(state_items))
    finally:
        env.close()
