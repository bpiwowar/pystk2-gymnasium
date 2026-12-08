from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import pystk2

from pystk2_gymnasium import AgentSpec, ConstantSizedObservations
from pystk2_gymnasium.envs import kart_observation_space, projectile_observation


@pytest.mark.parametrize("radius", [0, -1, np.nan, np.inf])
def test_invalid_range(radius):
    with pytest.raises(ValueError, match="positive finite"):
        gym.make("supertuxkart/full-v0", projectile_range=radius)


def test_default_contract():
    assert "projectiles_type" not in kart_observation_space(False).spaces
    with pytest.raises(ValueError, match="require projectile_range"):
        gym.make("supertuxkart/full-v0", projectile_forward_only=True)
    if not hasattr(pystk2.WorldState, "projectiles"):
        with pytest.raises(ValueError, match="WorldState.projectiles"):
            gym.make("supertuxkart/full-v0", projectile_range=20)


def test_relative_motion_and_visibility():
    # A quarter turn maps world +X to local +Z. Both karts and shots can move.
    kart = SimpleNamespace(
        location=np.array([10, 0, 1], np.float32),
        velocity=np.array([3, 0, 0], np.float32),
        rotation=np.array([2**-0.5, 0, -(2**-0.5), 0], np.float32),
    )

    def shot(x, vx, kind, visible):
        return SimpleNamespace(
            location=np.array([x, 0, 1], np.float32),
            velocity=np.array([vx, 0, 0], np.float32),
            type=kind,
            line_of_sight=visible,
        )

    kind = pystk2.Powerup.Type
    shots = [
        shot(15, 1, kind.BOWLING, [1, 0]),
        shot(9, 4, kind.CAKE, [1, 1]),
        shot(12, 3, kind.PLUNGER, [0, 1]),
        shot(16, 2, kind.RUBBERBALL, [1, 1]),
    ]
    front = projectile_observation(shots, kart, 0, 5, True, True)
    assert front["projectiles_type"] == (kind.BOWLING.value,)
    np.testing.assert_allclose(front["projectiles_position"], [[0, 0, 5]], atol=1e-6)
    np.testing.assert_allclose(front["projectiles_velocity"], [[0, 0, -2]], atol=1e-6)
    all_near = projectile_observation(shots, kart, 1, 5, False, False)
    assert all_near["projectiles_type"] == (
        kind.CAKE.value,
        kind.PLUNGER.value,
        kind.BOWLING.value,
    )
    assert projectile_observation(shots, kart, 1, 5, True, True)[
        "projectiles_type"
    ] == (kind.PLUNGER.value,)


@pytest.mark.skipif(
    not hasattr(pystk2.WorldState, "projectiles"),
    reason="requires WorldState.projectiles",
)
def test_multiplayer_projectiles_through_subprocess():
    env = gym.make(
        "supertuxkart/multi-full-v0",
        track="lighthouse",
        num_kart=4,
        agents=[AgentSpec(use_ai=True), AgentSpec(use_ai=True)],
        projectile_range=1000,
        projectile_line_of_sight=True,
    )
    try:
        obs, _ = env.reset(seed=42)
        assert not obs["0"]["projectiles_type"]
        for _ in range(800):
            obs, *_ = env.step(env.action_space.sample())
            world = env.unwrapped.world
            if not world.projectiles:
                continue
            observed = 0
            for seat, kart_ix in enumerate(env.unwrapped.kart_indices):
                kart = world.karts[kart_ix]
                front = kart.front - kart.location
                front /= np.linalg.norm(front)
                visible = sorted(
                    (
                        p
                        for p in world.projectiles
                        if p.line_of_sight[kart_ix]
                        and np.linalg.norm(p.location - kart.location) <= 1000
                    ),
                    key=lambda p: np.linalg.norm(p.location - kart.location),
                )
                view = obs[str(seat)]
                assert view["projectiles_type"] == tuple(p.type.value for p in visible)
                for position, velocity, shot in zip(
                    view["projectiles_position"], view["projectiles_velocity"], visible
                ):
                    assert position[2] == pytest.approx(
                        np.dot(shot.location - kart.location, front), abs=1e-3
                    )
                    assert velocity[2] == pytest.approx(
                        np.dot(shot.velocity - kart.velocity, front), abs=1e-3
                    )
                    assert np.linalg.norm(position) == pytest.approx(
                        np.linalg.norm(shot.location - kart.location), rel=1e-4
                    )
                    assert np.linalg.norm(velocity) == pytest.approx(
                        np.linalg.norm(shot.velocity - kart.velocity), rel=1e-4
                    )
                observed += len(visible)
            if observed >= 2 and all(v["projectiles_type"] for v in obs.values()):
                return
        pytest.fail("No projectile observed from both player karts")
    finally:
        env.close()


@pytest.mark.skipif(
    not hasattr(pystk2.WorldState, "projectiles"),
    reason="requires WorldState.projectiles",
)
def test_fixed_width_projectiles():
    env = gym.make("supertuxkart/full-v0", track="lighthouse", projectile_range=50)
    try:
        observation, _ = env.reset(seed=42)
        wrapper = ConstantSizedObservations(env, state_projectiles=2, add_mask=True)
        empty = wrapper.observation(observation)
        assert not np.any(empty["projectiles_mask"])
        values = tuple(np.array([0, 0, i], np.float32) for i in (1, 2, 3))
        observation.update(
            projectiles_type=(3, 5, 8),
            projectiles_position=values,
            projectiles_velocity=values,
        )
        kept = wrapper.observation(observation)
        assert list(kept["projectiles_type"]) == [3, 5]
        assert list(kept["projectiles_mask"]) == [1, 1]
        np.testing.assert_array_equal(kept["projectiles_velocity"], values[:2])
        observation.update(
            projectiles_type=(3,),
            projectiles_position=values[:1],
            projectiles_velocity=values[:1],
        )
        padded = wrapper.observation(observation)
        assert list(padded["projectiles_mask"]) == [1, 0]
        np.testing.assert_array_equal(
            padded["projectiles_velocity"], [values[0], [0, 0, 0]]
        )
    finally:
        env.close()
