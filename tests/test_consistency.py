import gymnasium
import numpy as np
import numpy.testing
import pystk2
from pystk2_gymnasium.utils import Discretizer, rotate, rotate_batch
from pystk2_gymnasium.envs import STKRaceEnv


def test_rotation():
    env = None
    try:
        env = STKRaceEnv()
        env.initialize(False)
        env.config = pystk2.RaceConfig(num_kart=1, track="lighthouse")
        env.warmup_race()
        world = env.world_update(False)

        kart = world.karts[0]
        np.allclose(kart.velocity_lc, rotate(kart.velocity, kart.rotation))
    finally:
        if env is not None:
            env.close()


def test_rotate_batch_consistency():
    """Test that rotate_batch produces same results as multiple rotate calls."""
    np.random.seed(42)

    # Generate random quaternion (normalized)
    q = np.random.randn(4).astype(np.float32)
    q = q / np.linalg.norm(q)

    # Generate random vectors
    num_vectors = 100
    vectors = np.random.randn(num_vectors, 3).astype(np.float32)

    # Compute using batch function
    batch_result = rotate_batch(vectors, q)

    # Compute using individual rotations
    individual_results = np.array([rotate(v, q) for v in vectors])

    # Verify they match
    np.testing.assert_allclose(
        batch_result,
        individual_results,
        rtol=1e-5,
        atol=1e-5,
        err_msg="rotate_batch does not match individual rotate calls",
    )


def test_discretizer():
    k = 5

    discretizer = Discretizer(gymnasium.spaces.Box(-1, 1, shape=(1,)), k)
    step = 2.0 / (k - 1)

    for j in range(k):
        assert discretizer.discretize(discretizer.continuous(j)) == j, f"For index {j}"

    for x in np.arange(-1, 1, step):
        xhat = discretizer.continuous(discretizer.discretize(x))
        assert np.abs(xhat - x) < step, f"For value {x} vs {xhat}"


def test_path_cache_branches_and_edges():
    """PathCache orders by cumulative edge distance, exposes branches, and filters ignored quads."""
    env = None
    max_paths = 20

    try:
        env = STKRaceEnv(max_paths=max_paths)
        env.initialize(False)

        # Black Forest railroad fork (515 -> {516, 1696}) and Cocoa Temple fork (76 -> {77, 222})
        # were previously hidden by the max(..., track_length / 2) priority bug.
        for track_name, fork_node, expected_branches in [
            ("black_forest", 515, (516, 1696)),
            ("cocoa_temple", 76, (77, 222)),
            ("sandtrack", 148, (149, 257)),
        ]:
            env.current_track = track_name
            env.config = pystk2.RaceConfig(num_kart=1, track=track_name)
            env.warmup_race()

            path_cache = env.path_cache
            assert path_cache is not None
            assert path_cache.has_branches

            indices = path_cache.get_path_indices(fork_node, max_paths)
            assert indices[0] == fork_node
            assert len(indices) == max_paths
            for branch_node in expected_branches:
                assert branch_node in indices, (
                    f"{track_name}: branch node {branch_node} missing from fork {fork_node} preview"
                )

            edges = path_cache.get_path_edges(indices)
            local_of = {node: i for i, node in enumerate(indices)}
            fork_outgoing = [dst for src, dst in edges if src == 0]
            assert fork_outgoing == [local_of[b] for b in expected_branches]

        # Reverse mode on gran_paradiso_island must skip direction-ignored one-way ramp quads
        # and use a separate cache entry from forward mode.
        env.current_track = "gran_paradiso_island"
        env.config = pystk2.RaceConfig(
            num_kart=1, track="gran_paradiso_island", reverse=False
        )
        env.warmup_race()
        fwd_cache = env.path_cache

        env.config = pystk2.RaceConfig(
            num_kart=1, track="gran_paradiso_island", reverse=True
        )
        env.warmup_race()
        rev_cache = env.path_cache
        assert rev_cache is not fwd_cache

        # Node 126 has reverse edge 126 -> 297 into the 32 ignored forward-only ramp quads.
        rev_indices = rev_cache.get_path_indices(126, max_paths)
        assert all(not rev_cache.ignored[ix] for ix in rev_indices)
        assert 297 not in rev_indices
    finally:
        if env is not None:
            env.close()


def test_paths_edges_observation_space_and_wrappers():
    """paths_edges matches declared spaces across full-v0, ConstantSizedObservations, and flattened-v0."""
    from pystk2_gymnasium.stk_wrappers import ConstantSizedObservations

    for env_id in (
        "supertuxkart/full-v0",
        "supertuxkart/simple-v0",
        "supertuxkart/flattened-v0",
    ):
        env = gymnasium.make(env_id, track="black_forest", num_kart=1, max_paths=20)
        try:
            obs, _ = env.reset(seed=1)
            assert env.observation_space.contains(obs), f"{env_id} obs outside space"
            if env_id == "supertuxkart/full-v0":
                n = len(obs["paths_start"])
                assert len(obs["paths_edges"]) >= n - 1
                for src, dst in obs["paths_edges"]:
                    assert 0 <= int(src) < n and 0 <= int(dst) < n
        finally:
            env.close()

    base_env = gymnasium.make(
        "supertuxkart/full-v0", track="black_forest", num_kart=1, max_paths=20
    )
    wrapped = ConstantSizedObservations(
        base_env, state_paths=5, state_edges=8, add_mask=True
    )
    try:
        obs, _ = wrapped.reset(seed=1)
        assert wrapped.observation_space.contains(obs)
        assert obs["paths_edges"].shape == (8, 2)
        assert obs["paths_edges_mask"].shape == (8,)
        valid = obs["paths_edges"][obs["paths_edges_mask"] == 1]
        assert len(valid) > 0
        assert (valid >= 0).all() and (valid < 5).all()
        padded = obs["paths_edges"][obs["paths_edges_mask"] == 0]
        assert (padded == -1).all()
    finally:
        wrapped.close()
