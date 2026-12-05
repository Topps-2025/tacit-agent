from tacit_agent.feedback import BootstrapMeanSampler, DeterministicMeanSampler


def test_bootstrap_feedback_is_deterministic_for_common_random_numbers() -> None:
    left = BootstrapMeanSampler(sample_size=3, seed=11)
    right = BootstrapMeanSampler(sample_size=3, seed=11)
    rewards = (0.1, 0.2, 0.3, 0.4)

    assert left.sample("context", "action", rewards, 2) == right.sample(
        "context", "action", rewards, 2
    )


def test_bootstrap_feedback_changes_with_pull_index() -> None:
    sampler = BootstrapMeanSampler(sample_size=5, seed=13)
    rewards = tuple(float(index) for index in range(20))

    samples = {
        sampler.sample("context", "action", rewards, pull_index)
        for pull_index in range(6)
    }

    assert len(samples) > 1


def test_deterministic_mean_feedback_returns_observed_mean() -> None:
    sampler = DeterministicMeanSampler()

    assert sampler.sample("context", "action", (0.1, 0.3), 99) == 0.2
