
import numpy as np

from scipy.special import softmax


def observed_gradients(states, lr):

    assert states.shape == (11, 650)
    assert lr > 0

    return (states[:-1] - states[1:]) / lr


def unpack_parameters(theta):

    weights = theta[:640].reshape(10, 64)
    biases = theta[640:]

    return weights, biases


def candidate_gradient(images, labels, theta, clip=np.nan):

    weights, biases = unpack_parameters(theta)

    batch_size = len(images)

    logits = images @ weights.T + biases

    probabilities = softmax(logits, axis=1)

    residuals = probabilities - np.eye(10)[labels]

    weight_gradients = (
        residuals[:, :, None] * images[:, None, :]
    )

    gradients = np.concatenate(
        [
            weight_gradients.reshape(batch_size, 640),
            residuals
        ],
        axis=1
    )

    if np.isfinite(clip):

        norms = np.linalg.norm(
            gradients, axis=1, keepdims=True
        )

        factors = np.minimum(
            1.0,
            clip / np.maximum(norms, 1e-12)
        )

        gradients = gradients * factors

    return gradients.mean(axis=0)


def gaussian_prior_penalty(images, means, variances):

    return 0.5 * np.sum(
        (images - means) ** 2 / variances
    )


def self_test():

    rng = np.random.default_rng(42)

    for batch_size in [1, 2, 4]:

        images = rng.uniform(
            0, 1, size=(batch_size, 64)
        )

        labels = rng.integers(
            0, 10, size=batch_size
        )

        theta = rng.normal(
            0, 0.1, size=650
        )

        plain = candidate_gradient(
            images, labels, theta
        )

        clipped = candidate_gradient(
            images, labels, theta, clip=1.0
        )

        assert plain.shape == (650,)
        assert clipped.shape == (650,)

        assert np.isfinite(plain).all()
        assert np.isfinite(clipped).all()

        assert np.linalg.norm(clipped) <= 1.0 + 1e-10

        print(
            f"Batch {batch_size}: "
            "gradient and clipping checks PASS"
        )

    states = rng.normal(
        size=(11, 650)
    )

    updates = observed_gradients(
        states, 0.1
    )

    assert updates.shape == (10, 650)

    reconstructed_states = (
        states[:-1] - 0.1 * updates
    )

    assert np.allclose(
        reconstructed_states,
        states[1:]
    )

    print("Ten-step parameter differences: PASS")
    print("RECONSTRUCTION FOUNDATION VERIFIED")


if __name__ == "__main__":
    self_test()
