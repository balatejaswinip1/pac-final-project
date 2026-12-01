
import numpy as np

from scipy.optimize import check_grad
from scipy.special import logsumexp

from reconstruction import (
    candidate_gradient,
    unpack_parameters,
    observed_gradients
)


def classification_loss(theta, images, labels):

    weights, biases = unpack_parameters(theta)

    logits = images @ weights.T + biases

    losses = (
        logsumexp(logits, axis=1)
        - logits[np.arange(len(labels)), labels]
    )

    return losses.mean()


def main():

    rng = np.random.default_rng(42)

    for batch_size in [1, 2, 4]:

        images = rng.uniform(
            0, 1, (batch_size, 64)
        )

        labels = rng.integers(
            0, 10, batch_size
        )

        theta = rng.normal(
            0, 0.1, 650
        )

        error = check_grad(
            lambda t: classification_loss(
                t, images, labels
            ),
            lambda t: candidate_gradient(
                images, labels, t
            ),
            theta
        )

        print(
            f"Batch {batch_size} | "
            f"Numerical gradient error: {error:.10f}"
        )

        assert error < 1e-4

        # Verify clipping independently.
        per_example = np.stack([
            candidate_gradient(
                images[i:i+1],
                labels[i:i+1],
                theta
            )
            for i in range(batch_size)
        ])

        norms = np.linalg.norm(
            per_example,
            axis=1,
            keepdims=True
        )

        expected = (
            per_example
            * np.minimum(
                1.0,
                1.0 / np.maximum(norms, 1e-12)
            )
        ).mean(axis=0)

        actual = candidate_gradient(
            images, labels, theta, clip=1.0
        )

        assert np.allclose(
            expected, actual, atol=1e-10
        )

        print("Per-example clipping: PASS")

        # Verify a synthetic ten-step SGD trajectory.
        states = [theta.copy()]
        gradients = []

        for step in range(10):

            gradient = candidate_gradient(
                images,
                labels,
                theta,
                clip=1.0
            )

            gradients.append(gradient)

            theta = theta - 0.1 * gradient

            states.append(theta.copy())

        recovered = observed_gradients(
            np.asarray(states), 0.1
        )

        assert np.allclose(
            recovered,
            np.asarray(gradients),
            atol=1e-10
        )

        print("Ten-step trajectory recovery: PASS")

    print("\nNUMERICAL VERIFICATION COMPLETE")
    print("All batch sizes verified")
    print("No private data accessed")


if __name__ == "__main__":
    main()
