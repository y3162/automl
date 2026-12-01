"""Independent checks of one CPU adversarial SGD step."""

import numpy as np
import pytest

from examples.mnist.gan.model import Discriminator, Generator


RATE = 0.125
NOISE = np.array([[0.8, 0.3], [-0.4, 0.9], [0.7, -0.3]], dtype=np.float32)


def _real_images():
    real = np.zeros((2, 784), dtype=np.float32)
    real[:, :3] = [[0.2, 0.6, 0.1], [0.9, 0.1, 0.5]]
    return real


def _parameters64(model):
    return {name: values.astype(np.float64) for name, values in model.parameters.items()}


def _probability(inputs, parameters):
    scores = inputs @ parameters["weight"] + parameters["bias"]
    return 1 / (1 + np.exp(-scores))


def _central_difference(objective, values, coordinate):
    epsilon = 1e-5
    high = values.copy()
    low = values.copy()
    high[coordinate] += epsilon
    low[coordinate] -= epsilon
    return (objective(high) - objective(low)) / (2 * epsilon)


def _assert_close(actual, expected):
    # Float32 model arithmetic and float64 finite differences for one step.
    assert np.shape(actual) == np.shape(expected)
    assert np.isfinite(actual).all() and np.isfinite(expected).all()
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-6)


def _assert_parameter_update(model, before, objective, coordinates):
    for name, index in coordinates:
        expected = _central_difference(lambda values: objective({**before, name: values}), before[name], index)
        observed = (before[name][index] - model.parameters[name][index]) / RATE
        _assert_close(observed, expected)


@pytest.mark.parametrize("fake_count", [1, 3])
def test_discriminator_update_differentiates_the_balanced_mean_loss(fake_count):
    discriminator = Discriminator(seed=2)
    before = _parameters64(discriminator)
    real = _real_images()[:fake_count]
    fake = np.zeros((fake_count, 784), dtype=np.float32)
    fake[:, :3] = [[0.6, 0.1, 0.3], [0.5, 0.9, 0.2], [0.1, 0.4, 0.7]][:fake_count]

    def loss(parameters):
        real_probabilities = _probability(real, parameters)
        fake_probabilities = _probability(fake, parameters)
        return -(np.log(real_probabilities).mean() + np.log1p(-fake_probabilities).mean()) / 2

    _assert_close(discriminator.update(real, fake, RATE), loss(before))
    _assert_parameter_update(discriminator, before, loss,
                             [("weight", (0, 0)), ("weight", (2, 0)), ("bias", (0,))])


@pytest.mark.parametrize("batch_size", [1, 3])
def test_generator_image_gradient_and_update_differentiate_the_mean_loss(batch_size):
    generator = Generator(latent_dim=2, seed=1)
    discriminator = Discriminator(seed=2)
    noise = NOISE[:batch_size]
    before = _parameters64(generator)
    discriminator_parameters = _parameters64(discriminator)
    expected_images = _probability(noise, before)
    images = generator.generate(noise)
    _assert_close(images, expected_images)

    def image_loss(values):
        return -np.log(_probability(values, discriminator_parameters)).mean()

    def generator_loss(parameters):
        return image_loss(_probability(noise, parameters))

    gradient, loss = discriminator.generator_gradient(images)
    _assert_close(loss, generator_loss(before))
    for index in [(0, 3), (batch_size - 1, 50)]:
        _assert_close(gradient[index], _central_difference(image_loss, expected_images, index))

    generator.update(noise, images, gradient, RATE)
    _assert_parameter_update(generator, before, generator_loss,
                             [("weight", (0, 3)), ("weight", (1, 50)), ("bias", (0,))])


def test_duplicating_the_gan_batch_preserves_mean_gradients_and_updates():
    def step(copies):
        generator = Generator(latent_dim=2, seed=1)
        discriminator = Discriminator(seed=2)
        real = np.tile(_real_images(), (copies, 1))
        noise = np.tile(NOISE, (copies, 1))
        images = generator.generate(noise)
        discriminator_loss = discriminator.update(real, images, RATE)
        gradient, generator_loss = discriminator.generator_gradient(images)
        generator.update(noise, images, gradient, RATE)
        # Each repeated occurrence contributes its share of the original gradient.
        original_rows = gradient.reshape(copies, len(NOISE), 784).sum(axis=0)
        return (discriminator_loss, generator_loss), original_rows, discriminator.parameters, generator.parameters

    losses, gradient, discriminator, generator = step(1)
    repeated_losses, repeated_gradient, repeated_discriminator, repeated_generator = step(2)
    _assert_close(repeated_losses, losses)
    _assert_close(repeated_gradient, gradient)
    for name in ("weight", "bias"):
        _assert_close(repeated_discriminator[name], discriminator[name])
        _assert_close(repeated_generator[name], generator[name])
