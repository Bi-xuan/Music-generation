import itertools
import unittest

import numpy as np

from evaluate import N, RATE, chroma_metrics, features, rhythm
from fad import frechet, log_mel


class EvaluationTests(unittest.TestCase):
    def test_permutation_expectation(self):
        c = np.eye(12)[[0, 0, 0, 2, 2, 2]]
        shuffled = [np.sum(c[list(p[:-1])] * c[list(p[1:])])/5
                    for p in itertools.permutations(range(6))]
        # Use full-length input for the lag curve.
        const = np.tile(c[:1], (32, 1))
        self.assertAlmostEqual(chroma_metrics(const)["chroma_excess"], 0.)
        self.assertAlmostEqual(chroma_metrics(c)["chroma_shuffled"], np.mean(shuffled))
        self.assertGreater(chroma_metrics(c)["chroma_excess"], 0.)

    def test_pulse_continuation(self):
        regular = np.zeros(1500)
        regular[::50] = 1.
        self.assertEqual(rhythm(regular)["selected_lag_ms"], 500)
        self.assertGreater(rhythm(regular)["repeated_pulse"], .90)
        regular[750:] = 0
        self.assertEqual(rhythm(regular)["repeated_pulse"], 0.)

    def test_tone_and_noise(self):
        note = np.sin(2*np.pi*250*np.arange(N)/RATE)
        tone = features(note)
        noise = features(np.random.default_rng(7).normal(0, .1, N))
        self.assertAlmostEqual(tone["centroid_hz"], 250, delta=2)
        self.assertAlmostEqual(tone["zcr"], 500/RATE, delta=.001)
        self.assertEqual(tone["periodic_fraction"], 1.)
        self.assertEqual(noise["periodic_fraction"], 0.)
        self.assertGreater(noise["flatness"], tone["flatness"])
        self.assertEqual(sum(tone["pitch_class_counts"].values()), 120)
        self.assertAlmostEqual(sum(tone["chroma_profile"].values()), 1.)
        with self.assertRaises(ValueError):
            features(np.zeros(N))

    def test_embedding_input_and_distance(self):
        self.assertEqual(log_mel(np.zeros((1, RATE))).shape, (1, 96, 64))
        values = np.random.default_rng(8).normal(size=(10, 128))
        self.assertAlmostEqual(frechet(values, values), 0.)
        self.assertAlmostEqual(frechet(values, values+.5), 32.)
        x, y = values[:4], values[4:]
        self.assertAlmostEqual(frechet(x, y), frechet(y, x))


if __name__ == "__main__":
    unittest.main()
