"""Fréchet Audio Distance with the official AudioSet VGGish checkpoint.

Run separately in an environment with NumPy and TensorFlow. See
https://github.com/google-research/google-research/tree/master/frechet_audio_distance
and https://github.com/tensorflow/models/tree/master/research/audioset/vggish
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

EXPECTED = "0962b1914e3e053922d957c45bc84a78c985765641dc6bceeeb3a7d8dfecfdf6"


def log_mel(seconds):
    """One 96-frame VGGish patch per complete second at 16 kHz."""
    frames = np.lib.stride_tricks.sliding_window_view(seconds, 400, axis=-1)[:, :15360:160]
    magnitude = np.abs(np.fft.rfft(frames*np.hanning(401)[:-1], 512))
    bins = np.log1p(np.fft.rfftfreq(512, 1/16000)/700)[:, None]
    edges = np.linspace(np.log1p(125/700), np.log1p(7500/700), 66)
    mel = np.maximum(0, 1 - np.abs(bins-edges[1:-1])/(edges[1]-edges[0]))
    return np.log(0.01 + magnitude @ mel).astype(np.float32)


def encoder(checkpoint):
    import tensorflow as tf

    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != EXPECTED:
        raise ValueError("Expected the official AudioSet vggish_model.ckpt weights")
    reader = tf.train.load_checkpoint(str(checkpoint))
    weights = {k[7:]: tf.constant(reader.get_tensor(k)) for k in reader.get_variable_to_shape_map()
               if not k.startswith("vggish/logits")}

    def embed(seconds):
        x = tf.constant(log_mel(seconds)[..., None])
        for block in ("conv1", "conv2", "conv3", "conv4"):
            names = [block] if block in ("conv1", "conv2") else [
                f"{block}/{block}_{i}" for i in (1, 2)]
            for name in names:
                x = tf.nn.conv2d(x, weights[name+"/weights"], strides=1, padding="SAME")
                x = tf.nn.relu(x + weights[name+"/biases"])
            x = tf.nn.max_pool2d(x, 2, 2, "SAME")
        x = tf.reshape(x, (-1, 12288))
        for name in ("fc1/fc1_1", "fc1/fc1_2", "fc2"):
            x = x @ weights[name+"/weights"] + weights[name+"/biases"]
            if name != "fc2":
                x = tf.nn.relu(x)
        return x.numpy().astype(np.float64)

    # Official VGGish smoke test for a 1 kHz tone, before PCA and quantization.
    tone = np.sin(2*np.pi*1000*np.arange(16000)/16000)
    check = embed(tone[None])
    print("VGGish tone check", check.mean(), check.std())
    np.testing.assert_allclose([check.mean(), check.std()], [0.000657, 0.343], rtol=.02)
    return embed


def frechet(a, b):
    # The nuclear norm of X Y^T is the covariance square-root trace.
    # Rectangular sample factors avoid inverses for rank-deficient covariances.
    x = (a-a.mean(0))/np.sqrt(len(a)-1)
    y = (b-b.mean(0))/np.sqrt(len(b)-1)
    cross = np.linalg.svd(x @ y.T, compute_uv=False).sum()
    value = np.sum((a.mean(0)-b.mean(0))**2) + (x*x).sum() + (y*y).sum() - 2*cross
    return max(float(value), 0.)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, default=Path("tmp/vggish_model.ckpt"))
    parser.add_argument("--folder", type=Path, default=Path("runs/long"))
    args = parser.parse_args()
    embed = encoder(args.weights)
    features = {}
    with np.load(args.folder / "fad_input.npz") as data:
        for key in data.files:
            seconds = data[key].reshape(-1, 16000)
            features[key] = np.concatenate([embed(seconds[i:i+15])
                                            for i in range(0, len(seconds), 15)])
    ref = features["reference"]
    report = dict(embedding="VGGish fc2, 128-D pre-activation", checkpoint_sha256=EXPECTED,
                  frames={k: len(v) for k,v in features.items()},
                  caveat="Small correlated samples, descriptive only.",
                  fad={k: frechet(v, ref) for k,v in features.items() if k != "reference"})
    print(report)
    (args.folder / "fad.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
