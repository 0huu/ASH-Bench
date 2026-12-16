"""Checksummed Fashion-MNIST, exact 28->16 area reduction and keyed 4-bit episodes."""
from functools import lru_cache
import gzip
import hashlib
import json
import os
from pathlib import Path
import struct
import urllib.request
import numpy as np
from .base import EpisodeData
from ..config import REMOTE_WORKSPACE_ROOT

NUM_CLASSES = 10
DATA_FILES = {
    'train-images-idx3-ubyte.gz': '8d4fb7e6c68d591d4c3dfef9ec88bf0d',
    'train-labels-idx1-ubyte.gz': '25c81989df183df01b3e8a0aad5dffbe',
    't10k-images-idx3-ubyte.gz': 'bef4ecab320f06d8554ea6380940ec79',
    't10k-labels-idx1-ubyte.gz': 'bb300cfdad3c16e7a12a480ee83cd310',
}
DATA_URL = 'https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/'


def dataset_root() -> Path:
    return Path(os.environ.get('ASH_FASHION_MNIST_DIR', REMOTE_WORKSPACE_ROOT / 'datasets/fashion-mnist'))


def prepare_fashion_mnist(root: Path | None = None) -> dict:
    root = root or dataset_root()
    root.mkdir(parents=True, exist_ok=True)
    manifest = {'dataset': 'Fashion-MNIST', 'files': {}}
    for name, expected in DATA_FILES.items():
        target = root / name
        if not target.exists():
            temporary = target.with_suffix(target.suffix + '.partial')
            with urllib.request.urlopen(DATA_URL + name, timeout=120) as response:
                temporary.write_bytes(response.read())
            if hashlib.md5(temporary.read_bytes()).hexdigest() != expected:
                temporary.unlink()
                raise ValueError(f'Dataset checksum mismatch: {name}')
            temporary.replace(target)
        data = target.read_bytes()
        if hashlib.md5(data).hexdigest() != expected:
            raise ValueError(f'Existing dataset checksum mismatch: {target}')
        manifest['files'][name] = {'url': DATA_URL + name, 'md5': expected,
                                   'sha256': hashlib.sha256(data).hexdigest()}
    (root / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


def decode_idx(raw: bytes, images: bool) -> np.ndarray:
    if len(raw) < (16 if images else 8):
        raise ValueError('Truncated IDX header')
    magic, count = struct.unpack('>II', raw[:8])
    if images:
        rows, cols = struct.unpack('>II', raw[8:16])
        if magic != 2051 or (rows, cols) != (28, 28) or len(raw) != 16 + count * 784:
            raise ValueError('Invalid Fashion-MNIST image IDX')
        return np.frombuffer(raw, dtype=np.uint8, offset=16).reshape(count, 28, 28)
    if magic != 2049 or len(raw) != 8 + count:
        raise ValueError('Invalid Fashion-MNIST label IDX')
    result = np.frombuffer(raw, dtype=np.uint8, offset=8)
    if np.any(result >= NUM_CLASSES):
        raise ValueError('Invalid Fashion-MNIST class label')
    return result


@lru_cache(maxsize=2)
def load_fashion_mnist(root: Path) -> tuple:
    arrays = []
    for name, expected in DATA_FILES.items():
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(f'Missing {path}; run scripts/prepare_fashion_mnist.py first')
        data = path.read_bytes()
        if hashlib.md5(data).hexdigest() != expected:
            raise ValueError(f'Dataset checksum mismatch: {path}')
        arrays.append(decode_idx(gzip.decompress(data), images='images' in name))
    if len(arrays[0]) != len(arrays[1]) or len(arrays[2]) != len(arrays[3]):
        raise ValueError('Fashion-MNIST image/label count mismatch')
    return tuple(arrays)


def downsample_4bit(images: np.ndarray) -> np.ndarray:
    # Quarter-pixel units: each output pixel spans 7 units, each input 4.
    output, source = np.arange(16)[:, None], np.arange(28)[None, :]
    overlaps = np.maximum(0, np.minimum((output + 1) * 7, (source + 1) * 4)
                           - np.maximum(output * 7, source * 4)).astype(np.int32)
    sums = overlaps @ images.astype(np.int32) @ overlaps.T
    return ((sums * 15 + (49 * 255 // 2)) // (49 * 255)).astype(np.int8) - 8


def shift_image(image: np.ndarray, dy: int, dx: int) -> np.ndarray:
    canvas = np.full((16, 16), -8, dtype=np.int8)
    y0, y1 = max(0, dy), min(16, 16 + dy)
    x0, x1 = max(0, dx), min(16, 16 + dx)
    canvas[y0:y1, x0:x1] = image[y0-dy:y1-dy, x0-dx:x1-dx]
    return canvas


def invert_4bit(pixels: np.ndarray) -> np.ndarray:
    # Unlike clipped negation, this is a bijection on the complete [-8, 7] set.
    return -pixels - 1


def transform_images(images, rng, patch_perm, flips) -> np.ndarray:
    result = np.empty((len(images), 256), dtype=np.int8)
    for i, image in enumerate(downsample_4bit(images)):
        dy, dx = rng.integers(-2, 3, size=2)
        canvas = shift_image(image, int(dy), int(dx))
        for _ in range(2):
            y, x = rng.integers(0, 14, size=2)
            patch = canvas[y:y+3, x:x+3].astype(np.int16)
            canvas[y:y+3, x:x+3] = np.clip(patch + rng.integers(0, 7, size=(3, 3)), -8, 7)
        blocks = canvas.reshape(4, 4, 4, 4).transpose(0, 2, 1, 3).reshape(16, 16)
        pixels = blocks[patch_perm].reshape(4, 4, 4, 4).transpose(0, 2, 1, 3).reshape(256)
        result[i] = np.where(flips, invert_4bit(pixels), pixels)
    return result


def generate_t2_episode(seed: int, episode_idx: int = 0, n_train: int = 512,
                        n_test: int = 160, data_dir: Path | None = None) -> EpisodeData:
    train_images, train_labels, test_images, test_labels = load_fashion_mnist(data_dir or dataset_root())
    if not 0 < n_train <= len(train_images) or not 0 < n_test <= len(test_images):
        raise ValueError('Episode counts must fit the official disjoint splits')
    key_seed, train_seed, test_seed = np.random.SeedSequence([202, seed, episode_idx]).spawn(3)
    key = np.random.default_rng(key_seed)
    patch_perm, flips = key.permutation(16), key.integers(0, 2, size=256).astype(bool)
    label_perm = key.permutation(NUM_CLASSES).astype(np.uint8)
    splits = []
    for images, labels, count, split_seed in [(train_images, train_labels, n_train, train_seed),
                                            (test_images, test_labels, n_test, test_seed)]:
        sampling_seed, transform_seed = split_seed.spawn(2)
        indices = np.random.default_rng(sampling_seed).permutation(len(images))[:count]
        splits.append((transform_images(images[indices], np.random.default_rng(transform_seed), patch_perm, flips),
                       label_perm[labels[indices]]))
    return EpisodeData('t2_cluttered_vision', episode_idx, seed, 10, 256,
                       splits[0][0], splits[0][1], splits[1][0], splits[1][1], 0.1, 'accuracy')


def evaluate_classification_accuracy(preds_u8: np.ndarray, targets_u8: np.ndarray) -> float:
    preds = preds_u8.reshape(-1)
    if len(preds) != len(targets_u8) or not len(preds):
        raise ValueError('Prediction count must match the nonempty test set')
    return float(np.mean(preds == targets_u8))
