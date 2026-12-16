"""Fetch and verify the official Fashion-MNIST archives for T2."""
import argparse
import json
from pathlib import Path
from ash_bench.tasks.fashion_mnist import prepare_fashion_mnist

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare_fashion_mnist(args.out), indent=2))
