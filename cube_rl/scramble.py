"""Random scrambles as text, with facelets and a visualizer link.

    python -m cube_rl.scramble --n 3 --depth 20 --seed 7
    python -m cube_rl.scramble --n 2 --count 1000 --json scrambles.json

Moves are recorded as space-separated WCA tokens. For N=3 the printed link
opens the visualizer (`npm run dev`) already in the scrambled state, and its
`rubiksApp.cubeState.getFacelets()` should equal the printed facelet string.
"""

from __future__ import annotations

import argparse
import json
import urllib.parse

import torch

from .coords import facelet_string
from .engine import CubeEngine

VISUALIZER_URL = "http://localhost:3000/"


def random_tokens(engine: CubeEngine, depth: int, generator: torch.Generator) -> list[str]:
    ids = torch.randint(0, engine.num_moves, (depth,), generator=generator)
    return [engine.tokens[i] for i in ids.tolist()]


def visualizer_url(tokens, base: str = VISUALIZER_URL) -> str:
    return f"{base}?{urllib.parse.urlencode({'moves': ' '.join(tokens)})}"


def make_scrambles(n: int, depth: int, count: int, seed: int, device: str = "cpu"):
    engine = CubeEngine(n, device=device)
    generator = torch.Generator().manual_seed(seed)
    records = []
    for _ in range(count):
        tokens = random_tokens(engine, depth, generator)
        state = engine.apply_sequence(engine.solved(1), tokens)[0].cpu().numpy()
        records.append({"moves": " ".join(tokens), "facelets": facelet_string(state, n)})
    return records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=3)
    parser.add_argument("--depth", type=int, default=20)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--json", help="write all scrambles to this path instead of printing")
    parser.add_argument("--base-url", default=VISUALIZER_URL)
    args = parser.parse_args(argv)

    records = make_scrambles(args.n, args.depth, args.count, args.seed, args.device)

    if args.json:
        with open(args.json, "w") as f:
            json.dump({"n": args.n, "depth": args.depth, "seed": args.seed,
                       "scrambles": records}, f, indent=2)
        return

    for record in records:
        print(f"moves:      {record['moves']}")
        print(f"facelets:   {record['facelets']}")
        if args.n == 3:
            print(f"visualizer: {visualizer_url(record['moves'].split(), args.base_url)}")
        print()


if __name__ == "__main__":
    main()
