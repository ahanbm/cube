"""Local HTTP solver behind the visualizer's 2x2 Solve button.

    python -m cube_rl.serve [--checkpoint runs/2x2-rel08/checkpoint.pt] [--port 8000]

POST /api/solve with {"facelets": "UUUU...BBBB"}, the 24 face letters in the
visualizer's getFacelets() order (faces U, D, L, R, F, B), returns
{"moves": [...], "seconds": ..., "nodes": ...}. `npm run dev` proxies /api here.
"""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer

import torch

from .coords import FACE_ORDER
from .davi import DaviTrainer
from .engine import CubeEngine
from .search import Heuristic, bwas, net_heuristic

TIME_LIMIT = 10.0


def parse_facelets(facelets: str, engine: CubeEngine) -> torch.Tensor:
    """Face-letter string -> (S,) uint8 colour state. Raises ValueError if malformed."""
    if len(facelets) != engine.num_stickers or set(facelets) - set(FACE_ORDER):
        raise ValueError(f"expected {engine.num_stickers} letters from {''.join(FACE_ORDER)}")
    if any(facelets.count(face) != engine.n * engine.n for face in FACE_ORDER):
        raise ValueError(f"each colour must appear {engine.n * engine.n} times")
    return torch.tensor([FACE_ORDER.index(c) for c in facelets], dtype=torch.uint8)


def solve(engine: CubeEngine, heuristic: Heuristic, facelets: str) -> dict:
    result = bwas(
        engine, parse_facelets(facelets, engine), heuristic,
        weight=0.6, batch_size=100, time_limit=TIME_LIMIT,
    )
    if not result.solved:
        raise ValueError(f"no solution found within {TIME_LIMIT:.0f} s")
    return {"moves": result.path, "seconds": result.seconds, "nodes": result.nodes_generated}


def make_handler(engine: CubeEngine, heuristic: Heuristic):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/api/solve":
                self.send_error(404)
                return
            try:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                self.reply(200, solve(engine, heuristic, body["facelets"]))
            except (KeyError, TypeError, ValueError) as err:
                self.reply(400, {"error": str(err)})

        def reply(self, status: int, payload: dict):
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    return Handler


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", default="runs/2x2-rel08/checkpoint.pt")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    trainer = DaviTrainer.from_checkpoint(args.checkpoint, device="cpu")
    if trainer.engine.n != 2:
        parser.error("the visualizer's solver expects a 2x2 checkpoint")
    handler = make_handler(trainer.engine, net_heuristic(trainer.net))
    print(f"2x2 solver on http://localhost:{args.port}/api/solve")
    HTTPServer(("localhost", args.port), handler).serve_forever()


if __name__ == "__main__":
    main()
