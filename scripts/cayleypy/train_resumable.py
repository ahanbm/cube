"""Train a CayleyPy 4x4 model like its train.py, but survive Slurm preemption.

Run from third_party/cayleypy-cube with its venv (scripts/cayleypy/train.sub does this):

    python train_resumable.py --out runs/cayley-train/<job id> --epochs 14100 --group_id 2 ...

Builds the model and Trainer exactly as CayleyPy's train.py does, then trains with
checkpoints: every --checkpoint-every epochs, and at the end of the current epoch
when the job gets SIGTERM (Slurm sends it on preemption and at the time limit).
The checkpoint holds the weights, the Adam state, the epoch, the model id, the
training seconds used so far and the RNG states. When Slurm requeues the job, the
same command finds <out>/checkpoint.pt and carries on under the same model id;
the training log is cut back to the checkpoint's epoch so no epoch is counted
twice. Weights are still saved at epochs 1, 2, 4, ... and at the last epoch, under
CayleyPy's names, so test.py and eval.sub load them unchanged.

With --gpu-hours, training stops after the first epoch that brings the training
time (summed over attempts) to that budget; --epochs is then only an upper bound.
CayleyPy's learning rate is constant, so stopping early changes nothing else.

When training finishes it writes <out>/budget.json. gpu_hours counts training
time summed over every attempt, not the time lost to preemption.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import sys
import time
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, os.getcwd())  # CayleyPy's checkout: pilgrim/ and train.py live here
from pilgrim import Pilgrim, Trainer, count_parameters, generate_inverse_moves  # noqa: E402
from train import save_model_id  # noqa: E402


class ResumableTrainer(Trainer):
    def __init__(self, *args, checkpoint: Path, checkpoint_every: int, seconds_used: float = 0.0,
                 gpu_hours: float | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.seconds_budget = None if gpu_hours is None else gpu_hours * 3600
        self.checkpoint = checkpoint
        self.checkpoint_every = checkpoint_every
        self.seconds_used = seconds_used
        self.stop_requested = False

    def state(self) -> dict:
        return {
            "net": self.net.state_dict(), "optimizer": self.optimizer.state_dict(),
            "epoch": self.epoch, "model_id": self.id, "seconds_used": self.seconds_used,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }

    def load(self, ckpt: dict) -> None:
        self.net.load_state_dict(ckpt["net"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.epoch, self.id, self.seconds_used = ckpt["epoch"], ckpt["model_id"], ckpt["seconds_used"]
        # RNG states must be CPU ByteTensors; torch.load(map_location=cuda) moves them.
        torch.set_rng_state(ckpt["torch_rng"].cpu())
        if ckpt["cuda_rng"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in ckpt["cuda_rng"]])

    def save_checkpoint(self) -> None:
        tmp = self.checkpoint.with_suffix(".tmp")
        torch.save(self.state(), tmp)
        os.replace(tmp, self.checkpoint)  # never leave a half-written checkpoint

    def run(self) -> None:
        train_loss = float("nan")
        while self.epoch < self.num_epochs:
            if self.seconds_budget is not None and self.seconds_used >= self.seconds_budget:
                break   # a job resumed after the budget was already spent
            start = time.time()
            self.epoch += 1

            data_gen_start = time.time()
            X, Y = self.generate_random_walks(k=self.walkers_num, K_min=self.K_min, K_max=self.K_max)
            data_gen_time = time.time() - data_gen_start
            epoch_start = time.time()
            train_loss = self._train_epoch(X, Y.float())
            epoch_time = time.time() - epoch_start

            log_file = f"{self.log_dir}/train_{self.name}_{self.id}.csv"
            pd.DataFrame([{"epoch": self.epoch, "train_loss": train_loss, "vertices_seen": X.size(0),
                           "data_gen_time": data_gen_time, "train_epoch_time": epoch_time}]
                         ).to_csv(log_file, mode="a", header=not os.path.exists(log_file), index=False)

            if (self.epoch & (self.epoch - 1)) == 0:
                torch.save(self.net.state_dict(), f"{self.weights_dir}/{self.name}_{self.id}_e{self.epoch:05d}.pth")
                print(f"[{now()}] Saved weights at epoch {self.epoch:5d}. Train Loss: {train_loss:.2f}", flush=True)

            self.seconds_used += time.time() - start
            if self.stop_requested:
                self.save_checkpoint()
                print(f"[{now()}] Stop signal: checkpoint saved at epoch {self.epoch}; "
                      "a requeued job resumes from here.", flush=True)
                sys.exit(143)
            if self.epoch % self.checkpoint_every == 0:
                self.save_checkpoint()
            if self.seconds_budget is not None and self.seconds_used >= self.seconds_budget:
                print(f"[{now()}] GPU-hour budget reached at epoch {self.epoch}.", flush=True)
                break

        if (self.epoch & (self.epoch - 1)) != 0:
            torch.save(self.net.state_dict(), f"{self.weights_dir}/{self.name}_{self.id}_e{self.epoch:05d}.pth")
        self.save_checkpoint()
        print(f"[{now()}] Finished. Saved final weights at epoch {self.epoch}. Train Loss: {train_loss:.2f}.",
              flush=True)


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())


def trim_log(log_file: Path, epoch: int) -> None:
    """Drop log rows past the checkpoint: those epochs will be trained again."""
    if log_file.exists():
        log = pd.read_csv(log_file)
        log[log["epoch"] <= epoch].to_csv(log_file, index=False)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, required=True, help="run directory; holds checkpoint.pt and budget.json")
    p.add_argument("--checkpoint-every", type=int, default=100, help="epochs between checkpoints")
    p.add_argument("--gpu-hours", type=float, help="stop once training time reaches this many GPU-hours")
    # The same settings, names and defaults as CayleyPy's train.py
    p.add_argument("--epochs", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=10000)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--K_min", type=int, default=1)
    p.add_argument("--K_max", type=int, default=30)
    p.add_argument("--device_id", type=int, default=0)
    p.add_argument("--group_id", type=int, required=True)
    p.add_argument("--target_id", type=int, default=0)
    p.add_argument("--hd1", type=int, default=1024)
    p.add_argument("--hd2", type=int, default=256)
    p.add_argument("--nrd", type=int, default=4)
    args = p.parse_args(argv)

    device = torch.device(f"cuda:{args.device_id}" if torch.cuda.is_available() else "cpu")
    print(f"Start training with device: {device}.")
    with open(f"generators/p{args.group_id:03d}.json") as f:
        data = json.load(f)
    all_moves, move_names = (data["moves"], data["move_names"]) if "moves" in data else data.values()
    all_moves = torch.tensor(all_moves, dtype=torch.int64, device=device)
    V0 = torch.load(f"targets/p{args.group_id:03d}-t{args.target_id:03d}.pt", weights_only=True, map_location=device)
    inverse_moves = torch.tensor(generate_inverse_moves(move_names), dtype=torch.int64, device=device)
    num_classes, state_size = torch.unique(V0).numel(), all_moves.size(1)
    if args.hd2 == 0 and args.nrd == 0:
        mode = "MLP1"
    elif args.hd2 > 0 and args.nrd == 0:
        mode = "MLP2"
    elif args.hd2 > 0 and args.nrd > 0:
        mode = "MLP2RB"
    else:
        raise ValueError("Invalid combination of hd1, hd2, and nrd.")

    model = Pilgrim(num_classes=num_classes, state_size=state_size, hd1=args.hd1, hd2=args.hd2,
                    nrd=args.nrd, dropout_rate=args.dropout).to(device)
    if V0.min() < 0:
        model.z_add = -V0.min().item()
    name = f"p{args.group_id:03d}-t{args.target_id:03d}"

    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint = args.out / "checkpoint.pt"
    trainer = ResumableTrainer(net=model, num_epochs=args.epochs, device=device, batch_size=args.batch_size,
                               lr=args.lr, name=name, K_min=args.K_min, K_max=args.K_max, all_moves=all_moves,
                               inverse_moves=inverse_moves, V0=V0, α=1,
                               checkpoint=checkpoint, checkpoint_every=args.checkpoint_every,
                               gpu_hours=args.gpu_hours)

    if checkpoint.exists():
        trainer.load(torch.load(checkpoint, weights_only=False, map_location=device))
        trim_log(Path(trainer.log_dir) / f"train_{name}_{trainer.id}.csv", trainer.epoch)
        print(f"Resumed model {trainer.id} at epoch {trainer.epoch} "
              f"({trainer.seconds_used / 3600:.2f} training hours so far).")
    else:
        args_dict = vars(args).copy()
        del args_dict["out"], args_dict["checkpoint_every"], args_dict["gpu_hours"]
        args_dict.update(weights="", model_name=name, model_mode=mode, model_id=trainer.id,
                         num_parameters=count_parameters(model))
        with open(f"{trainer.log_dir}/model_{name}_{trainer.id}.json", "w") as f:
            json.dump(args_dict, f, indent=4)
        save_model_id(trainer.id)
        trainer.save_checkpoint()  # so a preemption before the first checkpoint keeps this model id
        print(f"Model info:\n  mode          {mode}\n  name          {name}\n  id            {trainer.id}\n"
              f"  # parameters  {count_parameters(model):_}")

    signal.signal(signal.SIGTERM, lambda *_: setattr(trainer, "stop_requested", True))
    trainer.run()

    examples = trainer.epoch * trainer.walkers_num * (args.K_max - args.K_min + 1)
    summary = {"model_id": trainer.id, "epochs": trainer.epoch, "training_examples": examples,
               "gpu_hours": round(trainer.seconds_used / 3600, 3), "gpu_hours_budget": args.gpu_hours,
               "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
               "seconds_per_epoch": round(trainer.seconds_used / trainer.epoch, 1),
               "hd1": args.hd1, "hd2": args.hd2, "nrd": args.nrd, "batch_size": args.batch_size}
    shutil.copy(f"{trainer.log_dir}/model_{name}_{trainer.id}.json", args.out)
    shutil.copy(f"{trainer.log_dir}/train_{name}_{trainer.id}.csv", args.out)
    (args.out / "budget.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"evaluate it with: sbatch --export=ALL,MODEL_ID={trainer.id},EPOCH={trainer.epoch},TEST_SET=santa "
          "scripts/cayleypy/eval.sub")


if __name__ == "__main__":
    main()
