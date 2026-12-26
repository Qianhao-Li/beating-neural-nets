"""Evaluate the fixed policies on the EnvPool 1.4.0 v5 starts in the article."""

import argparse
import csv
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]


def comparison(row):
    import torch
    from huggingface_hub import HfApi, hf_hub_download
    from sb3_contrib import TQC
    from stable_baselines3 import SAC

    repo, revision = row["checkpoint_url"].split("huggingface.co/")[1].split("/tree/")
    archives = [
        item
        for item in HfApi().list_repo_files(repo, revision=revision)
        if item.endswith(".zip")
    ]
    if len(archives) != 1:
        raise ValueError(
            f"Expected one SB3 archive at {row['checkpoint_url']}, got {archives}"
        )
    path = hf_hub_download(repo, archives[0], revision=revision)
    cls = TQC if row["nn_method"] == "TQC" else SAC
    torch.set_num_threads(1)
    policy = cls.load(path, device="cpu")

    def act(obs, step):
        if row["task"] == "HumanoidStandup-v5":
            obs = obs[:, :45]
        return policy.predict(obs, deterministic=True)[0]

    return act


def main():
    with (ROOT / "results/mujoco11.csv").open() as f:
        tasks = {row["task"]: row for row in csv.DictReader(f)}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "task",
        choices=["all11", *tasks],
        metavar="TASK",
        help="all11 or one of " + ", ".join(tasks),
    )
    parser.add_argument("--episodes", type=int, default=256)
    parser.add_argument(
        "--nn",
        action="store_true",
        help="Also load the pinned Farama Minari SB3 checkpoints",
    )
    args = parser.parse_args()
    if not 1 <= args.episodes <= 256:
        parser.error("--episodes must be between 1 and 256")
    from envpool.mujoco.gym import heuristic

    with (ROOT / "results/mujoco-episodes.csv").open() as f:
        recorded = {
            (r["task"], int(r["seed"])): (
                float(r["score"]),
                int(r["steps"]),
                r["outcome"],
            )
            for r in csv.DictReader(f)
        }
    seeds = range(60_040_000, 60_040_000 + args.episodes)
    selected = tasks if args.task == "all11" else [args.task]
    for name in selected:
        task = getattr(heuristic, name.removesuffix("-v5"))()
        hl = task.evaluate(seeds)
        assert [r.seed for r in hl] == list(seeds)
        matches = sum(
            (r.score, r.steps, r.outcome) == recorded[name, r.seed] for r in hl
        )
        nn = task.evaluate(seeds, policy=comparison(tasks[name])) if args.nn else None
        if nn:
            assert [r.seed for r in nn] == [r.seed for r in hl]
        print(
            name,
            "n",
            len(hl),
            "HL",
            mean(r.score for r in hl),
            f"({matches}/{len(hl)} exact replays)",
            "NN",
            mean(r.score for r in nn) if nn else "omitted",
            flush=True,
        )


if __name__ == "__main__":
    main()
