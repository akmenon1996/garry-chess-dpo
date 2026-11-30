"""Optional official Maia-2 adapter. No upstream GarryChess weights are used."""

import contextlib
import importlib.metadata
import json
import sys
from pathlib import Path

import numpy as np

from .data import digest


class MaiaPolicy:
    def __init__(self, checkpoint_dir, kind="rapid", device="cpu"):
        import torch
        from maia2 import inference, model

        torch.set_num_threads(2)
        with contextlib.redirect_stdout(sys.stderr):
            self.model = model.from_pretrained(
                type=kind, device=device, save_root=str(checkpoint_dir)
            )
        self.prepared = inference.prepare()
        self.inference = inference
        path = Path(checkpoint_dir) / f"{kind}_model.pt"
        self.metadata = dict(
            name="Maia-2",
            kind=kind,
            device=device,
            package_version=importlib.metadata.version("maia2"),
            checkpoint_sha256=digest(path),
            inference_source_sha256=digest(inference.__file__),
            loader_source_sha256=digest(model.__file__),
            training_end="2023-11-30",
            training_source="https://github.com/CSSLab/maia2#data",
            rating_policy="Clamp FIDE ratings to Maia-2 supported 1100..2000; scales differ.",
            domain_caveat="Online rapid/blitz policy transferred to elite OTB; not an elite-trained model.",
        )

    def probabilities(self, fen, moves, own_elo=2000, opponent_elo=2000):
        from .history import rating

        own = min(2000, max(1100, int(rating(own_elo) or 2000)))
        opponent = min(2000, max(1100, int(rating(opponent_elo) or 2000)))
        probabilities, _ = self.inference.inference_each(
            self.model, self.prepared, fen, own, opponent
        )
        p = np.array([max(float(probabilities.get(m, 0)), 1e-12) for m in moves])
        if not np.isfinite(p).all() or p.sum() <= 0:
            raise ValueError("Invalid human-policy probabilities")
        return (p / p.sum()).tolist()


def enrich_policy(decisions, out_path, policy):
    source = Path(decisions)
    output = Path(out_path)
    if output.resolve() == source.resolve():
        raise ValueError("Policy enrichment must not overwrite input")
    output.parent.mkdir(parents=True, exist_ok=True)
    if policy.metadata.get("training_end") is None:
        raise ValueError("Document a pretrained training cutoff first")
    count = 0
    with source.open() as src, output.open("w") as dest:
        for line in src:
            row = json.loads(line)
            if row["date"] <= policy.metadata["training_end"]:
                raise ValueError("Evaluation corpus overlaps documented policy training range")
            row["human_probs"] = policy.probabilities(
                row["fen"], row["moves"], row.get("own_elo"), row.get("opponent_elo")
            )
            dest.write(json.dumps(row) + "\n")
            count += 1
    manifest = dict(
        policy=policy.metadata,
        input_sha256=digest(source),
        output_sha256=digest(output),
        positions=count,
    )
    output.with_suffix(".policy.json").write_text(json.dumps(manifest, indent=2))
    return manifest
