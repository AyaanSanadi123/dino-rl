"""Mini Grid Search winner selector & Champion-vs-Challenger promotion gate.

Reads candidate metadata + evaluation JSON files produced by parallel matrix
runners, ranks them, compares the #1 Challenger against the current Champion,
writes a Markdown leaderboard (for GITHUB_STEP_SUMMARY), and outputs the
promotion decision.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def select_best_candidate(
    candidates: list[dict[str, Any]],
    *,
    champion_score: float,
    champion_gen: int,
    next_gen: int,
    min_improvement: float = 0.0,
) -> dict[str, Any]:
    """Rank Grid Search candidates and decide whether the best Challenger beats the Champion."""
    if not candidates:
        raise ValueError("No Grid Search candidates found to evaluate.")

    ranked = sorted(
        candidates,
        key=lambda c: (float(c["mean_score"]), float(c.get("mean_return", 0.0))),
        reverse=True,
    )
    winner = ranked[0]
    best_score = float(winner["mean_score"])

    if champion_gen <= 0:
        # Bootstrapping Gen 0 -> Gen 1 always promotes the strongest trained candidate
        required_score = 0.0
        promoted = best_score >= 0.0
    else:
        required_score = float(champion_score) * (1.0 + float(min_improvement))
        promoted = best_score >= required_score

    return {
        "promoted": bool(promoted),
        "champion_gen": int(champion_gen),
        "next_gen": int(next_gen),
        "champion_score": round(float(champion_score), 2),
        "required_score": round(float(required_score), 2),
        "min_improvement": float(min_improvement),
        "winner": winner,
        "leaderboard": ranked,
    }


def render_summary_markdown(decision: dict[str, Any]) -> str:
    """Render a clean Markdown leaderboard table for GitHub Actions Job Summary."""
    winner = decision["winner"]
    promoted = decision["promoted"]
    verdict = (
        f"✅ **PROMOTED → Gen {decision['next_gen']}** (`{winner['name']}`)"
        if promoted
        else f"❌ **REJECTED** — keeping Champion `Gen {decision['champion_gen']}`"
    )

    lines = [
        f"## Dino RL — Mini Grid Search (Gen {decision['champion_gen']} → Gen {decision['next_gen']})",
        "",
        f"- **Decision:** {verdict}",
        f"- **Current Champion (`Gen {decision['champion_gen']}`):** `{decision['champion_score']:.1f}` mean score",
        f"- **Required Threshold:** `{decision['required_score']:.1f}` (margin `{decision['min_improvement'] * 100:.1f}%`)",
        f"- **Best Challenger (`{winner['name']}`):** `{float(winner['mean_score']):.1f}` ± `{float(winner.get('std_score', 0.0)):.1f}`",
        "",
        "### Candidate Leaderboard",
        "",
        "| Rank | Candidate | LR | Ent Coef | Seed | Mean Score | Std | Max Score | Mean Ticks |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for idx, cand in enumerate(decision["leaderboard"], start=1):
        rank_label = "🏆 1" if idx == 1 else str(idx)
        lines.append(
            f"| {rank_label} "
            f"| `{cand['name']}` "
            f"| `{cand['lr']}` "
            f"| `{cand['ent_coef']}` "
            f"| `{cand['seed']}` "
            f"| **{float(cand['mean_score']):.1f}** "
            f"| {float(cand.get('std_score', 0.0)):.1f} "
            f"| {int(cand.get('max_score', 0))} "
            f"| {float(cand.get('mean_ticks', 0.0)):.0f} |"
        )

    lines.append("")
    return "\n".join(lines)


def load_candidates_from_dir(candidates_dir: Path) -> list[dict[str, Any]]:
    """Discover candidate.json + eval.json pairs under ``candidates_dir``."""
    found: list[dict[str, Any]] = []
    for meta_path in sorted(candidates_dir.rglob("candidate.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        cand_dir = meta_path.parent
        eval_path = cand_dir / meta.get("eval_file", "eval.json")
        eval_data = json.loads(eval_path.read_text(encoding="utf-8"))

        zip_path = cand_dir / meta.get("zip_file", "best_model.zip")
        npz_path = cand_dir / meta.get("npz_file", "best_model.npz")
        if not zip_path.is_file():
            zip_path = cand_dir / "final_model.zip"
        if not npz_path.is_file():
            npz_path = cand_dir / "final_model.npz"

        found.append(
            {
                "name": str(meta["name"]),
                "lr": float(meta["lr"]),
                "ent_coef": float(meta["ent_coef"]),
                "seed": int(meta["seed"]),
                "timesteps": int(meta.get("timesteps", 0)),
                "mean_score": float(eval_data["mean_score"]),
                "std_score": float(eval_data.get("std_score", 0.0)),
                "max_score": int(eval_data.get("max_score", 0)),
                "mean_ticks": float(eval_data.get("mean_ticks", 0.0)),
                "mean_return": float(eval_data.get("mean_return", 0.0)),
                "zip_path": str(zip_path),
                "npz_path": str(npz_path),
            }
        )
    return found


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Select best Mini Grid Search candidate.")
    parser.add_argument("--candidates-dir", type=Path, required=True)
    parser.add_argument("--champion-score", type=float, default=0.0)
    parser.add_argument("--champion-gen", type=int, default=0)
    parser.add_argument("--next-gen", type=int, required=True)
    parser.add_argument("--min-improvement", type=float, default=0.0)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--summary-md", type=Path, default=None)
    parser.add_argument("--github-output", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    candidates = load_candidates_from_dir(args.candidates_dir)
    decision = select_best_candidate(
        candidates,
        champion_score=args.champion_score,
        champion_gen=args.champion_gen,
        next_gen=args.next_gen,
        min_improvement=args.min_improvement,
    )
    summary_md = render_summary_markdown(decision)
    print(summary_md)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")

    if args.summary_md is not None:
        args.summary_md.parent.mkdir(parents=True, exist_ok=True)
        with args.summary_md.open("a", encoding="utf-8") as handle:
            handle.write(summary_md + "\n")

    if args.github_output is not None:
        winner = decision["winner"]
        with args.github_output.open("a", encoding="utf-8") as handle:
            handle.write(f"promoted={'true' if decision['promoted'] else 'false'}\n")
            handle.write(f"winner_name={winner['name']}\n")
            handle.write(f"winner_zip={winner['zip_path']}\n")
            handle.write(f"winner_npz={winner['npz_path']}\n")
            handle.write(f"winner_mean_score={winner['mean_score']}\n")
            handle.write(f"winner_std_score={winner['std_score']}\n")
            handle.write(f"winner_timesteps={winner['timesteps']}\n")
            handle.write(f"winner_lr={winner['lr']}\n")
            handle.write(f"winner_ent_coef={winner['ent_coef']}\n")
            handle.write(f"winner_seed={winner['seed']}\n")


if __name__ == "__main__":
    main()
