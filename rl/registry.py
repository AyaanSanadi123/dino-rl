"""Hugging Face Hub model registry client & lightweight HTTPS fetcher for Dino RL.

Design note:
- Top-level imports use ONLY the Python standard library so the slim Docker
  serving container can call ``fetch_remote_npz()`` without installing
  ``huggingface_hub``, ``torch``, or ``mlflow``.
- ``download_champion()`` and ``upload_champion()`` lazily import
  ``huggingface_hub`` for training and CI/CT workflows.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

CHAMPION_ZIP = "champion.zip"
CHAMPION_NPZ = "champion.npz"
METADATA_JSON = "metadata.json"
HISTORY_JSON = "history.json"
DEFAULT_HF_BASE_URL = "https://huggingface.co"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_write_bytes(dest_path: Path, data: bytes) -> Path:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{dest_path.name}.",
        suffix=".tmp",
        dir=str(dest_path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, dest_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return dest_path


def build_raw_hf_url(
    repo_id: str,
    filename: str = CHAMPION_NPZ,
    revision: str = "main",
    base_url: str = DEFAULT_HF_BASE_URL,
) -> str:
    """Construct a direct HTTPS download URL for a file in a public HF Model repo."""
    clean_base = base_url.rstrip("/")
    clean_repo = repo_id.strip().strip("/")
    clean_file = filename.lstrip("/")
    return f"{clean_base}/{clean_repo}/resolve/{revision}/{clean_file}"


def fetch_remote_npz(
    repo_id: str,
    dest_path: Path | str,
    *,
    filename: str = CHAMPION_NPZ,
    revision: str = "main",
    timeout: float = 10.0,
    base_url: str = DEFAULT_HF_BASE_URL,
    token: str | None = None,
) -> Path | None:
    """Download champion .npz directly over HTTPS (stdlib only — zero extra deps).

    Returns ``Path(dest_path)`` on success, or ``None`` if the remote repo does
    not yet contain ``filename`` (HTTP 404). Raises ``RuntimeError`` on other
    network/HTTP failures.
    """
    url = build_raw_hf_url(repo_id, filename=filename, revision=revision, base_url=base_url)
    headers = {"User-Agent": "dino-rl-service/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    req = Request(url, headers=headers)
    try:
        with urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                raise RuntimeError(f"Unexpected HTTP {resp.status} fetching {url}")
            payload = resp.read()
    except HTTPError as exc:
        if exc.code == 404:
            return None
        raise RuntimeError(f"HTTP {exc.code} fetching {url}: {exc.reason}") from exc
    except URLError as exc:
        raise RuntimeError(f"Network error fetching {url}: {exc.reason}") from exc

    if not payload:
        raise RuntimeError(f"Downloaded empty payload from {url}")

    return _atomic_write_bytes(Path(dest_path), payload)


def build_model_card(repo_id: str, history: list[dict[str, Any]]) -> str:
    """Generate a Hugging Face Model Card README.md with a live generation leaderboard."""
    latest = history[-1] if history else {}
    latest_gen = latest.get("generation", 0)
    latest_score = latest.get("mean_score", 0.0)

    lines = [
        "---",
        "license: mit",
        "tags:",
        "  - reinforcement-learning",
        "  - ppo",
        "  - stable-baselines3",
        "  - dino-rl",
        "  - mlops",
        "library_name: stable-baselines3",
        "---",
        "",
        f"# Dino RL — Actor-Critic PPO (`{repo_id}`)",
        "",
        "Automated MLOps model registry for [dino-rl](https://github.com/AyaanSanadi123/dino-rl): "
        "a headless C++17 Chrome Dino engine trained continuously with Actor-Critic PPO "
        "(`24 → 64 → 64 → 3` Actor, `24 → 64 → 64 → 1` Critic).",
        "",
        f"- **Current Champion:** `Gen {latest_gen}`",
        f"- **Champion Mean Score:** `{latest_score:.1f}`",
        f"- **Artifacts:** `{CHAMPION_ZIP}` (SB3 training checkpoint), `{CHAMPION_NPZ}` (lightweight NumPy serving weights), `{METADATA_JSON}`, `{HISTORY_JSON}`",
        "",
        "## Generation History",
        "",
        "| Generation | Mean Score | Std | Timesteps | LR | Ent Coef | Seed | Promoted At (UTC) |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]

    for entry in reversed(history[-30:]):
        hp = entry.get("hyperparams", {})
        lines.append(
            f"| Gen {entry.get('generation', '?')} "
            f"| {float(entry.get('mean_score', 0.0)):.1f} "
            f"| {float(entry.get('std_score', 0.0)):.1f} "
            f"| {int(entry.get('timesteps', 0)):,} "
            f"| {hp.get('lr', '-')} "
            f"| {hp.get('ent_coef', '-')} "
            f"| {hp.get('seed', '-')} "
            f"| {entry.get('promoted_at', '-')} |"
        )

    lines.append("")
    return "\n".join(lines)


def download_champion(
    repo_id: str,
    dest_dir: Path | str,
    *,
    token: str | None = None,
    revision: str = "main",
) -> dict[str, Any]:
    """Download champion artifacts from Hugging Face Hub into ``dest_dir``.

    Gracefully returns ``{"exists": False, "generation": 0, ...}`` if the repo
    does not yet have a champion uploaded.
    """
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError

    target_dir = Path(dest_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    effective_token = token or os.environ.get("HF_TOKEN") or None

    def _try_download(filename: str) -> Path | None:
        try:
            downloaded = hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                revision=revision,
                token=effective_token,
                local_dir=str(target_dir),
            )
            return Path(downloaded)
        except EntryNotFoundError:
            return None
        except RepositoryNotFoundError as exc:
            raise FileNotFoundError(f"Hugging Face repo not found: {repo_id}") from exc

    zip_path = _try_download(CHAMPION_ZIP)
    npz_path = _try_download(CHAMPION_NPZ)
    meta_path = _try_download(METADATA_JSON)
    history_path = _try_download(HISTORY_JSON)

    metadata: dict[str, Any] = {}
    if meta_path is not None and meta_path.is_file():
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))

    history: list[dict[str, Any]] = []
    if history_path is not None and history_path.is_file():
        loaded_hist = json.loads(history_path.read_text(encoding="utf-8"))
        if isinstance(loaded_hist, list):
            history = loaded_hist

    exists = zip_path is not None or npz_path is not None
    generation = int(metadata.get("generation", 0)) if exists else 0

    return {
        "exists": exists,
        "repo_id": repo_id,
        "generation": generation,
        "zip_path": str(zip_path) if zip_path else None,
        "npz_path": str(npz_path) if npz_path else None,
        "metadata": metadata,
        "history": history,
    }


def upload_champion(
    repo_id: str,
    zip_path: Path | str,
    npz_path: Path | str,
    *,
    generation: int,
    mean_score: float,
    std_score: float = 0.0,
    timesteps: int = 0,
    hyperparams: dict[str, Any] | None = None,
    token: str | None = None,
    create_tag: bool = True,
) -> dict[str, Any]:
    """Upload a newly promoted Champion (.zip, .npz, metadata, history, README) and tag gen-N."""
    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError

    zip_file = Path(zip_path)
    npz_file = Path(npz_path)
    if not zip_file.is_file():
        raise FileNotFoundError(f"Champion .zip not found: {zip_file}")
    if not npz_file.is_file():
        raise FileNotFoundError(f"Champion .npz not found: {npz_file}")

    effective_token = token or os.environ.get("HF_TOKEN")
    if not effective_token:
        raise ValueError("HF_TOKEN is required to upload to Hugging Face Hub.")

    api = HfApi(token=effective_token)

    # Fetch existing history.json if present so we append cleanly
    history: list[dict[str, Any]] = []
    try:
        hist_file = hf_hub_download(
            repo_id=repo_id,
            filename=HISTORY_JSON,
            token=effective_token,
        )
        loaded = json.loads(Path(hist_file).read_text(encoding="utf-8"))
        if isinstance(loaded, list):
            history = loaded
    except EntryNotFoundError:
        history = []

    promoted_at = _utc_now_iso()
    metadata: dict[str, Any] = {
        "generation": int(generation),
        "mean_score": float(mean_score),
        "std_score": float(std_score),
        "timesteps": int(timesteps),
        "hyperparams": dict(hyperparams or {}),
        "promoted_at": promoted_at,
        "repo_id": repo_id,
    }
    history.append(metadata)

    model_card = build_model_card(repo_id, history)

    with tempfile.TemporaryDirectory(prefix="dino_hf_upload_") as tmp_dir:
        tmp = Path(tmp_dir)
        meta_file = tmp / METADATA_JSON
        hist_out = tmp / HISTORY_JSON
        readme_out = tmp / "README.md"

        meta_file.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        hist_out.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        readme_out.write_text(model_card, encoding="utf-8")

        operations = [
            CommitOperationAdd(path_in_repo=CHAMPION_ZIP, path_or_fileobj=str(zip_file)),
            CommitOperationAdd(path_in_repo=CHAMPION_NPZ, path_or_fileobj=str(npz_file)),
            CommitOperationAdd(path_in_repo=METADATA_JSON, path_or_fileobj=str(meta_file)),
            CommitOperationAdd(path_in_repo=HISTORY_JSON, path_or_fileobj=str(hist_out)),
            CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(readme_out)),
        ]
        commit_info = api.create_commit(
            repo_id=repo_id,
            repo_type="model",
            operations=operations,
            commit_message=f"Promote Champion Gen {generation} (mean_score={mean_score:.1f})",
        )

    tag_name = f"gen-{generation}"
    if create_tag:
        api.create_tag(
            repo_id=repo_id,
            repo_type="model",
            tag=tag_name,
            tag_message=f"Champion Gen {generation} (mean_score={mean_score:.1f})",
            exist_ok=True,
        )

    return {
        "repo_id": repo_id,
        "generation": int(generation),
        "tag": tag_name if create_tag else None,
        "commit_url": getattr(commit_info, "commit_url", None),
        "metadata": metadata,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Dino RL Hugging Face Hub Model Registry CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    dl = sub.add_parser("download-champion", help="Download champion.zip, champion.npz, and metadata.")
    dl.add_argument("--repo", default=os.environ.get("HF_REPO_ID"), required=False)
    dl.add_argument("--dest", type=Path, default=Path("models"))
    dl.add_argument("--revision", default="main")

    fetch = sub.add_parser("fetch-npz", help="Download champion.npz directly via HTTPS (no hf_hub needed).")
    fetch.add_argument("--repo", default=os.environ.get("HF_REPO_ID"), required=False)
    fetch.add_argument("--out", type=Path, default=Path("models/best_model.npz"))
    fetch.add_argument("--revision", default="main")

    up = sub.add_parser("upload-champion", help="Upload a promoted Champion and tag gen-N.")
    up.add_argument("--repo", default=os.environ.get("HF_REPO_ID"), required=False)
    up.add_argument("--zip", dest="zip_path", type=Path, required=True)
    up.add_argument("--npz", dest="npz_path", type=Path, required=True)
    up.add_argument("--generation", type=int, required=True)
    up.add_argument("--mean-score", type=float, required=True)
    up.add_argument("--std-score", type=float, default=0.0)
    up.add_argument("--timesteps", type=int, default=0)
    up.add_argument("--lr", type=float, default=None)
    up.add_argument("--ent-coef", type=float, default=None)
    up.add_argument("--seed", type=int, default=None)
    up.add_argument("--no-tag", action="store_true")

    return parser


def main() -> None:
    parser = _build_arg_parser()
    args = parser.parse_args()
    repo = args.repo
    if not repo:
        parser.error("Provide --repo <user/repo> or set HF_REPO_ID environment variable.")

    if args.command == "download-champion":
        info = download_champion(repo, args.dest, revision=args.revision)
        print(json.dumps(info, indent=2))
    elif args.command == "fetch-npz":
        out = fetch_remote_npz(repo, args.out, revision=args.revision)
        if out is None:
            print(f"No remote {CHAMPION_NPZ} found in {repo} yet (Gen 0).")
        else:
            print(f"Downloaded {CHAMPION_NPZ} -> {out}")
    elif args.command == "upload-champion":
        hyperparams = {
            k: v
            for k, v in (("lr", args.lr), ("ent_coef", args.ent_coef), ("seed", args.seed))
            if v is not None
        }
        result = upload_champion(
            repo,
            args.zip_path,
            args.npz_path,
            generation=args.generation,
            mean_score=args.mean_score,
            std_score=args.std_score,
            timesteps=args.timesteps,
            hyperparams=hyperparams,
            create_tag=not args.no_tag,
        )
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
