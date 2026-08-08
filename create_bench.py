from __future__ import annotations

import argparse
import json
from pathlib import Path

from historical_replay import PAPER_EPISODE_FILES, missing_paper_files


EPISODES = [
    "KXBTCD-26JAN2017",
    "KXHIGHNY-26JAN20",
    "KXNCAAF-26",
    "KXNFLGAME-26JAN11BUFJAC",
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate or scaffold the paper historical benchmark directory layout.")
    parser.add_argument("--episodes-dir", default="episodes", help="Directory containing per-episode historical benchmark files")
    parser.add_argument("--init-dirs", action="store_true", help="Create missing episode directories only; does not create data files")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable validation output")
    args = parser.parse_args()

    root = Path(args.episodes_dir).resolve()
    if args.init_dirs:
        for episode_id in EPISODES:
            (root / episode_id).mkdir(parents=True, exist_ok=True)

    missing = missing_paper_files(root, EPISODES)
    payload = {
        "episodes_dir": str(root),
        "required_files_per_episode": list(PAPER_EPISODE_FILES),
        "episodes": EPISODES,
        "ok": not missing,
        "missing": missing,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    elif missing:
        print(f"Paper benchmark is incomplete under {root}")
        for episode_id, files in missing.items():
            print(f"- {episode_id}: missing {', '.join(files)}")
        print("Place the research-paper historical files in each episode directory, then rerun this command.")
    else:
        print(f"Paper benchmark is complete under {root}")
    return 0 if not missing else 1


if __name__ == "__main__":
    raise SystemExit(main())
