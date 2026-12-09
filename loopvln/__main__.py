"""Command line entry point: ``python -m loopvln ...``."""

from __future__ import annotations

import argparse
import json
import sys
from loopvln.config import load_config
from loopvln.replay import validate_run
from loopvln.runner import load_episode_ids, resume_experiment, run_experiment
from loopvln.viewer import serve


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="LoopVLN navigation and evaluation")
    sub = parser.add_subparsers(dest="command")
    run = sub.add_parser("run", help="evaluate an episode set in Habitat")
    run.add_argument("--config", action="append", required=True, help="YAML config; repeat for overlays")
    run.add_argument("--episodes-file", default=None, help="text/JSON(.gz) episode list (default: every episode of environment.data_path)")
    run.add_argument("--limit", type=int, default=None)
    run.add_argument("--workers", type=int, default=None, help="override number of parallel workers")
    inspect = sub.add_parser("inspect", help="validate and summarize a run directory")
    inspect.add_argument("run_dir")
    resume = sub.add_parser("resume", help="resume failed/incomplete attempts")
    resume.add_argument("run_dir")
    resume.add_argument("--config", action="append", required=True, help="same base + overlay YAML config(s)")
    resume.add_argument("--episodes-file", default=None)
    resume.add_argument("--limit", type=int, default=None)
    viewer = sub.add_parser("serve", help="serve a read-only web viewer for a run")
    viewer.add_argument("run_dir", help="completed or running LoopVLN run directory")
    viewer.add_argument("--host", default="0.0.0.0")
    viewer.add_argument("--port", type=int, default=9999)
    viewer.add_argument("--cache-dir", default=None, help="Habitat replay cache (default: data/loopvln/_viewer_cache/<run>)")
    viewer.add_argument("--no-replay", action="store_true", help="do not start Habitat; show logged images only")
    viewer.add_argument("--prerender", action="store_true", help="replay every episode in the background at start")
    args = parser.parse_args(argv)
    if args.command == "inspect":
        print(json.dumps(validate_run(args.run_dir), indent=2, ensure_ascii=False))
        return 0
    if args.command == "serve":
        serve(args.run_dir, host=args.host, port=args.port, cache_dir=args.cache_dir, replay=not args.no_replay, prerender=args.prerender)
        return 0
    if args.command == "resume":
        config = load_config(args.config)
        episodes = load_episode_ids(args.episodes_file, args.limit) if args.episodes_file else None
        print(str(resume_experiment(config, args.run_dir, episodes)))
        return 0
    if args.command != "run":
        parser.print_help()
        return 2
    config = load_config(args.config)
    if getattr(args, "workers", None) is not None:
        config.runtime.workers = int(args.workers)
    episodes_file = args.episodes_file or (config.environment.data_path or "").format(split=config.environment.split)
    if not episodes_file:
        parser.error("--episodes-file is required when environment.data_path is not set")
    path = run_experiment(config, load_episode_ids(episodes_file, args.limit))
    print(str(path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
