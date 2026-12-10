"""Command-line interface: one ``nba-shots`` subcommand per pipeline stage.

Each stage reads its inputs from disk and writes a new output directory, so stages can be rerun
and audited independently. Two safety rules are enforced here and in the stage code:

- Test-split scoring is opt-in: ``evaluate --split test`` and ``predict-llm --split test``
  both require ``--final``.
- Heavy optional dependencies (ultralytics, opencv, nba_api, crewai) are imported only inside
  the handler that needs them, so the core commands work with ``uv sync`` alone.

Structure, for extending the CLI:

- ``build_parser`` assembles the parser from one ``_add_*_commands`` function per stage group.
- ``HANDLERS`` maps each subcommand name to a ``_run_*`` function taking the parsed arguments.
- To add a command, register its arguments in the right ``_add_*`` group and its handler in
  ``HANDLERS``; ``tests/test_cli.py`` checks that every subcommand has a handler.

Usage::

    uv run nba-shots --help
    uv run nba-shots baseline --output artifacts/baseline
    uv run nba-shots train --shots data/processed/kaggle/shots.parquet --output artifacts/run1
    uv run nba-shots <command> --help
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import requests

from .common import load_config, write_json

# Errors that mean "bad input or unavailable resource": reported as a one-line message with
# exit status 1 instead of a traceback. Anything else is a bug and keeps its traceback.
USER_ERRORS = (
    ValueError,
    FileNotFoundError,
    ImportError,
    ConnectionError,
    requests.RequestException,
)

# Conditions accepted by ``predict-llm --conditions`` (defined in agents.CONDITIONS; repeated
# here so building the parser does not import the optional agents dependencies).
LLM_CONDITIONS = [
    "llm_single",
    "llm_single_budget",
    "llm_single_decomposed",
    "llm_single_ensemble",
    "llm_multi",
    "llm_multi_disagreement",
]


# --------------------------------------------------------------------------------------------
# Parser construction
# --------------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """Return the full ``nba-shots`` argument parser with every subcommand registered."""
    parser = argparse.ArgumentParser(prog="nba-shots")
    sub = parser.add_subparsers(dest="command", required=True)
    _add_kaggle_commands(sub)
    _add_model_commands(sub)
    _add_report_commands(sub)
    _add_video_commands(sub)
    _add_basketevent_commands(sub)
    _add_release_audit_commands(sub)
    _add_llm_commands(sub)
    return parser


def _add_kaggle_commands(sub) -> None:
    """Register ``download`` and ``prepare`` (Kaggle 2014-15 shot logs)."""
    download = sub.add_parser("download", help="Download the original Kaggle CSV")
    download.add_argument("--output", type=Path, default=Path("data/raw/shot_logs.csv"))
    prepare = sub.add_parser("prepare", help="Audit CSV and save features and game splits")
    prepare.add_argument("--input", type=Path, required=True)
    prepare.add_argument("--output", type=Path, default=Path("data/processed/kaggle"))
    prepare.add_argument("--config", type=Path)


def _add_model_commands(sub) -> None:
    """Register ``train``, ``cross-validate``, ``baseline`` and ``evaluate``."""
    train = sub.add_parser("train", help="Fit baselines on training games; score validation only")
    train.add_argument("--shots", type=Path, required=True)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--config", type=Path)
    train.add_argument("--cv", type=Path)
    crossval = sub.add_parser(
        "cross-validate", help="Score train+validation shots by date-blocked folds; no test"
    )
    crossval.add_argument("--shots", type=Path, required=True)
    crossval.add_argument("--output", type=Path, required=True)
    crossval.add_argument("--config", type=Path)
    crossval.add_argument("--cv", type=Path)
    crossval.add_argument("--folds", type=int, default=5)
    crossval.add_argument(
        "--forward", action="store_true", help="Fit each block only on earlier blocks"
    )
    baseline = sub.add_parser("baseline", help="Download, prepare and train in one command")
    baseline.add_argument("--input", type=Path)
    baseline.add_argument("--output", type=Path, default=Path("artifacts/baseline"))
    baseline.add_argument("--config", type=Path)
    evaluate = sub.add_parser("evaluate", help="Evaluate saved models without refitting")
    evaluate.add_argument("--run", type=Path, required=True)
    evaluate.add_argument("--shots", type=Path, required=True)
    evaluate.add_argument("--split", choices=["validation", "test"], default="validation")
    evaluate.add_argument("--final", action="store_true")


def _add_report_commands(sub) -> None:
    """Register ``compare`` (paired bootstrap) and ``report`` (Markdown summary)."""
    compare = sub.add_parser("compare", help="Paired game bootstrap for two prediction series")
    compare.add_argument("--predictions", type=Path, nargs="+", required=True)
    compare.add_argument("--baseline", required=True)
    compare.add_argument("--candidate", required=True)
    compare.add_argument("--output", type=Path, required=True)
    compare.add_argument("--repetitions", type=int, default=1000)
    compare.add_argument("--seed", type=int, default=42)
    report = sub.add_parser("report", help="Combine scores and predictions without retraining")
    report.add_argument("--predictions", type=Path, nargs="+", required=True)
    report.add_argument("--output", type=Path, required=True)
    report.add_argument("--selection", type=Path, help="Explicit common evaluation selection CSV")


def _add_video_commands(sub) -> None:
    """Register the 2025-26 video cohort stages (need the ``vision`` extra)."""
    recent = sub.add_parser("collect-recent", help="Cache recent NBA shot records")
    recent.add_argument("--season", default="2025-26")
    recent.add_argument("--output", type=Path, required=True)
    manifest = sub.add_parser(
        "make-manifest", help="Preregister games/shots without outcome selection"
    )
    manifest.add_argument("--shots", type=Path, required=True)
    manifest.add_argument("--output", type=Path, required=True)
    manifest.add_argument("--games", type=int, default=30)
    manifest.add_argument("--shots-per-game", type=int, default=35)
    manifest.add_argument("--seed", type=int, default=42)
    cohort = sub.add_parser("prepare-cohort", help="Register and split a matched video cohort")
    cohort.add_argument("--shots", type=Path, required=True)
    cohort.add_argument("--manifest", type=Path, required=True)
    cohort.add_argument("--output", type=Path, required=True)
    cohort.add_argument("--config", type=Path)
    videos = sub.add_parser("fetch-videos", help="Retrieve clips for a preregistered manifest")
    videos.add_argument("--manifest", type=Path, required=True)
    videos.add_argument("--output", type=Path, required=True)
    videos.add_argument("--limit", type=int, default=20)
    cv = sub.add_parser("extract-cv", help="Extract release-frame pose proxies")
    cv.add_argument("--manifest", type=Path, required=True)
    cv.add_argument("--output", type=Path, required=True)
    cv.add_argument("--weights", default="yolo11n-pose.pt")
    cv.add_argument("--device", default="cpu")
    annotate = sub.add_parser(
        "annotate", help="Interactive tool to annotate release frames and player boxes"
    )
    annotate.add_argument("--manifest", type=Path, required=True)
    annotate.add_argument("--videos", type=Path, help="Directory containing downloaded video clips")
    annotate.add_argument("--weights", default="yolo11n-pose.pt")
    annotate.add_argument("--device", default="cpu")
    annotate.add_argument("--port", type=int, default=8765)
    annotate.add_argument("--host", default="127.0.0.1")
    annotate.add_argument(
        "--no-browser", action="store_true", help="Do not automatically launch browser"
    )


def _add_basketevent_commands(sub) -> None:
    """Register the BasketEvent (H1 box-feature) cohort stages."""
    be_collect = sub.add_parser(
        "collect-basketevent", help="Match BasketEvent shot clips to NBA records, game by game"
    )
    be_collect.add_argument("--output", type=Path, required=True)
    be_collect.add_argument("--limit", type=int)
    be_prepare = sub.add_parser(
        "prepare-basketevent", help="Split collected BasketEvent shots and save box features"
    )
    be_prepare.add_argument("--collection", type=Path, required=True)
    be_prepare.add_argument("--output", type=Path, required=True)
    be_prepare.add_argument("--config", type=Path)


def _add_release_audit_commands(sub) -> None:
    """Register the blinded release-frame audit workflow (sample, review, freeze, score)."""
    audit_sample = sub.add_parser(
        "sample-release-audit", help="Freeze a blinded release audit sample"
    )
    audit_sample.add_argument("--pool", type=Path, required=True)
    audit_sample.add_argument("--output", type=Path, required=True)
    audit_sample.add_argument("--n", type=int, default=50)
    audit_sample.add_argument("--seed", type=int, default=42)
    audit_sample.add_argument("--expected-population", type=int, default=851)
    audit_sample.add_argument("--download", action="store_true")
    audit_frames = sub.add_parser(
        "release-review-frames", help="Render source frames without predictions"
    )
    audit_frames.add_argument("--audit", type=Path, required=True)
    audit_frames.add_argument("--shot-id", required=True)
    audit_frames.add_argument("--start", type=int, default=0)
    audit_frames.add_argument("--stop", type=int)
    audit_frames.add_argument("--step", type=int, default=25)
    for name, help_text in [
        ("freeze-release-references", "Freeze the blind human references before unblinding"),
        ("unblind-release-audit", "Render reference vs. automatic releases for review"),
        ("score-release-audit", "Score automatic releases against frozen references"),
    ]:
        command = sub.add_parser(name, help=help_text)
        command.add_argument("--audit", type=Path, required=True)
        if name == "score-release-audit":
            command.add_argument("--output", type=Path, required=True)


def _add_llm_commands(sub) -> None:
    """Register ``predict-llm`` (local Ollama single- and multi-agent conditions)."""
    agents = sub.add_parser("predict-llm", help="Run a free local Ollama/CrewAI comparison")
    agents.add_argument("--shots", type=Path, required=True)
    agents.add_argument("--cv", type=Path)
    agents.add_argument("--output", type=Path, required=True)
    agents.add_argument("--model", default="qwen3:4b-instruct")
    agents.add_argument("--split", choices=["validation", "test"], default="validation")
    agents.add_argument("--final", action="store_true")
    agents.add_argument("--limit", type=int, default=100)
    agents.add_argument("--seed", type=int, default=42)
    agents.add_argument(
        "--games",
        type=int,
        default=None,
        help="Balance sampled shots across this many games",
    )
    agents.add_argument(
        "--conditions",
        nargs="+",
        choices=LLM_CONDITIONS,
        default=None,
        help="Run only these conditions (default: all five); the core three are required",
    )
    agents.add_argument(
        "--feature-set",
        choices=["default", "boxes"],
        default="default",
        help="default: frozen H2 features; boxes: H1 cohort features with the 9 box features "
        "from --cv (needs --agent-layout four)",
    )
    agents.add_argument(
        "--agent-layout",
        choices=["three", "four"],
        default="three",
        help="three: frozen H2 specialists; four: game context, player history, shot mechanics "
        "and defensive context (needs --feature-set boxes)",
    )
    agents.add_argument(
        "--eligible-shots",
        type=Path,
        default=None,
        help="CSV with a shot_id column; sample only from these shots",
    )
    agents.add_argument("--num-predict", type=int, default=512)
    agents.add_argument("--ollama-url", default="http://127.0.0.1:11434")


# --------------------------------------------------------------------------------------------
# Command handlers: each takes the parsed arguments and returns a JSON-serializable result
# (printed by ``main``) or None.
# --------------------------------------------------------------------------------------------


def _saved_config_path(args) -> Path | None:
    """Return ``--config`` if given, else the ``config.json`` saved next to ``--shots``, if any.

    Training reuses the configuration a dataset was prepared with unless told otherwise.
    """
    prepared_config = args.shots.parent / "config.json"
    return args.config or (prepared_config if prepared_config.exists() else None)


def _run_download(args):
    from .data import download_kaggle

    return {"csv": str(download_kaggle(args.output))}


def _run_prepare(args):
    from .data import prepare_csv

    return {"shots": str(prepare_csv(args.input, args.output, load_config(args.config)))}


def _run_baseline(args):
    """Download (if no ``--input``), prepare and train into a new run directory."""
    from .data import download_kaggle, prepare_csv
    from .models import train_baselines

    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError(f"Run directory is not empty: {args.output}")
    config = load_config(args.config)
    csv = args.input or download_kaggle("data/raw/shot_logs.csv")
    prepared = prepare_csv(csv, args.output / "prepared", config)
    return train_baselines(prepared, args.output / "models", config)


def _run_train(args):
    from .models import train_baselines

    return train_baselines(args.shots, args.output, load_config(_saved_config_path(args)), args.cv)


def _run_cross_validate(args):
    from .models import cross_validate

    config = load_config(_saved_config_path(args))
    return cross_validate(args.shots, args.output, config, args.cv, args.folds, args.forward)


def _run_evaluate(args):
    from .models import evaluate_run

    return evaluate_run(args.run, args.shots, args.split, args.final)


def _read_predictions(paths):
    """Concatenate prediction CSVs, keeping ``game_id`` as text so leading zeros survive."""
    import pandas as pd

    return pd.concat([pd.read_csv(p, dtype={"game_id": str}) for p in paths], ignore_index=True)


def _run_compare(args):
    from .evaluation import paired_comparison

    result = paired_comparison(
        _read_predictions(args.predictions),
        args.baseline,
        args.candidate,
        args.repetitions,
        args.seed,
    )
    write_json(args.output, result)
    return result


def _run_report(args):
    import pandas as pd

    from .evaluation import write_scores
    from .report import create_report

    selection = pd.read_csv(args.selection) if args.selection else None
    return create_report(_read_predictions(args.predictions), args.output, write_scores, selection)


def _run_collect_recent(args):
    from . import vision

    return vision.collect_recent(args.season, args.output)


def _run_make_manifest(args):
    from . import vision

    return vision.make_manifest(args.shots, args.output, args.games, args.shots_per_game, args.seed)


def _run_prepare_cohort(args):
    from . import vision

    return vision.prepare_cohort(args.shots, args.manifest, args.output, load_config(args.config))


def _run_fetch_videos(args):
    from . import vision

    return vision.fetch_videos(args.manifest, args.output, args.limit)


def _run_extract_cv(args):
    from . import vision

    return vision.extract_cv(args.manifest, args.output, args.weights, args.device)


def _run_annotate(args):
    """Serve the annotation tool until interrupted."""
    from .annotate import start_annotation_server

    start_annotation_server(
        manifest_path=args.manifest,
        video_dir=args.videos,
        host=args.host,
        port=args.port,
        weights=args.weights,
        device=args.device,
        open_browser=not args.no_browser,
    )
    return {"status": "completed"}


def _run_collect_basketevent(args):
    from . import basketevent

    return basketevent.collect_basketevent(args.output, args.limit)


def _run_prepare_basketevent(args):
    from . import basketevent

    return basketevent.prepare_basketevent(args.collection, args.output, load_config(args.config))


def _run_sample_release_audit(args):
    from . import release_audit

    return release_audit.sample_audit(
        args.pool, args.output, args.n, args.seed, args.expected_population, args.download
    )


def _run_release_review_frames(args):
    from . import release_audit

    return release_audit.render_frames(args.audit, args.shot_id, args.start, args.stop, args.step)


def _run_freeze_release_references(args):
    from . import release_audit

    return release_audit.freeze_references(args.audit)


def _run_unblind_release_audit(args):
    from . import release_audit

    return release_audit.unblind_audit(args.audit)


def _run_score_release_audit(args):
    from . import release_audit

    return release_audit.score_audit(args.audit, args.output)


def _run_predict_llm(args):
    from .agents import run_agents

    return run_agents(
        args.shots,
        args.output,
        args.cv,
        args.model,
        args.split,
        args.final,
        args.limit,
        args.seed,
        args.num_predict,
        args.ollama_url,
        args.games,
        args.conditions,
        feature_set=args.feature_set,
        agent_layout=args.agent_layout,
        eligible_shots=args.eligible_shots,
    )


HANDLERS = {
    "download": _run_download,
    "prepare": _run_prepare,
    "train": _run_train,
    "cross-validate": _run_cross_validate,
    "baseline": _run_baseline,
    "evaluate": _run_evaluate,
    "compare": _run_compare,
    "report": _run_report,
    "collect-recent": _run_collect_recent,
    "make-manifest": _run_make_manifest,
    "prepare-cohort": _run_prepare_cohort,
    "fetch-videos": _run_fetch_videos,
    "extract-cv": _run_extract_cv,
    "annotate": _run_annotate,
    "collect-basketevent": _run_collect_basketevent,
    "prepare-basketevent": _run_prepare_basketevent,
    "sample-release-audit": _run_sample_release_audit,
    "release-review-frames": _run_release_review_frames,
    "freeze-release-references": _run_freeze_release_references,
    "unblind-release-audit": _run_unblind_release_audit,
    "score-release-audit": _run_score_release_audit,
    "predict-llm": _run_predict_llm,
}


# --------------------------------------------------------------------------------------------
# Entry points
# --------------------------------------------------------------------------------------------


def execute(args):
    """Run the handler for ``args.command`` and return its result.

    Raises ValueError for a command with no registered handler.
    """
    handler = HANDLERS.get(args.command)
    if handler is None:
        raise ValueError(f"Unknown command: {args.command}")
    return handler(args)


def main(argv=None):
    """Parse ``argv`` (default: ``sys.argv``), run the command and print its result as JSON.

    Expected failures (``USER_ERRORS``) exit with status 1 and a one-line ``Error:`` message.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result = execute(args)
    except USER_ERRORS as error:
        parser.exit(1, f"Error: {error}\n")
    if result is not None:
        print(json.dumps(result, indent=2, allow_nan=False, default=str))


if __name__ == "__main__":
    sys.exit(main())
