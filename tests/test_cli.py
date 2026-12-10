"""Tests for the nba-shots CLI (src/nba_shots/cli.py).

The first test runs the installed CLI end to end on synthetic data from outside the checkout;
the rest are unit tests of the parser, the handler table and main(), with backends faked.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from nba_shots import cli


def test_baseline_cli_accepts_local_csv_and_scores_validation(raw_shots, tmp_path):
    source = tmp_path / "shot logs.csv"
    output = tmp_path / "baseline run"
    config = tmp_path / "config.json"
    raw_shots.to_csv(source, index=False)
    config.write_text(json.dumps({"xgboost": {"n_estimators": 5}}), encoding="utf-8")

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "nba_shots",
            "baseline",
            "--input",
            source,
            "--output",
            output,
            "--config",
            config,
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.returncode == 0, result.stderr
    metrics = json.loads(result.stdout)
    assert {row["model"] for row in metrics} == {"constant", "logistic_regression", "xgboost"}
    shots = pd.read_parquet(output / "prepared" / "shots.parquet")
    predictions = pd.read_csv(output / "models" / "validation_predictions.csv")
    assert set(predictions.shot_id) == set(shots.loc[shots.split.eq("validation"), "shot_id"])
    assert not (output / "models" / "test_predictions.csv").exists()


# ---------------------------------------------------------------------------------------------
# Unit tests for the parser, the handler table and main(); backends are replaced by fakes.
# ---------------------------------------------------------------------------------------------


def subcommands(parser: argparse.ArgumentParser) -> set[str]:
    action = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    return set(action.choices)


def test_every_subcommand_has_a_handler_and_vice_versa():
    assert subcommands(cli.build_parser()) == set(cli.HANDLERS)


def test_execute_rejects_unknown_command():
    with pytest.raises(ValueError, match="Unknown command"):
        cli.execute(argparse.Namespace(command="no-such-command"))


def test_execute_dispatches_to_registered_handler(monkeypatch):
    calls = []
    monkeypatch.setitem(cli.HANDLERS, "download", lambda args: calls.append(args) or {"ok": 1})
    args = argparse.Namespace(command="download")
    assert cli.execute(args) == {"ok": 1}
    assert calls == [args]


def test_main_prints_handler_result_as_json(monkeypatch, capsys):
    monkeypatch.setitem(cli.HANDLERS, "download", lambda args: {"csv": str(args.output)})
    cli.main(["download", "--output", "x.csv"])
    assert json.loads(capsys.readouterr().out) == {"csv": "x.csv"}


def test_main_prints_nothing_for_none_result(monkeypatch, capsys):
    monkeypatch.setitem(cli.HANDLERS, "download", lambda args: None)
    cli.main(["download"])
    assert capsys.readouterr().out == ""


def test_main_turns_user_errors_into_exit_status_one(monkeypatch, capsys):
    def fail(args):
        raise ValueError("bad input")

    monkeypatch.setitem(cli.HANDLERS, "download", fail)
    with pytest.raises(SystemExit) as stop:
        cli.main(["download"])
    assert stop.value.code == 1
    assert "Error: bad input" in capsys.readouterr().err


def test_main_lets_programming_errors_propagate(monkeypatch):
    def bug(args):
        raise KeyError("unexpected")

    monkeypatch.setitem(cli.HANDLERS, "download", bug)
    with pytest.raises(KeyError):
        cli.main(["download"])


def test_parser_defaults_keep_test_split_opt_in():
    args = cli.build_parser().parse_args(["evaluate", "--run", "r", "--shots", "s.parquet"])
    assert (args.split, args.final) == ("validation", False)
    llm = cli.build_parser().parse_args(["predict-llm", "--shots", "s", "--output", "o"])
    assert (llm.split, llm.final, llm.conditions) == ("validation", False, None)


def test_parser_rejects_unknown_llm_condition():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(
            ["predict-llm", "--shots", "s", "--output", "o", "--conditions", "llm_magic"]
        )


def test_score_release_audit_requires_output_but_freeze_does_not():
    parser = cli.build_parser()
    assert parser.parse_args(["freeze-release-references", "--audit", "a"]).audit == Path("a")
    with pytest.raises(SystemExit):
        parser.parse_args(["score-release-audit", "--audit", "a"])


def test_llm_condition_choices_cover_agent_conditions():
    agents = pytest.importorskip("nba_shots.agents")
    assert set(agents.CONDITIONS) <= set(cli.LLM_CONDITIONS)


def test_saved_config_path_prefers_explicit_config(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    args = argparse.Namespace(shots=tmp_path / "shots.parquet", config=Path("mine.json"))
    assert cli._saved_config_path(args) == Path("mine.json")


def test_saved_config_path_falls_back_to_prepared_config(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    args = argparse.Namespace(shots=tmp_path / "shots.parquet", config=None)
    assert cli._saved_config_path(args) == tmp_path / "config.json"


def test_saved_config_path_is_none_without_any_config(tmp_path):
    args = argparse.Namespace(shots=tmp_path / "shots.parquet", config=None)
    assert cli._saved_config_path(args) is None


def test_train_handler_passes_saved_config(monkeypatch, tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"seed": 7}))
    seen = {}

    def fake_train(shots, output, config, cv):
        seen.update(shots=shots, output=output, seed=config["seed"], cv=cv)
        return []

    monkeypatch.setattr("nba_shots.models.train_baselines", fake_train)
    args = cli.build_parser().parse_args(
        ["train", "--shots", str(tmp_path / "shots.parquet"), "--output", "out"]
    )
    cli.execute(args)
    assert seen == {
        "shots": tmp_path / "shots.parquet",
        "output": Path("out"),
        "seed": 7,
        "cv": None,
    }


def test_evaluate_handler_forwards_final_flag(monkeypatch):
    seen = []
    monkeypatch.setattr("nba_shots.models.evaluate_run", lambda *a: seen.append(a) or [])
    args = cli.build_parser().parse_args(
        ["evaluate", "--run", "r", "--shots", "s", "--split", "test", "--final"]
    )
    cli.execute(args)
    assert seen == [(Path("r"), Path("s"), "test", True)]


def test_baseline_handler_refuses_nonempty_output(tmp_path):
    (tmp_path / "existing.txt").write_text("keep me")
    args = cli.build_parser().parse_args(["baseline", "--output", str(tmp_path)])
    with pytest.raises(ValueError, match="not empty"):
        cli.execute(args)
    assert (tmp_path / "existing.txt").read_text() == "keep me"


def test_read_predictions_keeps_leading_zeros_in_game_ids(tmp_path):
    first, second = tmp_path / "a.csv", tmp_path / "b.csv"
    pd.DataFrame({"game_id": ["0021400001"], "p_make": [0.4]}).to_csv(first, index=False)
    pd.DataFrame({"game_id": ["0021400002"], "p_make": [0.6]}).to_csv(second, index=False)
    combined = cli._read_predictions([first, second])
    assert combined["game_id"].tolist() == ["0021400001", "0021400002"]


def test_compare_handler_writes_paired_result(tmp_path):
    rows = []
    for game in range(4):
        for shot in range(2):
            for model, p in [("base", 0.5), ("cand", 0.6 if shot else 0.4)]:
                rows.append(
                    {
                        "shot_id": f"s{game}{shot}",
                        "game_id": f"00{game}",
                        "cohort": "c",
                        "split": "validation",
                        "model": model,
                        "y_true": shot,
                        "p_make": p,
                    }
                )
    source = tmp_path / "predictions.csv"
    pd.DataFrame(rows).to_csv(source, index=False)
    output = tmp_path / "compare.json"
    args = cli.build_parser().parse_args(
        ["compare", "--predictions", str(source), "--baseline", "base"]
        + ["--candidate", "cand", "--output", str(output), "--repetitions", "50"]
    )
    result = cli.execute(args)
    assert result["n_games"] == 4
    assert result["brier_delta_candidate_minus_baseline"] < 0
    assert json.loads(output.read_text()) == result
