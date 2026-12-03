"""Tests for the CLI end to end, on the synthetic fixture."""

from __future__ import annotations

import json

import pytest

from cib_credit_rating import __version__, main


def test_binary_grouped_json(synthetic_csv, capsys):
    assert main(["--data", synthetic_csv, "--json", "--folds", "3"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["meta"]["rows"] > 0
    assert payload["meta"]["task"] == "binary"
    assert set(payload["results"]) == {"logistic", "gbm"}
    for model in payload["results"].values():
        assert 0.0 <= model["mean"]["auc"] <= 1.0
        assert len(model["folds"]) == 3


def test_binary_temporal_json(synthetic_csv, capsys):
    assert (
        main(
            [
                "--data",
                synthetic_csv,
                "--json",
                "--protocol",
                "temporal",
                "--cutoff",
                "2014",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    split = payload["split"]
    assert split["n_train"] > 0 and split["n_test"] > 0
    # A temporal split holds out years, not obligors; the overlap must be
    # reported rather than silently inflating the score.
    assert 0.0 <= split["test_firm_seen_share"] <= 1.0
    assert 0.0 <= split["test_row_seen_share"] <= 1.0
    for model in payload["models"].values():
        assert 0.0 <= model["metrics"]["auc"] <= 1.0


def test_ordinal_json(synthetic_csv, capsys):
    assert (
        main(["--data", synthetic_csv, "--json", "--task", "ordinal", "--folds", "3"])
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    for model in payload["results"].values():
        assert -1.0 <= model["qwk_mean"] <= 1.0
        assert model["mae_mean"] >= 0


def test_single_model_selection(synthetic_csv, capsys):
    assert (
        main(
            ["--data", synthetic_csv, "--json", "--models", "logistic", "--folds", "2"]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert set(payload["results"]) == {"logistic"}


def test_table_output_renders(synthetic_csv, capsys):
    assert main(["--data", synthetic_csv, "--models", "logistic", "--folds", "2"]) == 0
    out = capsys.readouterr().out
    assert "AUC" in out and "logistic" in out


def test_temporal_table_states_the_obligor_overlap(synthetic_csv, capsys):
    assert (
        main(
            [
                "--data",
                synthetic_csv,
                "--models",
                "logistic",
                "--protocol",
                "temporal",
                "--cutoff",
                "2014",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    # The caveat text is the whole point: unseen years is not unseen obligors.
    assert "not unseen obligors" in out


def test_unknown_model_is_rejected(synthetic_csv):
    with pytest.raises(SystemExit):
        main(["--data", synthetic_csv, "--models", "transformer"])


def test_figures_are_written(synthetic_csv, tmp_path, capsys):
    out_dir = tmp_path / "figs"
    assert (
        main(
            [
                "--data",
                synthetic_csv,
                "--json",
                "--models",
                "logistic",
                "--folds",
                "2",
                "--figures",
                str(out_dir),
            ]
        )
        == 0
    )
    capsys.readouterr()
    names = {p.name for p in out_dir.iterdir()}
    assert "rating_distribution.png" in names
    assert any(n.startswith("roc_") for n in names)
    assert any(n.startswith("calibration_") for n in names)


def test_version_is_exposed():
    assert __version__ == "0.1.0"
