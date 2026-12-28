import pytest

from scripts.publish_model import PLACEHOLDER, collect_files


def test_collect_files_fills_repo_id(tmp_path):
    (tmp_path / "lgbm_model.txt").write_text("model")
    (tmp_path / "lgbm_model.json").write_text("{}")
    card = tmp_path / "model_card.md"
    card.write_text(f'REPO_ID = "{PLACEHOLDER}"', encoding="utf-8")

    files = collect_files("alice/lob", tmp_path, card)

    assert set(files) == {"lgbm_model.txt", "lgbm_model.json", "README.md"}
    assert files["README.md"] == b'REPO_ID = "alice/lob"'


def test_collect_files_reports_missing_model(tmp_path):
    with pytest.raises(FileNotFoundError):
        collect_files("alice/lob", tmp_path, tmp_path / "model_card.md")
