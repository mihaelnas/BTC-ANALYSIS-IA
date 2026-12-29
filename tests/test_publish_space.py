from scripts.publish_space import collect_files


def test_space_files_exist():
    files = collect_files()

    assert {"app.py", "requirements.txt", "README.md", "src/deployment/app.py"} <= set(files)
    assert all(path.exists() for path in files.values())
