import pytest
import types
import tempfile
import shutil
import os
from pathlib import Path
from agent import CodingAgent

# Python



@pytest.fixture
def agent():
    return CodingAgent()

def test_agent_initialization(agent):
    assert isinstance(agent.projects_dir, Path)
    assert isinstance(agent.test_configs, dict)
    assert "flask-easy" in agent.test_configs

def test_get_requirements(tmp_path):
    req_file = tmp_path / "requirements.txt"
    req_file.write_text("flask\npytest\n")
    agent = CodingAgent()
    result = agent._get_requirements(tmp_path)
    assert "flask" in result
    assert "pytest" in result

def test_clean_generated_code(agent):
    code = "```python\nprint('hi')\n```"
    cleaned = agent._clean_generated_code(code)
    assert "print('hi')" in cleaned
    assert "```" not in cleaned

def test_ensure_import(agent):
    src = "def foo():\n    pass"
    import_line = "import os"
    result = agent._ensure_import(src, import_line)
    assert "import os" in result

def test_replace_func_body(agent):
    src = "def foo():\n    return 1\n"
    new_body = ["return 2"]
    result = agent._replace_func_body(src, "foo", new_body)
    assert "return 2" in result
    assert "def foo()" in result

def test_fix_collapsed_defs(agent):
    src = "return True    def bar():\n    pass"
    fixed = agent._fix_collapsed_defs(src)
    assert "def bar()" in fixed
    assert "\n\n" in fixed

def test_fix_unmatched_parentheses(agent):
    src = "x = 1))\ny = 2)"
    fixed = agent._fix_unmatched_parentheses(src)
    assert fixed.count(")") < src.count(")")

def test_auto_fix_syntax_errors(tmp_path, agent, monkeypatch):
    # Create a file with collapsed defs
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    file_path = app_dir / "foo.py"
    file_path.write_text("return True    def bar():\n    pass")
    # Simulate error output referencing the file
    results = {
        "errors": f'File "{str(file_path)}", line 1\nSyntaxError',
        "output": ""
    }
    changed = agent._auto_fix_syntax_errors(results, project_name="dummy")
    assert changed
    assert "def bar()" in file_path.read_text()

def test_run_tests_success(agent, monkeypatch):
    class DummyResult:
        returncode = 0
        stdout = "ok"
        stderr = ""
    monkeypatch.setattr("subprocess.run", lambda *a, **kw: DummyResult())
    result = agent.run_tests("flask-easy")
    assert result["success"]
    assert "ok" in result["output"]

def test_run_tests_timeout(agent, monkeypatch):
    class DummyTimeout(Exception):
        stdout = "timeout"
        stderr = "err"
    def raise_timeout(*a, **kw):
        raise subprocess.TimeoutExpired(cmd="pytest", timeout=30, output="timeout", stderr="err")
    monkeypatch.setattr("subprocess.run", raise_timeout)
    result = agent.run_tests("flask-easy")
    assert not result["success"]
    assert "timed out" in result["errors"]

def test_analyze_project(tmp_path, agent):
    # Setup dummy project structure
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    (app_dir / "__init__.py").write_text("# init")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_dummy.py").write_text("# test")
    (tmp_path / "config.py").write_text("# config")
    (tmp_path / "manage.py").write_text("# manage")
    result = agent.analyze_project(str(tmp_path.name))
    assert "structure" in result
    assert "app_files" in result["structure"]
    assert "test_files" in result["structure"]

def test_get_preserved_contents(tmp_path, agent):
    # Setup preserved files
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    preserved = "models.py"
    file_path = app_dir / preserved
    file_path.write_text("class Model: pass")
    agent.projects_dir = tmp_path
    agent.preserved_files = {"dummy": [f"app/{preserved}"]}
    out = agent._get_preserved_contents("dummy")
    assert f"app/{preserved}" in out
    assert "class Model" in out[f"app/{preserved}"]

def test_enforce_contracts_on_str(agent):
    # Remove LogRecord and ValidationError
    content = "from app.models import LogRecord\nfrom pydantic import ValidationError\ndef foo(): pass"
    updated = agent._enforce_contracts_on_str("flask-hard", "app/views.py", content)
    assert "LogRecord" not in updated
    assert "ValidationError" not in updated

def test_parse_test_results(agent):
    results = {"errors": "ImportError from app.models LogRecord", "output": ""}
    issues = agent._parse_test_results("flask-hard", results)
    assert "flask_hard_remove_logrecord_import" in issues

def test_apply_issue_fix(agent, tmp_path):
    # Setup file to fix
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    vp = app_dir / "views.py"
    vp.write_text("from app.models import LogRecord\ndef foo(): pass")
    agent.projects_dir = tmp_path
    changed = agent._apply_issue_fix("flask-hard", "flask_hard_remove_logrecord_import")
    assert changed
    assert "LogRecord" not in vp.read_text()