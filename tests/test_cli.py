"""The serve command picks up the port a host sets in $PORT."""

import uvicorn
from typer.testing import CliRunner

from fineprint.cli import app


def test_serve_uses_port_from_environment(monkeypatch):
    seen = {}
    monkeypatch.setattr(uvicorn, "run", lambda _app, host, port: seen.update(host=host, port=port))
    result = CliRunner().invoke(app, ["serve", "--host", "0.0.0.0"], env={"PORT": "10000"})
    assert result.exit_code == 0, result.output
    assert seen == {"host": "0.0.0.0", "port": 10000}
