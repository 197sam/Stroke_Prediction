import os

import flask.cli as fcli

from app import create_app

# Avoid colorama/click console handle errors on Windows terminals
os.environ.setdefault("NO_COLOR", "1")
os.environ.setdefault("CLICOLOR", "0")
os.environ.setdefault("FORCE_COLOR", "0")
fcli.show_server_banner = lambda *args, **kwargs: None

app = create_app()

if __name__ == "__main__":
    app.run(debug=True)
