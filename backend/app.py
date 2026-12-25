"""Start the PneumoNet API: `python backend/app.py`."""

from pneumonet import create_app
from pneumonet.config import Settings

if __name__ == "__main__":
    settings = Settings.from_env()
    create_app(settings).run(host="127.0.0.1", port=settings.port, debug=False)
