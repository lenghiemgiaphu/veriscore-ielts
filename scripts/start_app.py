"""Start the learning app on this computer and open it in the browser. Stop it with Ctrl+C."""

from __future__ import annotations

import argparse
import webbrowser

import uvicorn


class _Server(uvicorn.Server):
    """Opens the page only once the server accepts connections."""

    async def startup(self, sockets: list | None = None) -> None:
        await super().startup(sockets)
        if self.started:
            url = f"http://{self.config.host}:{self.config.port}"
            print(f"VeriScore: {url} (Ctrl+C to stop)", flush=True)
            webbrowser.open(url)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    port = parser.parse_args().port
    config = uvicorn.Config(
        "veriscore.api.app:create_app", factory=True, host="127.0.0.1", port=port,
        log_level="warning",
    )
    _Server(config).run()


if __name__ == "__main__":
    main()
