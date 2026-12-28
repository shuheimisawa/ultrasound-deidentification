"""The app: de-identification in the browser.

All data stay on this computer. The command `ultrasound-deidentification` opens the front page.
"""

from __future__ import annotations

from functools import partial

from ultrasound_deidentification import find_area, graphics
from ultrasound_deidentification.app.server import Page, Server

__all__ = ["Page", "Server", "run"]


def run(page: Page, open_browser: bool = True, port: int = 0) -> None:
    """Show a page in the browser until Ctrl+C is pressed in the terminal."""
    find_area.warm_up()
    with Server(page, port) as server:
        # The address is printed in any case: some systems report an open browser although none appears
        opened = open_browser and server.open_browser()
        first = "The app is open in your browser. If not, open" if opened else "Open"
        print(
            f"{first} this address on this computer:\n{server.url}\n"
            "Leave this window open, and press Ctrl+C here to end the app.",
            flush=True,
        )
        if advice := graphics.advice():
            print(advice, flush=True)
        graphics.tell(partial(print, flush=True))
        try:
            server.wait()
        except KeyboardInterrupt:
            print("\nThe app has ended. Everything you saved is there when you start it again.")
