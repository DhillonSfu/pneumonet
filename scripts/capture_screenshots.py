"""Capture README screenshots from the running app.

Start the API and the Vite dev server first, then:
    pip install playwright && playwright install chromium
    python scripts/capture_screenshots.py
"""

import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright

OUTPUT = Path(__file__).resolve().parents[1] / "assets" / "screenshots"


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport={"width": 1200, "height": 860}, device_scale_factor=2)
        page.goto("http://localhost:5173/")
        page.get_by_text("Weights not installed").or_(page.get_by_text("Ready")).first.wait_for()
        page.screenshot(path=OUTPUT / "home.png")
        page.locator("#results").screenshot(path=OUTPUT / "results.png")

        # A text file with a .png name: the app must refuse it.
        with tempfile.TemporaryDirectory() as folder:
            fake = Path(folder) / "not-an-image.png"
            fake.write_text("This is a text file.")
            page.set_input_files("#file", fake)
            page.locator("#message").wait_for()
            page.locator("#analyze").screenshot(path=OUTPUT / "validation.png")

        page.set_viewport_size({"width": 390, "height": 844})
        page.reload()
        page.locator(".metrics").wait_for()
        page.screenshot(path=OUTPUT / "mobile.png")
        browser.close()


if __name__ == "__main__":
    main()
