"""Exercise the real UI, worker pipeline and downloaded files in isolated Chromium."""
import csv
import json
import os
from pathlib import Path
import shutil
from playwright.sync_api import sync_playwright

from tests.live import live
from tests.test_api import check_zip


def run(browser, width):
    context = browser.new_context(viewport={"width": width, "height": 1050}, accept_downloads=True)
    page = context.new_page()
    page.set_default_timeout(10000)
    errors = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    page.route("**/*", lambda route: route.continue_() if route.request.url.startswith(server.url + "/")
               else route.abort())
    page.goto(server.url)
    page.locator("#start").wait_for()
    page.click("#new")
    page.fill("input[name=epochs]", "49")
    page.click("#submit")
    assert page.locator("input:invalid").count() == 1
    page.fill("input[name=epochs]", "400")
    page.click("#submit")
    page.locator(".metrics").wait_for()
    assert "97.78%" in page.inner_text(".metrics")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    if target := os.getenv("CAPTURES"):
        page.screenshot(path=str(Path(target) / f"run-{width}.png"), full_page=True)
    with page.expect_download() as d:
        page.get_by_text("Run ZIP", exact=False).click()
    run = check_zip(d.value.path().read_bytes())
    assert run["spec"]["epochs"] == 400
    with page.expect_download() as d:
        page.locator("a.hash").first.click()
    assert "train" in json.loads(d.value.path().read_bytes())
    page.click("#repeat")
    assert page.input_value("input[name=seed]") == "42"
    page.fill("input[name=epochs]", "4000")
    page.click("#submit")
    page.locator(".branch .running").wait_for()
    page.click("#cancel")
    page.locator(".runheading .cancelled").wait_for()
    page.reload()
    page.locator(".runheading .cancelled").wait_for()
    page.select_option("#filter", label="Done")
    page.locator(".metrics").wait_for()
    assert page.locator("#history button").count() == 1
    with page.expect_download() as d:
        page.get_by_text("Export CSV", exact=False).click()
    with d.value.path().open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3 and rows[0]["state"] == "cancelled"
    assert float(rows[-1]["accuracy"]) == run["metrics"]["softmax"]["accuracy"]
    assert not errors, errors
    context.close()
    print(f"{width}px: validation, training, comparison, rerun, cancellation, reload, filter, ZIP/JSON/CSV passed")


if __name__ == "__main__":
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=shutil.which("chromium"), headless=True)
        for width in (1280, 390):
            with live() as server:
                run(browser, width)
        browser.close()
