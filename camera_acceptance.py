"""Capture each preset and a selected region in the live organizer environment."""
import os
from pathlib import Path
from playwright.sync_api import sync_playwright, expect

folder = Path(__file__).parent / "regional-evidence"
folder.mkdir(exist_ok=True)
with sync_playwright() as p:
    browser = p.chromium.launch(args=["--enable-unsafe-swiftshader"])
    page = browser.new_page(viewport={"width": 1360, "height": 920})
    page.set_default_timeout(60000)
    page.goto(os.getenv("FIRELINE_URL", "http://127.0.0.1:5198"))
    expect(page.locator("output")).to_have_text("Environment ready", timeout=60000)
    page.get_by_role("button", name="Initialize", exact=True).click()
    expect(page.locator("output")).to_have_text("Simulation paused", timeout=60000)
    frames = set()
    for preset in ("drone", "ground", "fire", "topdown", "overview", "region"):
        if preset == "region":
            page.locator("#regions article .zone").first.click()
        else:
            page.get_by_label("Camera").select_option(preset)
        page.wait_for_timeout(850)
        capture = page.locator("canvas").first.screenshot(path=folder / (preset+"-view.png"))
        frames.add(capture)
        print(preset, len(capture), flush=True)
    assert len(frames) == 6
    browser.close()
