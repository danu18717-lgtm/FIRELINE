"""Offline command acceptance. Launch the packaged backend first."""
from pathlib import Path
from urllib.parse import urlparse
from playwright.sync_api import sync_playwright, expect

expect.set_options(timeout=90000)
out = Path(__file__).parent / "mission-evidence"
out.mkdir(exist_ok=True)
with sync_playwright() as pw:
    browser = pw.chromium.launch(args=["--enable-unsafe-swiftshader"])
    page = browser.new_page(viewport={"width":1440,"height":960})
    page.set_default_timeout(90000)
    external, errors = [], []
    page.on("pageerror", lambda e: errors.append(str(e)))
    def local(route):
        if urlparse(route.request.url).hostname == "127.0.0.1":
            route.continue_()
        else:
            external.append(route.request.url)
            route.abort()
    page.route("**/*", local)
    page.goto("http://127.0.0.1:8000/")
    def wait(label):
        print("Checking",label,flush=True)
        expect(page.locator("output")).to_have_text(label)
        expect(page.locator("[role=alert]")).to_have_count(0)
    def click(label):
        page.get_by_role("button", name=label, exact=True).click()
    wait("Environment ready")
    expect(page.get_by_label("Dataset",exact=True)).to_have_value("FIRELINE_Mountain_Test")
    click("Initialize")
    wait("Simulation paused")
    page.get_by_label("Forest layer").select_option("propagation")
    page.get_by_label("Containment",exact=True).select_option("frontline")
    wait("Simulation paused")
    click("+10m")
    wait("Simulation paused")
    expect(page.locator(".weather-strip")).to_contain_text("Held")
    print("Frontline, held weather and spread layer passed",flush=True)
    page.locator(".evidence summary").first.click()
    page.get_by_label("Duration",exact=True).select_option("3")
    click("Run comparison")
    expect(page.locator(".evidence tbody").first.locator("tr")).to_have_count(5)
    expect(page.locator(".metrics strong").first).to_have_text("10 min")
    with page.expect_download() as download:
        page.get_by_text("Download CSV").click()
    assert len(download.value.path().read_text().splitlines()) == 21
    click("Show difference from No dispatch")
    expect(page.locator(".evidence-heading")).to_contain_text("Mean hectares saved")
    click("Show affected area")
    page.locator(".evidence").screenshot(path=out/"comparison.png")
    print("Five strategies, CSV and live session isolation passed",flush=True)
    page.locator(".evidence summary").last.click()
    expect(page.locator(".evidence tbody").last).to_contain_text("0.8455")
    page.get_by_label("Dataset",exact=True).select_option("Fireline_Training_Dataset_v2")
    wait("Environment ready")
    click("Initialize")
    wait("Simulation paused")
    page.get_by_label("Forest layer").select_option("ignition")
    expect(page.locator(".workspace")).to_contain_text("Peak model score")
    print("Scenario weather, model validation and separate ignition layer passed",flush=True)
    rows = ["row,col,elevation_m,fuel_density,moisture"] + [f"{i//64},{i%64},100,.8,.25" for i in range(4096)]
    page.locator("input[type=file]").set_input_files(dict(name="terrain.csv",mimeType="text/csv",buffer="\n".join(rows).encode()))
    wait("Attributes reviewed")
    click("Generate Environment")
    wait("Environment ready")
    click("Place ignition")
    page.locator("canvas").first.click()
    wait("Environment ready")
    expect(page.locator(".unit-guide")).to_contain_text("Manual simulation start")
    click("Initialize")
    wait("Simulation paused")
    expect(page.locator(".metrics strong").nth(1)).to_have_text("1 cell")
    print("Manual terrain ignition and adaptive launch passed",flush=True)
    print("External requests",external,"browser exceptions",errors)
    assert not external and not errors
    browser.close()
