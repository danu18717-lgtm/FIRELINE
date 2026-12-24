"""Browser check for the unmodified archive and controlled elevation and vegetation changes."""
from pathlib import Path
from playwright.sync_api import sync_playwright, expect
import os

root = Path(__file__).parent
evidence = root / "evidence"
evidence.mkdir(exist_ok=True)
expect.set_options(timeout=60000)
with sync_playwright() as p:
    browser = p.chromium.launch(args=["--enable-unsafe-swiftshader"])
    page = browser.new_page(viewport={"width": 1400, "height": 960})
    page.set_default_timeout(60000)
    page.goto(os.getenv("FIRELINE_URL","http://127.0.0.1:5198"))
    status = page.locator("output")
    expect(status).to_have_text("Environment ready")
    def button(name):
        return page.get_by_role("button", name=name, exact=True)
    def upload(file):
        page.locator("input[type=file]").set_input_files(file)
        expect(status).to_have_text("Attributes reviewed")
        button("Generate Environment").click()
        expect(status).to_have_text("Environment ready")
        print(page.locator("summary").inner_text(),flush=True)
    upload(root/"organizer_dataset.zip")
    page.locator("select").nth(1).select_option("CAL01")
    expect(status).to_have_text("Attributes reviewed")
    button("Generate Environment").click()
    expect(status).to_have_text("Environment ready")
    button("Initialize").click()
    expect(status).to_have_text("Simulation paused")
    for strategy in ["nearest_greedy","priority_greedy","improved_optimized"]:
        page.get_by_label("Containment").select_option(strategy)
        button("+10m").click()
        expect(status).to_have_text("Simulation paused")
        print(strategy,page.locator(".metrics").inner_text().replace("\n"," "),flush=True)
    for name in ["flat","ridge","trees"]:
        rows = ["row,col,elevation_m,vegetation_density"]
        for r in range(64):
            for c in range(64):
                h = 0 if name=="flat" else max(0, 300-abs(c-32)*20)
                rows.append(f"{r},{c},{h},{0.95 if name=='trees' else 0}")
        upload(dict(name=name+".csv",mimeType="text/csv",buffer="\n".join(rows).encode()))
        locator=page.locator("canvas").first
        expect(locator).to_be_visible()
        page.wait_for_timeout(1300)
        locator.screenshot(path=evidence/(name+".png"))
    page.set_viewport_size({"width":390,"height":844})
    print("Mobile width",page.evaluate("[innerWidth,document.querySelector('main').scrollWidth]"))
    page.screenshot(path=evidence/"mobile.png",full_page=True)
    browser.close()
