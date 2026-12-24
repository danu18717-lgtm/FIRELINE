"""Run against a local production preview with Playwright Chromium."""

from pathlib import Path
import io, zipfile, os
from playwright.sync_api import sync_playwright, expect

root = Path(__file__).parent
evidence = root / "regional-evidence"
evidence.mkdir(exist_ok=True)
expect.set_options(timeout=120000)


def variant(kind):
    import pandas as pd

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for j, name in enumerate(
            [
                "core_reference/terrain",
                "thermal_packets",
                "weather_packets",
                "checkpoints",
                "core_reference/resources",
            ]
        ):
            frame = pd.read_csv(root / "organizer_dataset" / (name + ".csv"))
            if "scenario_id" in frame:
                frame = frame[frame.scenario_id == "CAL01"]
            if not j:
                if kind == "extra":
                    frame["unrelated"] = 123
                if kind == "partial":
                    frame = frame.drop(columns="fuel_moisture")
                if kind == "terrain":
                    frame = frame[["cell_id", "elevation", "elevation_unit"]].copy()
                    frame["elevation"] = frame.cell_id.str[1:].astype(int) % 64
                    frame["elevation_unit"] = "m"
            z.writestr(f"nested/{j}.csv", frame.to_csv(index=False))
            if kind == "terrain":
                break
    return dict(name=kind + ".zip", mimeType="application/zip", buffer=buf.getvalue())


with sync_playwright() as p:
    browser = p.chromium.launch(args=["--enable-unsafe-swiftshader"])
    page = browser.new_page(
        device_scale_factor=0.75, viewport={"width": 1360, "height": 920}
    )
    page.set_default_timeout(120000)
    page.on("pageerror", lambda e: print("Browser error", e, flush=True))
    page.on(
        "response",
        lambda r: print(r.status, r.url, flush=True) if r.status >= 400 else None,
    )
    page.add_init_script(
        """window.statuses = [];new MutationObserver(()=>{const v=document.querySelector('output')?.textContent;if(v&&v!==window.statuses.at(-1))window.statuses.push(v)}).observe(document,{subtree:true,childList:true,characterData:true})"""
    )
    page.goto(os.getenv("FIRELINE_URL", "http://127.0.0.1:5198"))

    def button(label):
        return page.get_by_role("button", name=label, exact=True)

    status = page.locator("output")

    def wait(text):
        page.wait_for_function(
            "text=>document.querySelector('[role=alert]') || document.querySelector('output')?.textContent===text",
            arg=text,
        )
        if page.locator("[role=alert]").count():
            raise RuntimeError(page.locator("[role=alert]").first.inner_text())

    def log(case):
        print(
            case,
            status.inner_text(),
            page.locator(".attributes > summary").inner_text(),
            page.locator(".metrics").all_inner_texts(),
            flush=True,
        )

    wait("Environment ready")
    dataset = page.get_by_label("Dataset", exact=True)
    expect(dataset).to_have_value("FIRELINE_Mountain_Test")
    dataset.select_option("organizer_dataset")
    wait("Environment ready")
    expect(page.locator("canvas").first).to_be_visible()
    log("A")
    if not os.getenv("DATASETS_ONLY"):
        button("Initialize").click()
        wait("Simulation paused")
        expect(page.locator("#regions [data-section='0'] article")).to_have_count(16)
        expect(page.locator("main>section:last-child tbody tr")).to_have_count(6)
        page.locator("#regions article .zone").first.click()
        expect(page.locator("#regions article.chosen")).to_have_count(1)
        print(
            "J",
            page.locator("#regions article.chosen").inner_text(),
            page.locator("main>section:last-child tbody tr").first.inner_text(),
            flush=True,
        )
        button("Fit Terrain").click()
        for i in range(1, 4):
            button("+10m").click()
            wait("Simulation paused")
            expect(page.locator(".metrics strong").first).to_have_text(f"{i * 10} min")
            log("G")
        print(
            "J after",
            page.locator("main>section:last-child tbody tr").first.inner_text(),
            flush=True,
        )
        page.screenshot(path=evidence / "command.png", full_page=True)
        button("Play").click()
        expect(page.locator(".metrics strong").first).not_to_have_text("30 min")
        button("Pause").click()
        wait("Simulation paused")
        log("H paused")
        button("Reset").click()
        wait("Simulation paused")
        expect(page.locator(".metrics strong").first).to_have_text("0 min")
        log("H reset")
        for mode in ["physics_only", "adaptive_ml"]:
            page.get_by_label("Prediction engine").select_option(mode)
            button("Initialize").click()
            wait("Simulation paused")
            button("+10m").click()
            wait("Simulation paused")
            log("I")
        canvas = page.locator("canvas").first
        canvas.scroll_into_view_if_needed()
        box = canvas.bounding_box()
        x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
        page.mouse.move(x, y)

        def capture(name):
            page.wait_for_timeout(650)
            image = canvas.screenshot(path=evidence / (name + ".png"), timeout=45000)
            print("Camera", name, len(image), flush=True)
            return image

        frames = [capture("overview")]
        page.mouse.wheel(0, -180)
        frames.append(capture("zoom"))
        page.keyboard.down("Shift")
        page.mouse.wheel(0, 130)
        page.keyboard.up("Shift")
        frames.append(capture("tilt"))
        for b in ["left", "right"]:
            page.mouse.down(button=b)
            page.mouse.move(x + 65, y + 35, steps=6)
            page.mouse.up(button=b)
            page.mouse.move(x, y)
            frames.append(capture(b))
        page.get_by_label("Camera").select_option("topdown")
        frames.append(capture("topdown"))
        page.get_by_label("Elevation").press("End")
        page.wait_for_timeout(900)
        canvas.screenshot(path=evidence / "camera.png", timeout=30000)
        button("Fit Terrain").click()
        frames.append(capture("fit"))
        print("K unique frames", len(set(frames)), flush=True)
        page.locator("select").nth(1).select_option("CAL01")
        wait("Attributes reviewed")
        page.locator("select").nth(2).select_option("30")
        wait("Attributes reviewed")
        button("Generate Environment").click()
        wait("Environment ready")
        log("CAL01 checkpoint 30")
        page.locator('select:has(option[value="nearest_greedy"])').select_option("none")
        button("Initialize").click()
        wait("Simulation paused")
        button("+10m").click()
        wait("Simulation paused")
        log("No dispatch")
        page.locator('select:has(option[value="nearest_greedy"])').select_option("nearest_greedy")
    for source in ["Fireline_Training_Dataset_v2", "organizer_dataset"]:
        page.locator("select").first.select_option(source)
        wait("Environment ready")
        log("E/F")
        page.wait_for_timeout(900)
        page.screenshot(path=evidence / (source + ".png"), full_page=True)
        button("Initialize").click()
        wait("Simulation paused")
        button("+10m").click()
        wait("Simulation paused")
        log("E/F step")
    for kind in ["extra", "partial", "terrain"]:
        page.locator("input[type=file]").set_input_files(variant(kind))
        wait("Attributes reviewed")
        print(kind, page.locator("details.attributes").inner_text(), flush=True)
        button("Generate Environment").click()
        wait("Environment ready")
        if kind == "terrain":
            expect(button("Initialize")).to_be_disabled()
            page.wait_for_timeout(1200)
            page.screenshot(path=evidence / "terrain.png", full_page=True)
        else:
            button("Initialize").click()
            wait("Simulation paused")
            button("+10m").click()
            wait("Simulation paused")
        log(kind)
    page.route(
        "**/command/*", lambda route: route.fulfill(json={"unexpected": True}), times=1
    )
    button("Generate Environment").click()
    expect(page.locator("[role=alert]")).to_be_visible()
    print("L", page.locator("[role=alert]").inner_text(), flush=True)
    button("Retry").click()
    wait("Environment ready")
    print("L recovered", flush=True)
    page.locator("select").first.select_option("organizer_dataset")
    wait("Environment ready")

    def render_fault(route):
        response = route.fetch()
        data = response.json()
        data["regions"][0]["vulnerability_score"] = "invalid"
        route.fulfill(response=response, json=data)

    page.route("**/command/*", render_fault, times=1)
    button("Initialize").click()
    expect(button("Retry section")).to_be_visible()
    expect(page.locator("canvas").first).to_be_visible()
    button("+10m").click()
    expect(page.locator(".metrics strong").first).to_have_text("10 min")
    button("Retry section").click()
    expect(page.locator("#regions [data-section='3'] article")).to_have_count(16)
    print("L section isolated and restored", flush=True)
    print("M", page.evaluate("window.statuses"), flush=True)
    browser.close()
