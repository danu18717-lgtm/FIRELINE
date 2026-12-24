"""Production-browser coverage for the command workspace. Requires Playwright Chromium."""

import os
from pathlib import Path
import csv, io
from playwright.sync_api import sync_playwright, expect

root = Path(__file__).parent
out = root / "regional-evidence"
out.mkdir(exist_ok=True)
expect.set_options(timeout=60000)


def upload_data(variant):
    with (root / "organizer_dataset/core_reference/terrain.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    output = io.StringIO()
    for row in rows:
        row["initial_fire"] = int(variant == "partial" and row["cell_id"] == "C0975")
        if variant == "partial":
            row.pop("fuel_moisture")
        else:
            row["unrelated"] = "extra"
    writer = csv.DictWriter(output, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return dict(name=variant+".csv", mimeType="text/csv", buffer=output.getvalue().encode())


with sync_playwright() as p:
    browser = p.chromium.launch(args=["--enable-unsafe-swiftshader"])
    page = browser.new_page(
        viewport={"width": 1500, "height": 1050}, device_scale_factor=0.7
    )
    page.set_default_timeout(60000)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(os.getenv("FIRELINE_URL", "http://127.0.0.1:5173"))

    def button(name):
        return page.get_by_role("button", name=name, exact=True)

    def wait(label):
        expect(page.locator("output")).to_have_text(label)
        assert page.locator("[role=alert]").count() == 0

    def shot(name):
        page.wait_for_timeout(650)
        page.locator(".workspace").screenshot(path=out / ("sync-" + name + ".png"))

    def section(i):
        return page.locator(f'.intel-section[data-section="{i}"]')

    def tab(i):
        card = section(i)
        if not card.evaluate("e=>e.open"):
            card.locator(":scope > summary").click()
        print(card.locator(":scope > summary").inner_text(), flush=True)
        assert page.locator("#regions").evaluate("e=>e.scrollWidth<=e.clientWidth+1")

    def init():
        button("Initialize").click()
        wait("Simulation paused")

    def step():
        button("+10m").click()
        wait("Simulation paused")

    def strategy(name):
        page.locator('select:has(option[value="nearest_greedy"])').select_option(name)
        wait("Simulation paused")
        expect(
            page.locator('select:has(option[value="nearest_greedy"])')
        ).to_have_value(name)

    wait("Environment ready")
    dataset = page.get_by_label("Dataset", exact=True)
    expect(dataset).to_have_value("FIRELINE_Mountain_Test")
    dataset.select_option("organizer_dataset")
    wait("Environment ready")
    page.locator("#datasets select").nth(0).select_option("CAL01")
    wait("Attributes reviewed")
    page.locator("#datasets select").nth(1).select_option("30")
    wait("Attributes reviewed")
    button("Generate Environment").click()
    wait("Environment ready")
    init()
    labels = page.locator(".forest-unit:visible")
    expect(labels).to_have_count(16)
    assert labels.all_inner_texts() == [f"U{i}" for i in range(1,17)]
    expect(page.locator(".unit-map button")).to_have_count(16)
    labels.first.click()
    expect(page.locator(".focus-card")).to_contain_text("U1 ·")
    page.locator(".unit-map button").last.click()
    expect(page.locator(".focus-card")).to_contain_text("U16 ·")
    button("Return to all units").click()
    print("CAL01 checkpoint 30", page.locator(".brief").inner_text(),flush=True)
    assert all(section(i).evaluate("e=>e.open") for i in range(3))
    tab(0)
    expect(section(0).locator("article")).to_have_count(16)
    shot("active")
    tab(1)
    tab(2)
    for h in [10, 30, 60]:
        button(str(h) + " min").click()
        print("forecast", h, section(2).locator("article").count(), flush=True)
    edge = section(2).locator(".zone").first
    source, target = edge.inner_text().split(" → ")
    edge.click()
    terrain = page.locator(".terrain-3d-container")
    expect(terrain).to_have_attribute("data-highlight", source)
    expect(terrain).to_have_attribute("data-target", target)
    expect(terrain).to_have_attribute("data-connection", source+"-"+target)
    expect(page.locator(".focus-card")).to_contain_text(target)
    print("Selected edge", source, target,flush=True)
    expect(page.get_by_label("Map arrows")).to_be_checked()
    shot("network")
    page.get_by_label("Map arrows").uncheck()
    tab(3)
    first = section(3).locator("article").first
    before = first.inner_text()
    first.locator(".zone").click()
    expect(terrain).to_have_attribute("data-highlight",first.locator(".zone").inner_text())
    shot("ranking")
    step()
    assert first.inner_text() != before
    print("Updated ranking", first.inner_text()[:150], flush=True)
    tab(4)
    strategy("none")
    expect(section(4)).to_contain_text("recommendations only")
    print("No dispatch", section(4).inner_text()[:500], flush=True)
    shot("no-dispatch")
    step()
    strategy("improved_optimized")
    shot("allocated")
    step()
    button("Play").click()
    expect(page.locator(".metrics strong").first).not_to_have_text("30 min")
    button("Pause").click()
    wait("Simulation paused")
    button("Reset").click()
    wait("Simulation paused")
    expect(page.locator(".metrics strong").first).to_have_text("0 min")
    print("Step, play, pause, reset passed", flush=True)
    page.get_by_label("Dataset", exact=True).select_option(
        "Fireline_Training_Dataset_v2"
    )
    wait("Environment ready")
    expect(section(0).locator("article")).to_have_count(3)
    assert not terrain.get_attribute("data-highlight") and not section(2).locator("article").count()
    init()
    tab(1)
    assert section(1).locator("article").count() > 0
    shot("upcoming")
    tab(2)
    tab(3)
    tab(4)
    expect(section(4)).to_contain_text("Base position only")
    # Reproducible two-front CSV through the normal upload and prediction API.
    rows = ["row,col,elevation_m,fuel_density,moisture,wind_speed_ms,wind_from_deg,initial_fire"]
    for r in range(64):
        for c in range(64):
            rows.append(f"{r},{c},100,1,0,0,0,{int(r < 16 and c in (31,48))}")
    page.locator("input[type=file]").set_input_files(
        dict(name="two-fronts.csv", mimeType="text/csv", buffer="\n".join(rows).encode()))
    wait("Attributes reviewed")
    button("Generate Environment").click()
    wait("Environment ready")
    page.get_by_label("Prediction engine").select_option("physics_only")
    init()
    button("10 min").click()
    target_card = section(1).locator("article").filter(has=page.locator(".zone",has_text="U3"))
    expect(target_card).to_have_count(1)
    assert set(target_card.locator(".source").all_inner_texts()) == {"U2","U4"}
    expect(section(0).locator("article").filter(has=page.locator(".zone",has_text="U2"))).to_contain_text("U3")
    section(2).get_by_role("button",name="U2 → U3",exact=True).click()
    expect(terrain).to_have_attribute("data-highlight","U2")
    expect(terrain).to_have_attribute("data-target","U3")
    shot("two-fronts")
    step()
    expect(target_card).to_have_count(0)
    expect(section(0).locator(".zone",has_text="U3")).to_have_count(1)
    print("Two fronts synchronized, U3 now active",flush=True)
    for kind in ("partial", "zero"):
        page.locator("input[type=file]").set_input_files(upload_data(kind))
        wait("Attributes reviewed")
        button("Generate Environment").click()
        wait("Environment ready")
        init()
        tab(0)
        if kind == "partial":
            expect(page.locator("#regions .intel > .caution")).to_contain_text("fuel moisture")
            expect(section(0).locator("article")).to_have_count(1)
        else:
            expect(section(0)).to_contain_text(
                "No active fire detected in the current simulation state"
            )
            tab(2)
            expect(section(2).locator("article")).to_have_count(0)
            tab(0)
        shot(kind)
    page.set_viewport_size({"width": 390, "height": 844})
    tab(3)
    expect(page.locator(".unit-map button")).to_have_count(16)
    assert page.locator("main").evaluate("e=>e.scrollWidth<=innerWidth")
    shot("mobile")
    print("Browser runtime errors", errors, flush=True)
    assert not errors
    browser.close()
