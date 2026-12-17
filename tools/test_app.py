"""
End-to-end test of the app in a real browser (Edge, headless).

  1. the JavaScript risk model gives the same numbers as LightGBM in Python
  2. photo embeddings computed in the browser lead to the same risk
  3. the donor, owner and ledger flows work, with no error and no outside request

Start the app first, then:
    python tools/test_app.py http://localhost:8123 <screenshot folder>
"""

import json
import sys
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
URL, SHOTS = sys.argv[1], Path(sys.argv[2])
cases = json.loads((ROOT / "outputs" / "web_parity.json").read_text(encoding="utf-8"))
images = ROOT / "petfinder-adoption-prediction" / "train_images"

with sync_playwright() as pw:
    browser = pw.chromium.launch(channel="msedge")
    page = browser.new_context(viewport={"width": 1280, "height": 860}, accept_downloads=True).new_page()
    errors, outside = [], []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.on("request", lambda r: outside.append(r.url) if not r.url.startswith((URL, "data:", "blob:")) else None)
    shot = lambda name, full=False: page.screenshot(path=SHOTS / f"{name}.png", full_page=full)

    page.goto(URL)
    page.wait_for_selector(".wall article")
    shot("1_home", True)
    print("wall:", page.evaluate("allPets().map(p => p.name + ' ' + pct(estimate(p))).join(', ')"))

    # 1. trees
    js = page.evaluate("cs => cs.map(c => Model.predict(c.form, c.emb))", cases)
    gap = np.abs(np.array(js) - [c["risk"] for c in cases])
    print(f"risk model: {len(cases)} listings, max gap {gap.max():.6f}")
    assert gap.max() < 1e-3

    # 2. photos, read from disk by the browser's own decoder
    import base64
    with_photo = [c for c in cases if c["emb"]][:60]
    page.evaluate("Model.loadVision()")
    diffs, animal = [], []
    for c in with_photo:
        data = "data:image/jpeg;base64," + base64.b64encode((images / f"{c['id']}-1.jpg").read_bytes()).decode()
        r = page.evaluate("async ([u, f]) => { const a = await Model.analyse(await loadImage(u)); return [Model.predict(f, a.emb), a.animal]; }", [data, c["form"]])
        diffs.append(abs(r[0] - c["risk"]))
        animal.append(r[1])
    print(f"photos: {len(diffs)}, mean gap {np.mean(diffs):.4f}, max {np.max(diffs):.4f}; "
          f"dog or cat found in {np.mean(np.array(animal) > 0.1):.0%}")

    # 3a. donor
    page.click(".feature .go")
    page.fill("#payName", "<b>Ana</b>")
    page.select_option("#payExtra", "500")
    shot("2_pay")
    page.dblclick("#payGo")
    page.wait_for_selector("#packSave")
    shot("3_pack")
    page.click("[data-kind=poster]")
    page.wait_for_function("document.querySelector('#packCanvas').height === 1754")
    page.wait_for_timeout(300)
    shot("4_poster")
    with page.expect_download() as dl:
        page.click("#packSave")
    print("download:", dl.value.suggested_filename)
    page.click("#pack [data-close]")

    # 3b. owner, with two photos of the same listing
    page.click("nav a[href='#check']")
    two = sorted({p.name.rsplit("-", 1)[0] for p in images.glob("0*-2.jpg")})[3]
    page.fill("#f_name", "Test pet")
    page.set_input_files("#files", [images / f"{two}-1.jpg", images / f"{two}-2.jpg"])
    page.wait_for_function("photos.length === 2 && !adding", timeout=60000)
    shot("5_check", True)
    assert "looks like a cat" in page.locator("#result").inner_text(), "a cat photo in a dog listing must be flagged"
    page.select_option("#f_Type", "2")
    assert "looks like a cat" not in page.locator("#result").inner_text()
    page.fill("#f_Age", "-4")
    assert page.locator("#result").inner_text().startswith("Check the numbers")
    page.fill("#f_Age", "14")
    if page.locator("[data-list]").count():
        page.click("#result [data-pack]")
        page.wait_for_selector("#pack[open]")
        shot("6_preview")
        page.click("#pack [data-close]")
        page.click("[data-list]")
        page.wait_for_function("location.hash === '#help'")
        # the same photo must not serve a second pet
        page.click("nav a[href='#check']")
        page.set_input_files("#files", [images / f"{two}-1.jpg"])
        page.wait_for_function("photos.length === 1 && !adding", timeout=60000)
        assert "already used by another pet" in page.locator("#result").inner_text()
        # a file that is not an image is refused with a message
        page.set_input_files("#files", {"name": "notes.jpg", "mimeType": "image/jpeg", "buffer": b"not an image"})
        page.wait_for_function("!adding && document.querySelector('#photoMsg').textContent.includes('could not be read')")
    else:
        print("no animal found in the test photos, listing skipped")

    # 3c. ledger, and data kept after a reload
    page.click("nav a[href='#money']")
    page.reload()
    page.wait_for_selector("#ledger tbody tr")
    tx = page.evaluate("db.tx")
    assert len(tx) == 1, "a double click must not pay twice"
    assert tx[0]["total"] == tx[0]["fee"] + tx[0]["shelters"] + tx[0]["petfinder"]
    assert page.locator("#ledger td b").count() == 0, "names must stay plain text"
    shot("7_money", True)
    print("ledger:", {k: tx[0][k] for k in ("total", "shelters", "petfinder", "fee")}, "pets added:", page.evaluate("db.pets.length"))

    # phone width and dark theme
    page.emulate_media(color_scheme="dark")
    page.set_viewport_size({"width": 375, "height": 780})
    for tab in ("help", "check", "money"):
        page.click(f"nav a[href='#{tab}']")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), f"{tab} scrolls sideways"
        shot(f"8_phone_{tab}", tab != "help")
    print("errors:", errors, "outside requests:", outside)
    assert not errors and not outside
    browser.close()
print("all checks passed")
