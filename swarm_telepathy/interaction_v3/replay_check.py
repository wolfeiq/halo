"""Exercise every offline replay and encode one stale-evidence pair per engine."""

import json
import os
import subprocess
import sys

import imageio_ffmpeg
from playwright.sync_api import sync_playwright

from .common import RESULT, save


def run(engine):
    summary = json.loads((RESULT / (engine + "-summary.json")).read_bytes())
    # Prefer the stale case where an early check rescued the dock control.
    stale = [p for p in summary["pairs"] if p["kind"] == "stale"]
    selected = max(
        stale,
        key=lambda p: (
            p["arms"]["selected"]["delivered"] - p["arms"]["control"]["delivered"],
            p["arms"]["control"]["terminal"] - p["arms"]["selected"]["terminal"],
        ),
    )
    video = RESULT / "replays" / (engine + "-stale.mp4")
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=os.environ.get(
                "CHROME_EXECUTABLE", "C:/Program Files/Google/Chrome/Application/chrome.exe"
            ),
            headless=True,
            args=["--disable-gpu", "--disable-background-networking"],
        )
        for pair in summary["pairs"]:
            page = browser.new_page(viewport={"width": 1200, "height": 920}, device_scale_factor=1)
            errors = []
            page.on("pageerror", errors.append)
            page.goto((RESULT / pair["replay"]).as_uri())
            assert page.locator("canvas").count() == 2

            def images(current_page=page):
                if engine == "isaac":
                    current_page.wait_for_function("[...document.images].every(i=>i.complete&&i.naturalWidth===256)")

            for i, arm in enumerate(("control", "selected")):
                page.locator("#end").click()
                images()
                succ = page.locator(".ev b").nth(i).inner_text().startswith("Delivery verified")
                assert succ == pair["arms"][arm]["delivered"]
            page.locator("#reject").click()
            page.locator("#fork").click()
            page.locator("#points").uncheck()
            page.locator("#points").check()
            page.locator("#view").click()
            if pair["case"] == selected["case"]:
                height = round(page.locator("main").bounding_box()["height"] + 8)
                page.set_viewport_size({"width": 1200, "height": height + height % 2})
                dl = pair["arms"]["control"]["deadline"]
                command = [
                    imageio_ffmpeg.get_ffmpeg_exe(),
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-f",
                    "image2pipe",
                    "-vcodec",
                    "mjpeg",
                    "-r",
                    "12",
                    "-i",
                    "pipe:0",
                    "-c:v",
                    "libx264",
                    "-threads",
                    "2",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "23",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(video),
                ]
                with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
                    for tick in [
                        *range(0, 48, 6),
                        48,
                        49,
                        50,
                        *([51] * 8),
                        *range(56, dl, max(4, dl // 90)),
                        *([dl] * 12),
                    ]:
                        page.evaluate("t=>seek(t)", tick)
                        images()
                        encoder.stdin.write(page.screenshot(type="jpeg", quality=81))
                    encoder.stdin.close()
                    assert encoder.wait(timeout=45) == 0
            assert not errors, errors
            page.close()
        browser.close()
    save(
        engine + "-playback.json",
        {
            "replays": 6,
            "arms": 12,
            "verified": True,
            "video": video.relative_to(RESULT).as_posix(),
            "layout": selected["case"],
        },
    )
    print(engine, "six replay pairs and one MP4 verified", flush=True)  # noqa: T201


if __name__ == "__main__":
    run(sys.argv[1])
