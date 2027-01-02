"""Makes the pictures for Google Play from the screenshots in raw/: python3 play/graphics/store_gen.py
Needs Google Chrome and Pillow. Colours and lettering are the app's own."""
import base64
import pathlib
import subprocess
import tempfile

from PIL import Image

HERE = pathlib.Path(__file__).parent
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
FONT = HERE.parent.parent / "app/src/main/res/font/rubik.ttf"
BLUE, PAGE, INK, NIGHT, YELLOW = "#2F3BE0", "#FAFAFD", "#191A24", "#111218", "#F4DB6A"
SHOTS = [
    ("speak", "Follow every word as it is spoken", PAGE, INK),
    ("voices", "Three engines, dozens of voices", PAGE, INK),
    ("save", "Save the audio, with captions", PAGE, INK),
    ("dark", "Listen to your books, chapter by chapter", NIGHT, YELLOW),
    ("own", "Make a voice that sounds like you", PAGE, INK),
]


def uri(path, mime):
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode()


def draw(body, css, width, height, out):
    html = f"""<!doctype html><meta charset="utf-8"><style>
@font-face {{ font-family: Rubik; src: url({uri(FONT, "font/ttf")}); font-weight: 300 900; }}
* {{ margin: 0; box-sizing: border-box; }}
html, body {{ width: {width}px; height: {height}px; overflow: hidden; font-family: Rubik; }}
{css}</style>{body}"""
    with tempfile.TemporaryDirectory() as folder:
        page = pathlib.Path(folder) / "page.html"
        page.write_text(html)
        subprocess.run([CHROME, "--headless=new", "--hide-scrollbars", "--force-device-scale-factor=1",
                        f"--window-size={width},{height}", "--virtual-time-budget=2000", f"--screenshot={out}",
                        page.as_uri()], check=True, capture_output=True)
    Image.open(out).convert("RGB").save(out)  # Play refuses transparency


for number, (name, words, back, front) in enumerate(SHOTS, 1):
    draw(f'<h1>{words}</h1><img src="{uri(HERE / "raw" / f"{name}.png", "image/png")}">',
         f"""body {{ background: {back}; }}
h1 {{ position: absolute; inset: 88px 80px auto; height: 190px; display: flex; align-items: center;
  justify-content: center; text-align: center; font-size: 76px; line-height: 1.15; font-weight: 500;
  letter-spacing: -.02em; color: {front}; text-wrap: balance; }}
img {{ position: absolute; left: 190px; top: 340px; width: 700px; border-radius: 56px;
  outline: 3px solid {"#3A3C49" if back == NIGHT else "#D5D6E0"}; }}""",
         1080, 1920, HERE / "phone" / f"{number:02d}_{name}.png")

draw(f'<img src="{uri(HERE / "icon-512.png", "image/png")}"><div><h1>Bokbok</h1><p>Text to speech,<br>made on your phone</p></div>',
     f"""body {{ background: {BLUE}; color: #fff; display: flex; align-items: center; justify-content: center; gap: 56px; }}
img {{ width: 300px; height: 300px; border-radius: 66px; }}
h1 {{ font-size: 112px; line-height: 1; font-weight: 500; letter-spacing: -.03em; }}
p {{ margin-top: 20px; font-size: 40px; line-height: 1.25; color: #E0E2FF; }}""",
     1024, 500, HERE / "feature-graphic.png")
