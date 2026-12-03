"""Film the real Anvil website frame by frame (1280x720 CSS px at 1.5x = 1920x1080).
Every snap() records one screenshot and how long it stays on screen, so the timeline is exact
even though the browser runs slower than real time. A drawn cursor and a caption bar are
injected into the page."""
import asyncio, math, subprocess, os
from pathlib import Path
from playwright.async_api import async_playwright

OUT = Path("/tmp/vid2/rec"); OUT.mkdir(parents=True, exist_ok=True)
for f in OUT.glob("*.jpg"): f.unlink()
FD = Path("/tmp/sitefilm/fonts")
FONTCSS = FD.joinpath("fonts.css").read_text().replace("http://localhost:8767/fonts/", "http://localhost:8790/__fonts/")
FPS = 30
frames = []          # (path, seconds)

OVERLAY = r"""
(() => {
  const st = document.createElement('style');
  st.textContent = `html{scroll-behavior:auto!important} ::-webkit-scrollbar{display:none}
  #vc{position:fixed;left:0;top:0;width:22px;height:22px;z-index:99999;pointer-events:none;transform:translate(-2px,-2px)}
  #vr{position:fixed;width:34px;height:34px;margin:-17px 0 0 -17px;border:3px solid #e9c53f;border-radius:50%;z-index:99998;pointer-events:none;opacity:0}
  #vcap{position:fixed;left:0;right:0;bottom:0;z-index:99997;pointer-events:none;background:rgba(34,49,58,.94);color:#eef0ee;
        padding:12px 48px 14px;display:flex;gap:22px;align-items:baseline;min-height:42px;transition:none}
  #vcap b{font:700 26px/1.1 "Barlow Condensed",sans-serif;color:#e9c53f;white-space:nowrap}
  #vcap span{font:400 19px/1.35 "Source Serif 4",serif}`;
  document.head.appendChild(st);
  const c = document.createElement('div'); c.id = 'vc';
  c.innerHTML = '<svg viewBox="0 0 22 22" width="22" height="22"><path d="M2 2 L2 18 L6.5 14 L9.5 20.5 L12.5 19 L9.6 12.6 L15.5 12.6 Z" fill="#fff" stroke="#111" stroke-width="1.4" stroke-linejoin="round"/></svg>';
  document.body.appendChild(c);
  const r = document.createElement('div'); r.id = 'vr'; document.body.appendChild(r);
  const cap = document.createElement('div'); cap.id = 'vcap'; cap.innerHTML = '<b></b><span></span>'; document.body.appendChild(cap);
})();
"""

def ease(u): return 0.5 - 0.5 * math.cos(math.pi * max(0.0, min(1.0, u)))

class Rec:
    def __init__(self, pg): self.pg, self.n, self.cx, self.cy = pg, 0, 640, 400
    async def snap(self, dur=1 / FPS):
        p = OUT / f"f{self.n:05d}.jpg"; self.n += 1
        await self.pg.screenshot(path=str(p), type="jpeg", quality=92)
        frames.append((p, dur))
    async def hold(self, s): await self.snap(s)
    async def caption(self, label, text):
        await self.pg.evaluate("([l,t]) => { const c=document.getElementById('vcap'); c.style.display = l||t ? 'flex':'none'; c.children[0].textContent=l; c.children[1].textContent=t; }", [label, text])
    async def _cur(self, x, y):
        self.cx, self.cy = x, y
        await self.pg.evaluate("([x,y]) => { const c=document.getElementById('vc'); c.style.left=x+'px'; c.style.top=y+'px'; }", [x, y])
    async def move(self, x, y, s=0.7, each=None):
        x0, y0, n = self.cx, self.cy, max(1, round(s * FPS))
        for i in range(1, n + 1):
            e = ease(i / n); nx, ny = x0 + (x - x0) * e, y0 + (y - y0) * e
            await self._cur(nx, ny)
            if each: await each(nx, ny)
            await self.snap()
    async def ring(self):
        for i in range(10):
            u = i / 9
            await self.pg.evaluate("([x,y,s,o]) => { const r=document.getElementById('vr'); r.style.left=x+'px'; r.style.top=y+'px'; r.style.transform=`scale(${s})`; r.style.opacity=o; }",
                                   [self.cx, self.cy, 0.5 + 0.9 * u, 1 - u])
            await self.snap()
    async def click(self, x, y, s=0.7, wait=None):
        await self.move(x, y, s)
        await self.pg.mouse.click(x, y)
        if wait: await wait()
        await self.ring()
    async def center_of(self, sel):
        b = await self.pg.evaluate("(s) => { const r=document.querySelector(s).getBoundingClientRect(); return [r.left+r.width/2, r.top+r.height/2]; }", sel)
        return b
    async def scroll_to(self, y, s=1.5):
        y0 = await self.pg.evaluate("scrollY"); n = max(1, round(s * FPS))
        for i in range(1, n + 1):
            await self.pg.evaluate(f"scrollTo(0, {y0 + (y - y0) * ease(i / n)})"); await self.snap()
    async def top_of(self, sel, pad=0):
        return await self.pg.evaluate(f"document.querySelector('{sel}').getBoundingClientRect().top + scrollY - {pad}")

async def fontfile(route):
    await route.fulfill(status=200, content_type="font/ttf", body=(FD / route.request.url.rsplit("/", 1)[1]).read_bytes())

async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox"])
        pg = await b.new_page(viewport={"width": 1280, "height": 720}, device_scale_factor=1.5)
        await pg.route("**/fonts.googleapis.com/**", lambda r: r.fulfill(status=200, content_type="text/css", body=FONTCSS))
        await pg.route("**/fonts.gstatic.com/**", lambda r: r.fulfill(status=204, body=""))
        await pg.route("**/__fonts/*", fontfile)
        await pg.goto("http://localhost:8790/read.html", wait_until="networkidle")
        await pg.evaluate("document.fonts.ready"); await pg.evaluate(OVERLAY)
        R = Rec(pg)
        await R._cur(900, 600)

        # A. the website and its before/after wipe
        await R.caption("The website", "owngoldengate.github.io/anvil-terrain: free, no account, the model runs in your browser.")
        await R.hold(2.5)
        await R.caption("Compare", "Drag across the picture: left is before the fire, right is Anvil's synthetic after image.")
        await R.move(1050, 330, 0.8)
        await pg.mouse.move(1050, 330); await pg.mouse.down()
        await R.move(560, 330, 1.6, each=lambda x, y: pg.mouse.move(x, y))
        await R.move(900, 330, 1.4, each=lambda x, y: pg.mouse.move(x, y))
        await pg.mouse.up(); await R.hold(1.2)

        # B. the talk's slides on the page
        await R.caption("The talk", "The presentation's figures are on the page too, nine slides you can step through.")
        await R.scroll_to(await R.top_of("#slides", 40), 1.4)
        nx, ny = await R.center_of("#slide-next")
        await R.click(nx, ny, 0.8); await R.hold(1.6)
        await R.click(nx, ny, 0.4); await R.hold(1.6)

        # C. start the demo
        await R.caption("Try it", "Start the demo: the trained model (about 20 MB with its runtime) downloads once, then runs here. Nothing is sent anywhere.")
        await R.scroll_to(await R.top_of("#demo", 40), 1.4)
        gx, gy = await R.center_of("#demo-go")
        await R.move(gx, gy, 0.8); await pg.mouse.click(gx, gy); await R.ring(); await R.hold(0.8)
        await pg.wait_for_function("!document.querySelector('#demo-ui').hidden", timeout=180000)
        await pg.wait_for_timeout(600); await R.snap(0.4)
        await R.scroll_to(await R.top_of("#tile-strip", 26), 1.2)

        # D. tile 24, real outline: point at each picture
        await R.caption("Real outline", "Tile #24, which the model never trained on, with the real traced outline of the 2020 Pine Gulch fire.")
        await R.hold(2.2)
        labels = [("#c-before", "Input", "The before image (October 2019) with the outline in yellow, plus terrain the viewer can't see: elevation, slope and which way slopes face."),
                  ("#c-anvil", "Output", "Anvil's after image. It is synthetic: every pixel was generated by the model."),
                  ("#c-change", "Change", "Where the model changed things. Brighter means more change, and it sits inside the outline."),
                  ("#i-real", "Real", "The real satellite image from October 21, 2020, about four weeks after the fire was put out.")]
        for sel, lab, txt in labels:
            x, y = await R.center_of(sel)
            await R.caption(lab, txt); await R.move(x + 30, y + 20, 0.7); await R.hold(3.4)

        # E. other tiles
        await R.caption("Other tiles", "More tiles it never trained on. They were picked by how much of the tile is inside the outline, not by score.")
        btns = await pg.evaluate("[...document.querySelectorAll('#tile-strip button')].map(b => { const r=b.getBoundingClientRect(); return [+b.dataset.id, r.left+r.width/2, r.top+r.height/2]; })")
        pos = {i: (x, y) for i, x, y in btns}
        for tid in (0, 38, 13, 29):
            x, y = pos[tid]; await R.click(x, y, 0.6); await R.hold(2.6)

        # F. no fire
        x, y = pos[24]; await R.click(x, y, 0.6); await R.hold(0.8)
        nf = await R.center_of("input[name=scn][value=none]")
        await R.caption("No fire", "Same tile, outline removed: the after image stays close to the before. The change map rescales to its biggest change, so faint changes still look bright.")
        await R.click(nf[0], nf[1], 0.7); await R.hold(3.6)
        tr = await R.center_of("input[name=scn][value=traced]")
        await R.caption("Real outline", "Switch the outline back on and the burn scar returns.")
        await R.click(tr[0], tr[1], 0.6); await R.hold(2.6)

        # G. draw your own fire on tile 8
        x, y = pos[8]; await R.click(x, y, 0.6); await R.hold(0.6)
        await R.caption("Your own fire", "Choose \"My own fire\", then click the before image to place a fire there.")
        await pg.evaluate("(() => { const s=document.querySelector('#fire-r'); s.value=s.min; })()")
        dr = await R.center_of("input[name=scn][value=draw]")
        await R.click(dr[0], dr[1], 0.6); await R.hold(0.6)
        bx = await pg.evaluate("(() => { const r=document.querySelector('#c-before').getBoundingClientRect(); return [r.left,r.top,r.width]; })()")
        await R.click(bx[0] + 0.45 * bx[2], bx[1] + 0.45 * bx[2], 0.8); await R.hold(1.8)
        await R.caption("Fire size", "Make the fire bigger. Small fires barely register; Anvil only draws a burn scar once the fire covers most of the tile.")
        sr = await pg.evaluate("(() => { const s=document.querySelector('#fire-r'), r=s.getBoundingClientRect(); return [r.left, r.top+r.height/2, r.width, +s.min, +s.max]; })()")
        sx, sy, sw, lo, hi = sr
        await R.move(sx + 8, sy, 0.8); await pg.mouse.move(sx + 8, sy)
        n = round(5.0 * FPS)
        for i in range(1, n + 1):
            u = ease(i / n); v = lo + (hi - lo) * u
            await pg.evaluate("(v) => { const s=document.querySelector('#fire-r'); s.value=v; s.dispatchEvent(new Event('input')); }", v)
            await pg.wait_for_timeout(15)
            await R._cur(sx + 8 + (sw - 16) * u, sy); await R.snap()
        await R.hold(3.0)
        await R.caption("Your own fire", "Click somewhere else to move it. Every picture is a scenario someone chose, not a forecast.")
        await R.click(bx[0] + 0.62 * bx[2], bx[1] + 0.6 * bx[2], 0.9)
        await pg.wait_for_timeout(200); await R.hold(3.0)

        # H. what else is on the page
        await R.caption("Best cases", "Below the demo: the tiles where Anvil beat copying by the most. They are selected, so they show a good day, not an average one.")
        await R.scroll_to(await R.top_of("#examples", 40), 2.0); await R.hold(3.4)
        await R.caption("The numbers", "Then the scores and what they don't say, including the final test on a fire the model never trained on.")
        await R.scroll_to(await R.top_of("#numbers", 40), 2.0); await R.hold(3.4)
        await R.caption("", ""); await R.snap(0.4)
        await b.close()

    lst = Path("/tmp/vid2/rec/list.txt")
    lines = []
    for p_, d in frames: lines += [f"file '{p_}'", f"duration {d:.5f}"]
    lines.append(f"file '{frames[-1][0]}'")
    lst.write_text("\n".join(lines) + "\n")
    print("frames", len(frames), "seconds", round(sum(d for _, d in frames), 2))

asyncio.run(main())
