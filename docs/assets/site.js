// Anvil Terrain site: slide viewer, before/after wipe, best cases, and the in-browser model demo.
(async function () {
  const $ = (s) => document.querySelector(s);
  const data = await (await fetch("assets/data.json")).json();
  const pct = (v) => `${Math.round(v * 100)}%`;
  const f4 = (v) => v.toFixed(4);

  // ---------- hero wipe ----------
  document.querySelectorAll("[data-hero-id]").forEach((e) => (e.textContent = `#${data.hero.id}`));
  document.querySelectorAll("[data-hero-share]").forEach((e) => (e.textContent = pct(data.hero.inside_share)));
  const wipe = $("#wipe");
  const setWipe = (v) => {
    wipe.querySelector(".wipe-before-clip").style.clipPath = `inset(0 ${100 - v}% 0 0)`;
    wipe.querySelector(".wipe-handle").style.left = `${v}%`;
  };
  const range = wipe.querySelector(".wipe-range");
  range.addEventListener("input", () => setWipe(+range.value));
  const frame = wipe.querySelector(".wipe-frame");
  const fromPointer = (e) => {
    const r = frame.getBoundingClientRect();
    const v = Math.max(0, Math.min(100, ((e.clientX - r.left) / r.width) * 100));
    range.value = v; setWipe(v);
  };
  let dragging = false;
  frame.addEventListener("pointerdown", (e) => { dragging = true; frame.setPointerCapture(e.pointerId); fromPointer(e); });
  frame.addEventListener("pointermove", (e) => dragging && fromPointer(e));
  frame.addEventListener("pointerup", () => (dragging = false));

  // ---------- slides ----------
  let si = 0;
  const img = $("#slide-img"), count = $("#slide-count"), note = $("#slide-note");
  const showSlide = (i) => {
    si = Math.max(0, Math.min(data.slides.length - 1, i));
    const s = data.slides[si];
    img.src = s.src; img.alt = s.alt;
    count.textContent = `Slide ${si + 1} of ${data.slides.length}`;
    note.textContent = s.note || "";
    $("#slide-prev").disabled = si === 0; $("#slide-next").disabled = si === data.slides.length - 1;
  };
  $("#slide-prev").addEventListener("click", () => showSlide(si - 1));
  $("#slide-next").addEventListener("click", () => showSlide(si + 1));
  $(".deck").addEventListener("keydown", (e) => {
    if (e.key === "ArrowRight") { showSlide(si + 1); e.preventDefault(); }
    if (e.key === "ArrowLeft") { showSlide(si - 1); e.preventDefault(); }
  });
  data.slides.slice(1).forEach((s) => { const p = new Image(); p.src = s.src; });   // preload
  showSlide(0);

  // ---------- best cases ----------
  const list = $("#examples-list");
  data.examples.forEach((e, k) => {
    const el = document.createElement("article");
    el.className = "ex";
    el.innerHTML = `
      <h3>Selected best case ${k + 1}: tile #${e.id}. <span class="gain">Error inside the outline ${pct(e.gain)} lower than copying.</span></h3>
      <figure><img src="${e.before}" alt="Before the fire, tile ${e.id}${e.whole_tile_inside ? ", entirely inside the fire outline" : ", with the fire outline in yellow"}" loading="lazy"><figcaption>Before (Oct 2019)${e.whole_tile_inside ? "; the whole tile is inside the outline" : " and the outline"}</figcaption></figure>
      <figure><img src="${e.anvil}" alt="Anvil's synthetic after image for tile ${e.id}" loading="lazy"><figcaption>Anvil (synthetic)</figcaption></figure>
      <figure><img src="${e.real}" alt="The real after image for tile ${e.id}, October 21, 2020" loading="lazy"><figcaption>Real (Oct 21, 2020)</figcaption></figure>`;
    list.appendChild(el);
  });

  // ---------- numbers ----------
  const rows = [["Copy the before image", data.copy_val, false], [`Anvil (checkpoint at step ${data.best_step})`, data.val, true]];
  $("#pg-rows").innerHTML = rows.map(([n, v, w]) =>
    `<tr${w ? ' class="win"' : ""}><td>${n}</td><td>${f4(v.all)}</td><td>${f4(v.inside_burn)}</td><td>${f4(v.outside_burn)}</td></tr>`).join("");

  // ---------- demo ----------
  const T = data.tile_px, N = T * T;
  const status = $("#demo-status");
  let session = null, tiles = {}, cur = null, center = [0.5, 0.5];

  function f16to32(buf) {
    const h = new Uint16Array(buf), out = new Float32Array(h.length);
    for (let i = 0; i < h.length; i++) {
      const s = h[i] & 0x8000 ? -1 : 1, e = (h[i] >> 10) & 0x1f, f = h[i] & 0x3ff;
      out[i] = e === 0 ? s * Math.pow(2, -14) * (f / 1024) : e === 31 ? (f ? NaN : s * Infinity) : s * Math.pow(2, e - 15) * (1 + f / 1024);
    }
    return out;
  }
  function loadScript(src) {
    return new Promise((ok, bad) => { const s = document.createElement("script"); s.src = src; s.onload = ok; s.onerror = bad; document.head.appendChild(s); });
  }
  // Same picture as the notebook: red/green/blue bands x 0.6 x 3.5, clipped.
  function paintRGB(ctx, arr, off = 0) {
    const im = ctx.createImageData(T, T);
    for (let p = 0; p < N; p++) {
      const r = arr[off + 2 * N + p], g = arr[off + N + p], b = arr[off + p];
      im.data[4 * p] = Math.min(255, Math.max(0, r * 2.1 * 255));
      im.data[4 * p + 1] = Math.min(255, Math.max(0, g * 2.1 * 255));
      im.data[4 * p + 2] = Math.min(255, Math.max(0, b * 2.1 * 255));
      im.data[4 * p + 3] = 255;
    }
    ctx.putImageData(im, 0, 0); return im;
  }
  const MAGMA = [[0,0,4],[28,16,68],[79,18,123],[129,37,129],[181,54,122],[229,80,100],[251,135,97],[254,194,135],[252,253,191]];
  function magma(t) {
    t = Math.max(0, Math.min(1, t)) * (MAGMA.length - 1); const i = Math.min(MAGMA.length - 2, Math.floor(t)), f = t - i;
    return MAGMA[i].map((a, k) => a + (MAGMA[i + 1][k] - a) * f);
  }
  function scenarioMask(t) {
    const kind = document.querySelector("input[name=scn]:checked").value;
    if (kind === "traced") return t.x.subarray(6 * N, 7 * N);
    const m = new Float32Array(N);
    if (kind === "draw") {
      const r = +$("#fire-r").value * T, cx = center[0] * T, cy = center[1] * T;
      for (let y = 0; y < T; y++) for (let x = 0; x < T; x++) m[y * T + x] = (x - cx) ** 2 + (y - cy) ** 2 < r * r ? 1 : 0;
    }
    return m;
  }
  async function run() {
    if (cur === null) return;
    const t = tiles[cur], mask = scenarioMask(t);
    const input = new Float32Array(t.x); input.set(mask, 6 * N);
    const out = (await session.run({ x: new ort.Tensor("float32", input, [1, 11, T, T]) })).y.data;
    // before + see-through yellow fill + edge, like the notebook
    const cb = $("#c-before").getContext("2d"); const im = paintRGB(cb, input);
    let inside = 0;
    for (let p = 0; p < N; p++) {
      if (mask[p] > 0.5) {
        inside++;
        im.data[4 * p] = im.data[4 * p] * 0.72 + 255 * 0.28; im.data[4 * p + 1] = im.data[4 * p + 1] * 0.72 + 217 * 0.28; im.data[4 * p + 2] *= 0.72;
        const y = Math.floor(p / T), x = p % T;
        const edge = (x > 0 && mask[p - 1] < 0.5) || (x < T - 1 && mask[p + 1] < 0.5) || (y > 0 && mask[p - T] < 0.5) || (y < T - 1 && mask[p + T] < 0.5);
        if (edge) { im.data[4 * p] = 255; im.data[4 * p + 1] = 230; im.data[4 * p + 2] = 0; }
      }
    }
    cb.putImageData(im, 0, 0);
    $("#share").textContent = `${Math.round((100 * inside) / N)}% of tile inside the outline (not % burned)`;
    const clipped = Float32Array.from(out, (v) => Math.min(1, Math.max(0, v)));
    paintRGB($("#c-anvil").getContext("2d"), clipped);
    // change map: mean absolute change over the six bands, scaled to its 99th percentile (min 0.02)
    const ch = new Float32Array(N);
    for (let p = 0; p < N; p++) { let s = 0; for (let b = 0; b < 6; b++) s += Math.abs(out[b * N + p] - input[b * N + p]); ch[p] = s / 6; }
    const vmax = Math.max(0.02, Float32Array.from(ch).sort()[Math.floor(0.99 * (N - 1))]);
    const cc = $("#c-change").getContext("2d"), ci = cc.createImageData(T, T);
    for (let p = 0; p < N; p++) { const c = magma(ch[p] / vmax); ci.data.set([c[0], c[1], c[2], 255], 4 * p); }
    cc.putImageData(ci, 0, 0);
    const kind = document.querySelector("input[name=scn]:checked").value;
    $("#real-note").textContent = kind === "traced" ? "Oct 21, 2020" : "Oct 21, 2020: the real fire, not your scenario";
    // check against the notebook's own output for this tile (traced outline only)
    if (kind === "traced" && t.ref && !t.checked) {
      let d = 0; for (let i = 0; i < out.length; i++) d = Math.max(d, Math.abs(out[i] - t.ref[i]));
      t.checked = true; status.textContent = `Model loaded. On this tile it matches the notebook's output to within ${d.toFixed(4)}.`;
      window.__anvilCheck = { tile: cur, maxDiff: d };
    }
  }
  function thumb(t) {
    const c = document.createElement("canvas"); c.width = c.height = T; paintRGB(c.getContext("2d"), t.x); return c.toDataURL();
  }
  async function selectTile(id) {
    cur = id;
    document.querySelectorAll(".tile-strip button").forEach((b) => b.setAttribute("aria-checked", String(+b.dataset.id === id)));
    const meta = data.tiles.find((t) => t.id === id);
    $("#tile-note").textContent = meta.selected
      ? `Tile #${id} was hand-picked as a best case: the partly outlined tile where Anvil does best. The others are spread evenly by outline coverage, not chosen by score.`
      : `Tile #${id}: ${pct(meta.inside_share)} inside the traced outline. Picked by outline coverage, not by score.`;
    $("#i-real").src = meta.real;
    await run();
  }
  async function start() {
    $("#demo-go").disabled = true; $("#demo-go").textContent = "Loading the model…";
    try {
      await loadScript("assets/ort/ort.wasm.min.js");
      ort.env.wasm.wasmPaths = new URL("assets/ort/", location.href).href;
      ort.env.wasm.numThreads = 1;
      session = await ort.InferenceSession.create("assets/model/anvil_unet.onnx", { executionProviders: ["wasm"] });
      await Promise.all(data.tiles.map(async (m) => {
        const [x, ref] = await Promise.all([fetch(m.src).then((r) => r.arrayBuffer()), m.ref ? fetch(m.ref).then((r) => r.arrayBuffer()) : null]);
        tiles[m.id] = { x: f16to32(x), ref: ref ? f16to32(ref) : null };
      }));
    } catch (err) {
      $("#demo-go").disabled = false; $("#demo-go").textContent = "Try again";
      status.textContent = `The model didn't load (${err.message}). Check your connection and try again.`;
      $("#demo-start").after(status); return;
    }
    const strip = $("#tile-strip");
    data.tiles.forEach((m) => {
      const b = document.createElement("button");
      b.type = "button"; b.setAttribute("role", "radio"); b.dataset.id = m.id;
      b.setAttribute("aria-label", `Tile ${m.id}${m.selected ? ", hand-picked best case" : ""}, ${pct(m.inside_share)} inside the outline`);
      b.innerHTML = `<img src="${thumb(tiles[m.id])}" alt="">${m.selected ? '<span class="pin">best case</span>' : ""}`;
      b.addEventListener("click", () => selectTile(m.id));
      strip.appendChild(b);
    });
    $("#demo-start").hidden = true; $("#demo-ui").hidden = false;
    document.querySelectorAll("input[name=scn]").forEach((r) => r.addEventListener("change", () => {
      $("#fire-r").disabled = document.querySelector("input[name=scn]:checked").value !== "draw"; run();
    }));
    $("#fire-r").addEventListener("input", run);
    $("#c-before").addEventListener("click", (e) => {
      const r = e.currentTarget.getBoundingClientRect();
      center = [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height];
      document.querySelector("input[name=scn][value=draw]").checked = true; $("#fire-r").disabled = false; run();
    });
    await selectTile(data.tiles[0].id);
  }
  $("#demo-go").addEventListener("click", start);
})();
