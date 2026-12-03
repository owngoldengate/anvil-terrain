// Presentation controls: keyboard, buttons, swipe, progress bar, speaker notes, full screen.
(async function () {
  const $ = (s) => document.querySelector(s);
  const slides = [...document.querySelectorAll(".slide")];
  const bar = $("#progress");
  let i = 0;

  slides.forEach((s, k) => {
    const seg = document.createElement("span");
    seg.className = `k-${s.dataset.kind}`;
    seg.title = `${k + 1}. ${s.getAttribute("aria-label")}`;
    seg.addEventListener("click", () => go(k));
    bar.appendChild(seg);
  });
  const segs = [...bar.children];

  function go(k, push = true) {
    i = Math.max(0, Math.min(slides.length - 1, k));
    slides.forEach((s, n) => { s.classList.toggle("active", n === i); s.setAttribute("aria-hidden", String(n !== i)); });
    segs.forEach((s, n) => { s.classList.toggle("done", n < i); s.classList.toggle("now", n === i); });
    $("#counter").textContent = `${i + 1} / ${slides.length}`;
    $("#prev").disabled = i === 0; $("#next").disabled = i === slides.length - 1;
    slides[i].scrollTop = 0;
    if (push) history.replaceState(null, "", `#${i + 1}`);
    document.title = `${slides[i].getAttribute("aria-label")} · Anvil Terrain`;
    // videos: play the active slide's video from the start, pause and rewind the others
    slides.forEach((s, n) => s.querySelectorAll("video").forEach((v) => {
      if (n === i) { if (v.hasAttribute("data-autoplay")) { v.currentTime = 0; v.play().catch(() => { v.muted = true; v.play().catch(() => {}); }); } }
      else { v.pause(); v.currentTime = 0; }
    }));
  }
  const fromHash = () => Math.max(0, (parseInt(location.hash.slice(1), 10) || 1) - 1);
  window.addEventListener("hashchange", () => go(fromHash(), false));

  $("#prev").addEventListener("click", () => go(i - 1));
  $("#next").addEventListener("click", () => go(i + 1));
  const notesBtn = $("#notes-btn");
  const toggleNotes = () => {
    const on = document.body.classList.toggle("notes-on");
    notesBtn.setAttribute("aria-pressed", String(on));
  };
  notesBtn.addEventListener("click", toggleNotes);
  if (new URLSearchParams(location.search).has("notes")) toggleNotes();
  $("#full-btn").addEventListener("click", () =>
    document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen?.());

  document.addEventListener("keydown", (e) => {
    const t = e.target;
    if (t.matches("input, textarea, select, [contenteditable]") || e.metaKey || e.ctrlKey || e.altKey) return;
    if (t.matches("button, a") && (e.key === " " || e.key === "Enter")) return;
    const vid = slides[i].querySelector("video");
    if (vid && e.key === " ") { vid.paused ? vid.play() : vid.pause(); e.preventDefault(); return; }
    if (["ArrowRight", "PageDown", " "].includes(e.key)) { go(i + 1); e.preventDefault(); }
    else if (["ArrowLeft", "PageUp"].includes(e.key)) { go(i - 1); e.preventDefault(); }
    else if (e.key === "Home") go(0);
    else if (e.key === "End") go(slides.length - 1);
    else if (e.key === "n" || e.key === "N") toggleNotes();
    else if (e.key === "f" || e.key === "F") $("#full-btn").click();
  });

  // swipe between slides on touch screens (not when dragging the picture, a slider or the demo)
  let sx = null, sy = null;
  $("#deck").addEventListener("touchstart", (e) => {
    sx = e.target.closest("canvas, input, .wipe-frame, .tile-strip") ? null : e.touches[0].clientX; sy = e.touches[0].clientY;
  }, { passive: true });
  $("#deck").addEventListener("touchend", (e) => {
    if (sx === null) return;
    const dx = e.changedTouches[0].clientX - sx, dy = e.changedTouches[0].clientY - sy;
    if (Math.abs(dx) > 60 && Math.abs(dx) > 1.5 * Math.abs(dy)) go(i + (dx < 0 ? 1 : -1));
    sx = null;
  });

  go(fromHash(), false);

  // ---------- content that needs the data file ----------
  const data = await (await fetch("assets/data.json")).json();
  const pct = (v) => `${Math.round(v * 100)}%`;

  const wipe = $("#wipe");
  const setWipe = (v) => {
    wipe.querySelector(".wipe-before-clip").style.clipPath = `inset(0 ${100 - v}% 0 0)`;
    wipe.querySelector(".wipe-handle").style.left = `${v}%`;
  };
  const range = wipe.querySelector(".wipe-range"), frame = wipe.querySelector(".wipe-frame");
  range.addEventListener("input", () => setWipe(+range.value));
  let dragging = false;
  const fromPointer = (e) => {
    const r = frame.getBoundingClientRect();
    const v = Math.max(0, Math.min(100, ((e.clientX - r.left) / r.width) * 100)); range.value = v; setWipe(v);
  };
  frame.addEventListener("pointerdown", (e) => { dragging = true; frame.setPointerCapture(e.pointerId); fromPointer(e); });
  frame.addEventListener("pointermove", (e) => dragging && fromPointer(e));
  frame.addEventListener("pointerup", () => (dragging = false));

  const list = $("#examples-list");
  data.examples.forEach((e, k) => {
    const el = document.createElement("article");
    el.className = "ex";
    el.innerHTML = `
      <h3>Tile #${e.id}: error inside the outline ${pct(e.gain)} lower than copying</h3>
      <figure><img src="${e.before}" alt="Before the fire, tile ${e.id}${e.whole_tile_inside ? ", entirely inside the fire outline" : ""}" loading="lazy"><figcaption>Before</figcaption></figure>
      <figure><img src="${e.anvil}" alt="Anvil's synthetic after image for tile ${e.id}" loading="lazy"><figcaption>Anvil</figcaption></figure>
      <figure><img src="${e.real}" alt="The real after image for tile ${e.id}, October 21, 2020" loading="lazy"><figcaption>Real</figcaption></figure>`;
    list.appendChild(el);
  });

  // ---------- final test (Cameron Peak) ----------
  const cp = data.cameron;
  if (cp && $("#cp-rows")) {
    const f4 = (v) => v.toFixed(4);
    $("#cp-tiles").textContent = cp.tiles;
    $("#cp-rows").innerHTML = [["Copy the before image", cp.copy], ["Anvil", cp.model]].map(([n, v]) =>
      `<tr><td>${n}</td><td>${f4(v.all)}</td><td>${f4(v.inside_burn)}</td><td>${f4(v.outside_burn)}</td></tr>`).join("");
    $("#cp-verdict").textContent = cp.verdict;
    if (cp.after_label) $("#cp-after").textContent = cp.after_label;
    const e = cp.example;
    $("#cp-example").innerHTML = `
      <figure><img src="${e.before}" alt="Cameron Peak tile before the fire, entirely inside the official perimeter"><figcaption>Before</figcaption></figure>
      <figure><img src="${e.anvil}" alt="Anvil's synthetic after image for the Cameron Peak tile"><figcaption>Anvil (synthetic)</figcaption></figure>
      <figure><img src="${e.real}" alt="The real after image for the Cameron Peak tile, a year later"><figcaption>Real</figcaption></figure>`;
    $("#cp-caption").textContent = cp.caption;
  }


})();
