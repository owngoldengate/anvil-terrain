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

  // ---------- final test (Cameron Peak) ----------
  const cp = data.cameron;
  if (cp && $("#cp-rows")) {
    $("#cp-tiles").textContent = cp.tiles;
    $("#cp-rows").innerHTML = [["Copy the before image", cp.copy], ["Anvil", cp.model]].map(([n, v]) =>
      `<tr><td>${n}</td><td>${f4(v.all)}</td><td>${f4(v.inside_burn)}</td><td>${f4(v.outside_burn)}</td></tr>`).join("");
    $("#cp-verdict").textContent = cp.verdict;
    if (cp.after_label) $("#cp-after").textContent = cp.after_label;
    const e = cp.example;
    $("#cp-example").innerHTML = `
      <figure><img src="${e.before}" alt="Cameron Peak tile before the fire, entirely inside the official perimeter"><figcaption>Before</figcaption></figure>
      <figure><img src="${e.anvil}" alt="Anvil's synthetic after image for the Cameron Peak tile"><figcaption>Anvil (synthetic)</figcaption></figure>
      <figure><img src="${e.real}" alt="The real after image for the Cameron Peak tile"><figcaption>Real</figcaption></figure>`;
    $("#cp-caption").textContent = cp.caption;
  }

  window.mountAnvilDemo(data);

})();
