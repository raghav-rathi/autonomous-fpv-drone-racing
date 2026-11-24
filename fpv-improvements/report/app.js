(() => {
  const root = document.documentElement;
  const saved = localStorage.getItem("fpv-report-theme");
  if (saved) root.dataset.theme = saved;
  else if (matchMedia("(prefers-color-scheme: dark)").matches) root.dataset.theme = "dark";

  document.getElementById("theme")?.addEventListener("click", () => {
    root.dataset.theme = root.dataset.theme === "dark" ? "light" : "dark";
    localStorage.setItem("fpv-report-theme", root.dataset.theme);
  });
  document.getElementById("print")?.addEventListener("click", () => window.print());

  // reading progress and the section the reader is in
  const bar = document.getElementById("progress");
  const links = [...document.querySelectorAll("nav.toc a")];
  const sections = links.map((a) => document.getElementById(a.getAttribute("href").slice(1)));
  const onScroll = () => {
    const max = document.documentElement.scrollHeight - innerHeight;
    bar.style.width = `${max > 0 ? (100 * scrollY) / max : 0}%`;
    let current = 0;
    sections.forEach((s, i) => { if (s && s.getBoundingClientRect().top < innerHeight * 0.3) current = i; });
    links.forEach((a, i) => a.classList.toggle("on", i === current));
  };
  addEventListener("scroll", onScroll, { passive: true });
  addEventListener("resize", onScroll);
  onScroll();

  // tooltips on chart marks
  const tip = document.getElementById("tip");
  document.addEventListener("mousemove", (e) => {
    const t = e.target.closest?.("[data-tip]");
    if (!t) { tip.style.opacity = 0; return; }
    tip.textContent = t.dataset.tip;
    tip.style.opacity = 1;
    const r = tip.getBoundingClientRect();
    tip.style.left = `${Math.min(e.clientX + 14, innerWidth - r.width - 10)}px`;
    tip.style.top = `${e.clientY + 16 + r.height > innerHeight ? e.clientY - r.height - 12 : e.clientY + 16}px`;
  });

  // click an image to see it full size
  const box = document.getElementById("lightbox");
  document.querySelectorAll("figure img").forEach((img) => img.addEventListener("click", () => {
    box.innerHTML = "";
    box.appendChild(Object.assign(new Image(), { src: img.src, alt: img.alt }));
    box.classList.add("on");
  }));
  box.addEventListener("click", () => box.classList.remove("on"));
  addEventListener("keydown", (e) => { if (e.key === "Escape") box.classList.remove("on"); });

  // copy buttons on command blocks
  document.querySelectorAll("pre").forEach((pre) => {
    const b = Object.assign(document.createElement("button"), { className: "copy", textContent: "Copy" });
    b.addEventListener("click", async () => {
      await navigator.clipboard.writeText(pre.querySelector("code").innerText);
      b.textContent = "Copied";
      setTimeout(() => (b.textContent = "Copy"), 1200);
    });
    pre.appendChild(b);
  });

  // flight replays: one episode flown on two estimators, drawn in step
  document.querySelectorAll(".replay").forEach((root) => {
    const data = JSON.parse(root.querySelector('script[type="application/json"]').textContent);
    const v = data.view;
    const X = (x) => v.ox + (x - v.x0) * v.s;
    const Y = (y) => v.oy + (v.y1 - y) * v.s;
    const total = Math.max(...data.panels.map((p) => p.x.length));
    const seek = root.querySelector(".rpseek");
    const play = root.querySelector(".rpplay");
    const clock = root.querySelector(".rptime");
    seek.max = total - 1;
    const panels = data.panels.map((p, k) => {
      const el = root.querySelector(`[data-panel="${k}"]`);
      const q = (s) => el.querySelector(s);
      return { p, state: q(".rpstate"), ok: q(".trail.ok"), bad: q(".trail.bad"), sight: q(".sight"), link: q(".link"),
               shown: q(".shown"), shown2: q(".shown2"), drone: q(".drone"), crash: q(".crash"), gates: [...el.querySelectorAll("[data-gate]")] };
    });
    const draw = (i) => {
      for (const o of panels) {
        const p = o.p;
        const n = p.x.length;
        const j = Math.min(i, n - 1);
        let ok = "", bad = "";
        for (let t = 1; t <= j; t++) {
          const seg = `M${X(p.x[t - 1]).toFixed(1)},${Y(p.y[t - 1]).toFixed(1)}L${X(p.x[t]).toFixed(1)},${Y(p.y[t]).toFixed(1)}`;
          if (p.wrong[t]) bad += seg; else ok += seg;
        }
        o.ok.setAttribute("d", ok);
        o.bad.setAttribute("d", bad);
        const dx = X(p.x[j]), dy = Y(p.y[j]);
        o.drone.setAttribute("transform", `translate(${dx.toFixed(1)},${dy.toFixed(1)}) rotate(${(-p.yaw[j] * 180 / Math.PI).toFixed(1)})`);
        const bx = X(p.bx[j]), by = Y(p.by[j]), ax = X(p.ax[j]), ay = Y(p.ay[j]);
        const wrong = !!p.wrong[j];
        for (const [line, x1, y1, x2, y2] of [[o.sight, dx, dy, bx, by], [o.link, bx, by, ax, ay]]) {
          line.setAttribute("x1", x1); line.setAttribute("y1", y1); line.setAttribute("x2", x2); line.setAttribute("y2", y2);
        }
        o.sight.classList.toggle("bad", wrong);
        o.shown.classList.toggle("bad", wrong);
        o.shown.setAttribute("x", bx - 5.5); o.shown.setAttribute("y", by - 5.5);
        o.shown2.setAttribute("cx", ax); o.shown2.setAttribute("cy", ay);
        o.gates.forEach((g) => g.classList.toggle("target", +g.dataset.gate === p.tgt[j]));
        const over = i >= n - 1;
        const crashed = over && p.crashed;
        o.crash.setAttribute("visibility", crashed ? "visible" : "hidden");
        o.crash.setAttribute("transform", `translate(${dx.toFixed(1)},${dy.toFixed(1)})`);
        o.state.textContent = over && p.crashed ? `${p.outcome} at ${p.seconds.toFixed(1)} s, after ${p.gates} gates`
          : wrong ? `shown G${p.idx[j] + 1} in the wrong place, true next gate G${p.tgt[j] + 1}` : `next gate G${p.tgt[j] + 1}`;
        o.state.classList.toggle("bad", wrong || crashed);
      }
      clock.textContent = `${(i * data.dt).toFixed(1)} s`;
      seek.value = i;
    };
    let i = 0, timer = null;
    const stop = () => { clearInterval(timer); timer = null; play.textContent = "Play"; };
    play.addEventListener("click", () => {
      if (timer) return stop();
      if (i >= total - 1) i = 0;
      play.textContent = "Pause";
      timer = setInterval(() => { i += 1; draw(i); if (i >= total - 1) stop(); }, data.dt * 1000);
    });
    seek.addEventListener("input", () => { i = +seek.value; draw(i); });
    draw(0);
    // on paper a replay is its last frame: the whole trail and where each flight ended
    let shown = 0;
    addEventListener("beforeprint", () => { stop(); shown = i; draw(total - 1); });
    addEventListener("afterprint", () => { i = shown; draw(i); });
  });
})();
