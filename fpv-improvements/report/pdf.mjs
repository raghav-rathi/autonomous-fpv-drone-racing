// Print report pages to A4 PDFs in headless Chrome over the DevTools protocol: print media, backgrounds on, margins
// 14 mm top and bottom and 12 mm at the sides, laid out in a window 1280 px wide.
//
//   node fpv-improvements/report/pdf.mjs fpv-improvements/report/out/*.html
//
// Each PDF is written next to its page. CHROME overrides the browser binary. Images that load lazily are loaded first
// and the replays are drawn at their last frame, as when a reader prints the page.
import { spawn } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";

const CHROME =
  process.env.CHROME ??
  (process.platform === "darwin" ? "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" : "google-chrome");
const MM = 1 / 25.4; // inches
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function connect(url) {
  const ws = new WebSocket(url);
  const calls = new Map();
  const waits = [];
  let id = 0;
  ws.onmessage = ({ data }) => {
    const msg = JSON.parse(data);
    if (msg.id !== undefined) {
      const call = calls.get(msg.id);
      calls.delete(msg.id);
      if (msg.error) call.reject(new Error(`${call.method}: ${msg.error.message}`));
      else call.resolve(msg.result);
    } else {
      const i = waits.findIndex((w) => w.method === msg.method);
      if (i >= 0) waits.splice(i, 1)[0].resolve(msg.params);
    }
  };
  return {
    ready: new Promise((res, rej) => {
      ws.onopen = res;
      ws.onerror = rej;
    }),
    send: (method, params = {}) =>
      new Promise((res, rej) => {
        calls.set(++id, { method, resolve: res, reject: rej });
        ws.send(JSON.stringify({ id, method, params }));
      }),
    next: (method) => new Promise((res) => waits.push({ method, resolve: res })),
    close: () => ws.close(),
  };
}

// Runs in the page before printing; returns what the log line reports.
const PREPARE = `(async () => {
  let beforeprint = 0;
  addEventListener("beforeprint", () => beforeprint++);
  const images = [...document.images];
  for (const img of images) img.loading = "eager";
  await Promise.all(images.map((img) => img.decode().catch(() => {})));
  await document.fonts.ready;
  dispatchEvent(new Event("beforeprint"));
  await new Promise((r) => setTimeout(r, 500));
  return { title: document.title, pending: document.querySelectorAll(".pending").length, images: images.length,
           broken: images.filter((img) => !img.complete || img.naturalWidth === 0).length, beforeprint };
})()`;

const pages = process.argv.slice(2);
if (!pages.length) {
  console.error("usage: node pdf.mjs PAGE.html [PAGE.html ...]");
  process.exit(2);
}
const profile = mkdtempSync(join(tmpdir(), "fpv-pdf-"));
const chrome = spawn(
  CHROME,
  ["--headless=new", "--remote-debugging-port=0", `--user-data-dir=${profile}`, "--no-first-run",
   "--no-default-browser-check", "--hide-scrollbars", "about:blank"],
  { stdio: "ignore" },
);
try {
  let port;
  for (let i = 0; i < 150 && !port; i++) {
    await sleep(100);
    const f = join(profile, "DevToolsActivePort");
    if (existsSync(f)) port = readFileSync(f, "utf8").split("\n")[0];
  }
  if (!port) throw new Error(`no DevTools port from ${CHROME}`);
  const targets = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
  const cdp = connect(targets.find((t) => t.type === "page").webSocketDebuggerUrl);
  await cdp.ready;
  await cdp.send("Page.enable");
  await cdp.send("Emulation.setDeviceMetricsOverride", { width: 1280, height: 900, deviceScaleFactor: 1, mobile: false });
  for (const html of pages) {
    const loaded = cdp.next("Page.loadEventFired");
    await cdp.send("Page.navigate", { url: pathToFileURL(resolve(html)).href });
    await loaded;
    const { result } = await cdp.send("Runtime.evaluate", { expression: PREPARE, awaitPromise: true, returnByValue: true });
    const { data } = await cdp.send("Page.printToPDF", {
      printBackground: true,
      paperWidth: 210 * MM,
      paperHeight: 297 * MM,
      marginTop: 14 * MM,
      marginBottom: 14 * MM,
      marginLeft: 12 * MM,
      marginRight: 12 * MM,
    });
    const out = resolve(html).replace(/\.html?$/, ".pdf");
    const pdf = Buffer.from(data, "base64");
    writeFileSync(out, pdf);
    console.log(JSON.stringify({ out, bytes: pdf.length, ...result.value }));
  }
  cdp.close();
} finally {
  chrome.kill();
  await sleep(300);
  rmSync(profile, { recursive: true, force: true });
}
