// FinePrint page: ask /api/check, then show the verdict. Server text is always set as text.
// Examples were checked ahead of time (examples.json), so they show instantly.
let EXAMPLES = [];

// On Hugging Face the page is only files, and checks go to the free server, which sleeps when idle.
const SERVER = location.hostname.endsWith(".hf.space") ? "https://fineprint-wayv.onrender.com" : "";
let awake = !SERVER;
let turn = 0;  // counts what was asked, so a late answer never replaces a newer one

const $ = id => document.getElementById(id);

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

function size(n) {
  if (n >= 1e9) return (n / 1e9).toFixed(1) + " GB";
  if (n >= 1e6) return (n / 1e6).toFixed(1) + " MB";
  return n + " B";
}

// "Light fine-tune (LoRA) of SmolLM2-135M" -> highlighted kind, base kept on one line.
// Separate LoRA files read "LoRA add-on for ...".
function headline(title, bad) {
  const box = $("answer");
  box.replaceChildren();
  box.className = "answer" + (bad ? " bad" : "");
  const parts = title.match(/^(.+)( of | for )(\S+)$/);
  if (!parts) { box.append(el("span", "hl", title)); return; }
  box.append(el("span", "hl", parts[1]), parts[2], el("span", "base", parts[3]));
}

// Resolves once the server answers. A sleeping one refuses, or keeps us waiting, for up to a minute.
let waking;
function wake() {
  return waking ??= (async () => {
    for (const end = Date.now() + 150000; !awake && Date.now() < end;) {
      try {
        awake = (await fetch(SERVER + "/api/ready", { signal: AbortSignal.timeout(75000) })).ok;
      } catch { /* still asleep */ }
      if (!awake) await new Promise(r => setTimeout(r, 3000));
    }
    waking = undefined;  // after giving up, the next check tries again
  })();
}

function busy(model) {
  $("tag").textContent = "";
  $("mascot").innerHTML = narwhal("probe");
  $("answer").className = "answer busy";
  $("answer").textContent = awake ? "Reading a few MB of weights…" : "Waking up the free server…";
  $("meaning").textContent = awake ? model : "This can take a minute. Your check starts by itself.";
  $("flag").textContent = "";
  $("rest").classList.add("hide");
  $("go").disabled = true;
}

function failed(message) {
  $("tag").textContent = "";
  $("mascot").innerHTML = narwhal("inspect");
  $("answer").className = "answer";
  $("answer").textContent = "Couldn't check that one";
  $("meaning").textContent = message;
  $("go").disabled = false;
}

function confidence(r) {
  return r.probability == null ? r.confidence : `${r.confidence} (${Math.round(r.probability * 100)}%)`;
}

function show(r, example = false) {
  $("go").disabled = false;
  $("tag").textContent = example ? "Example · " + r.model : "";
  $("mascot").innerHTML = narwhal(r.pose);
  headline(r.title, r.category === "unrelated");
  $("meaning").textContent = r.explanation;
  $("flag").textContent = r.warning ? "⚠ " + r.warning : "";
  $("flag").classList.toggle("bad", r.pose === "alarmed");

  const zones = Object.keys(r.zones).length && r.category !== "unrelated" ? r.zones : null;
  $("where").classList.toggle("none", !zones);
  $("whereTitle").replaceChildren("Changed: ", el("b", "", r.where || "nothing"));
  $("zones").replaceChildren(...["vocabulary", "early", "middle", "late", "output"].map(z => {
    const v = zones ? zones[z] || 0 : 0;
    const d = el("div", "zone" + (v < 0.01 ? " none" : ""));
    d.style.opacity = (0.12 + 0.88 * v).toFixed(2);
    return d;
  }));

  showOdds(r.odds || []);
  showLayers(r.per_layer || []);
  showFacts(r);
  $("rest").classList.remove("hide");
}

// One bar per kind of change the classifier weighed, likeliest first.
function showOdds(odds) {
  $("oddsBlock").hidden = !odds.length;
  $("odds").replaceChildren(...odds.filter(([, p]) => p >= 0.01).map(([name, p]) => {
    const row = el("div", "bar");
    const fill = el("div", "fill");
    fill.style.width = Math.max(2, p * 100).toFixed(1) + "%";
    const track = el("div", "track");
    track.append(fill);
    row.append(el("span", "", name), track, el("span", "pct", Math.round(p * 100) + "%"));
    return row;
  }));
}

// Columns for each layer, scaled so the most-changed layer is full height.
function showLayers(values) {
  const known = values.filter(v => v != null);
  const top = Math.max(0, ...known);
  $("layersBlock").hidden = known.length < 2 || top <= 0;
  $("layers").replaceChildren(...values.map((v, i) => {
    const col = el("div", "col" + (v == null ? " gap" : ""));
    col.style.height = v == null ? "100%" : Math.max(2, Math.sqrt(v / top) * 100).toFixed(1) + "%";
    col.title = v == null ? `layer ${i}: not sampled` : `layer ${i}: ${(v * 100).toFixed(2)}% change`;
    return col;
  }));
}

function showFacts(r) {
  const evidence = el("ul");
  r.evidence  // the classifier's odds already have their own bars
    .filter(e => !e.startsWith("learned classifier"))
    .forEach(e => evidence.append(el("li", "", e)));
  const total = r.model_bytes ? ` of ${size(r.model_bytes)}` : "";
  const rows = [
    ["Compared with", document.createTextNode(r.base)],
    ["Confidence", document.createTextNode(confidence(r))],
    ["Model card says", document.createTextNode(r.claimed || "—")],
    ["Measured", evidence],
    ["Read", document.createTextNode(`${size(r.bytes_read)}${total} in ${r.seconds}s`)],
  ];
  $("kv").replaceChildren(...rows.flatMap(([k, v]) => { const s = el("span"); s.append(v); return [el("span", "", k), s]; }));
}

function toggleDetails() {
  const open = $("details").hidden;
  $("details").hidden = !open;
  $("more").setAttribute("aria-expanded", String(open));
  $("more").textContent = open ? "Hide details" : "See details";
}

function highlight(model) {
  document.querySelectorAll(".ex").forEach(b => b.classList.toggle("on", b.dataset.id === model));
}

// An example picked from the links leaves the input empty: the page says it's an example.
async function check(model, picked = false) {
  model = model.trim();
  if (!model) return;
  $("q").value = picked ? "" : model;
  highlight(model);
  history.replaceState(null, "", "?model=" + encodeURIComponent(model));
  const known = EXAMPLES.find(e => e.result.model === model);
  const mine = ++turn;
  if (known) return show(known.result, true);
  busy(model);
  try {
    if (!awake) {
      await wake();
      if (mine !== turn) return;
      if (awake) busy(model);
    }
    const res = await fetch(SERVER + "/api/check?model=" + encodeURIComponent(model));
    const body = await res.json();
    if (mine !== turn) return;
    if (!res.ok) return failed(body.detail || "Something went wrong.");
    show(body);
  } catch {
    if (mine === turn) failed("The server didn't answer. Try again in a moment.");
  }
}

async function start() {
  if (!awake) wake();
  try { EXAMPLES = await (await fetch("static/examples.json")).json(); } catch { EXAMPLES = []; }
  if (EXAMPLES.length) $("examples").append(el("span", "try", "Try an example:"));
  EXAMPLES.forEach(({ name, result }) => {
    const b = el("button", "ex", name);
    b.type = "button";
    b.dataset.id = result.model;
    b.onclick = () => check(result.model, true);
    $("examples").append(b);
  });
  const asked = new URLSearchParams(location.search).get("model");
  if (asked) return check(asked);
  if (EXAMPLES.length) { highlight(EXAMPLES[0].result.model); show(EXAMPLES[0].result, true); }
}

$("more").onclick = toggleDetails;
$("form").onsubmit = e => { e.preventDefault(); check($("q").value); };
$("logo").innerHTML = narwhal.mark(26);
$("mascot").innerHTML = narwhal("inspect");
start();
