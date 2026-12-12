// FinePrint page: ask /api/check, then show the verdict. Server text is always set as text.
const EXAMPLES = [
  ["fine-tune", "HuggingFaceTB/SmolLM2-135M-Instruct"],
  ["LoRA", "Sexyparabola/smollm2-135m-tictactoe"],
  ["re-upload", "unsloth/SmolLM2-135M-Instruct"],
  ["merge", "MergekitCloud/mergekit-125"],
];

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

// "Light fine-tune (LoRA) of SmolLM2-135M" -> highlighted kind, base kept on one line
function headline(title, bad) {
  const box = $("answer");
  box.replaceChildren();
  box.className = "answer" + (bad ? " bad" : "");
  const cut = title.lastIndexOf(" of ");
  if (cut < 0) { box.append(el("span", "hl", title)); return; }
  box.append(el("span", "hl", title.slice(0, cut)), " of ", el("span", "base", title.slice(cut + 4)));
}

function busy(model) {
  $("mascot").innerHTML = narwhal("probe");
  $("answer").className = "answer busy";
  $("answer").textContent = "Reading a few MB of weights…";
  $("meaning").textContent = model;
  $("flag").textContent = "";
  $("rest").classList.add("hide");
  $("go").disabled = true;
}

function failed(message) {
  $("mascot").innerHTML = narwhal("inspect");
  $("answer").className = "answer";
  $("answer").textContent = "Couldn't check that one";
  $("meaning").textContent = message;
  $("go").disabled = false;
}

function confidence(r) {
  return r.probability == null ? r.confidence : `${r.confidence} (${Math.round(r.probability * 100)}%)`;
}

function show(r) {
  $("go").disabled = false;
  $("mascot").innerHTML = narwhal(r.pose);
  headline(r.title, r.category === "unrelated");
  $("meaning").textContent = r.explanation;
  $("flag").textContent = r.warning ? "⚠ " + r.warning : "";
  $("flag").classList.toggle("bad", r.pose === "alarmed");

  const zones = r.category === "unrelated" ? null : r.zones;
  $("where").classList.toggle("none", !zones);
  $("whereTitle").replaceChildren("Changed: ", el("b", "", r.where || "nothing"));
  $("zones").replaceChildren(...["vocabulary", "early", "middle", "late", "output"].map(z => {
    const v = zones ? zones[z] || 0 : 0;
    const d = el("div", "zone" + (v < 0.01 ? " none" : ""));
    d.style.opacity = (0.12 + 0.88 * v).toFixed(2);
    return d;
  }));

  const evidence = el("ul");
  r.evidence.forEach(e => evidence.append(el("li", "", e)));
  const total = r.model_bytes ? ` of ${size(r.model_bytes)}` : "";
  const rows = [
    ["Compared with", document.createTextNode(r.base)],
    ["Confidence", document.createTextNode(confidence(r))],
    ["Model card says", document.createTextNode(r.claimed || "—")],
    ["Evidence", evidence],
    ["Read", document.createTextNode(`${size(r.bytes_read)}${total} in ${r.seconds}s`)],
  ];
  $("kv").replaceChildren(...rows.flatMap(([k, v]) => { const s = el("span"); s.append(v); return [el("span", "", k), s]; }));
  $("rest").classList.remove("hide");
}

async function check(model) {
  model = model.trim();
  if (!model) return;
  $("q").value = model;
  document.querySelectorAll(".ex").forEach(b => b.classList.toggle("on", b.dataset.id === model));
  history.replaceState(null, "", "?model=" + encodeURIComponent(model));
  busy(model);
  try {
    const res = await fetch("/api/check?model=" + encodeURIComponent(model));
    const body = await res.json();
    if (!res.ok) return failed(body.detail || "Something went wrong.");
    show(body);
  } catch {
    failed("The server didn't answer. Try again in a moment.");
  }
}

EXAMPLES.forEach(([label, id]) => {
  const b = el("button", "ex", label);
  b.type = "button";
  b.dataset.id = id;
  b.onclick = () => check(id);
  $("examples").append(b);
});
$("form").onsubmit = e => { e.preventDefault(); check($("q").value); };
$("logo").innerHTML = narwhal.mark(26);
$("mascot").innerHTML = narwhal("inspect");

const start = new URLSearchParams(location.search).get("model");
if (start) check(start);
