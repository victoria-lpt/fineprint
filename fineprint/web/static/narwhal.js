// Tusk the narwhal: FinePrint mascot. Pure SVG, no dependencies.
// narwhal(pose, { size, viewBox, label }) -> SVG string
// poses: probe (loading) | inspect | happy | suspicious | alarmed
(function (global) {
  const C = {
    body: "#7f97b2", dark: "#6a83a1", spot: "#56708f", belly: "#eaf1f8",
    tusk: "#f5eddb", tuskLine: "#d6c7a3", ink: "#1d2330", pink: "#f3a9b6",
    water: "#cfe7f7", water2: "#b6dbf2", sonar: "#5aaee6", gold: "#f6b92f", red: "#d64545",
  };

  function tusk(glow) {
    const b1 = [93, 80], b2 = [109, 80], tip = [116, 6];
    let lines = "";
    for (let i = 1; i <= 7; i++) {
      const t = i / 8;
      const lx = b1[0] + (tip[0] - b1[0]) * t, ly = b1[1] + (tip[1] - b1[1]) * t;
      const rx = b2[0] + (tip[0] - b2[0]) * t, ry = b2[1] + (tip[1] - b2[1]) * t;
      lines += `M${lx.toFixed(1)} ${(ly + 2).toFixed(1)} L${rx.toFixed(1)} ${(ry - 3).toFixed(1)} `;
    }
    return `${glow || ""}<path d="M${b1} L${tip} L${b2} Z" fill="${C.tusk}" stroke="${C.tuskLine}" stroke-width="1.6" stroke-linejoin="round"/>
      <path d="${lines}" stroke="${C.tuskLine}" stroke-width="1.6" stroke-linecap="round"/>`;
  }

  function flipper(x, y, rot) {
    return `<ellipse cx="${x}" cy="${y}" rx="17" ry="9" fill="${C.dark}" transform="rotate(${rot} ${x} ${y})"/>`;
  }

  function eyes(pose) {
    const L = 80, R = 120, y = 118;
    if (pose === "happy")
      return `<path d="M${L - 6} ${y + 2} Q${L} ${y - 6} ${L + 6} ${y + 2} M${R - 6} ${y + 2} Q${R} ${y - 6} ${R + 6} ${y + 2}" stroke="${C.ink}" stroke-width="3.2" fill="none" stroke-linecap="round"/>`;
    if (pose === "suspicious")
      return `<path d="M${L - 6} ${y} H${L + 6}" stroke="${C.ink}" stroke-width="3.2" stroke-linecap="round"/>
        <circle cx="${R}" cy="${y}" r="4.2" fill="${C.ink}"/>
        <path d="M${R - 9} ${y - 12} L${R + 9} ${y - 16}" stroke="${C.ink}" stroke-width="3" stroke-linecap="round"/>`;
    if (pose === "alarmed")
      return [L, R].map(x => `<circle cx="${x}" cy="${y}" r="7" fill="#fff" stroke="${C.ink}" stroke-width="1.5"/><circle cx="${x}" cy="${y}" r="3" fill="${C.ink}"/>`).join("");
    const dx = pose === "inspect" || pose === "probe" ? 1.2 : 0, dy = pose === "inspect" || pose === "probe" ? -1.2 : 0;
    return [L, R].map(x => `<circle cx="${x + dx}" cy="${y + dy}" r="4.4" fill="${C.ink}"/><circle cx="${x + dx + 1.5}" cy="${y + dy - 1.5}" r="1.3" fill="#fff"/>`).join("");
  }

  function mouth(pose) {
    if (pose === "happy") return `<path d="M92 130 Q100 140 108 130 Z" fill="#b8435f"/>`;
    if (pose === "suspicious") return `<path d="M94 133 L107 130" stroke="${C.ink}" stroke-width="2.6" stroke-linecap="round"/>`;
    if (pose === "alarmed") return `<ellipse cx="100" cy="134" rx="4.5" ry="5.5" fill="#b8435f"/>`;
    return `<path d="M94 130 Q100 136 106 130" stroke="${C.ink}" stroke-width="2.6" fill="none" stroke-linecap="round"/>`;
  }

  function water() {
    return `<path d="M12 182 Q28 172 50 178 T100 178 T150 178 Q172 172 188 182 Q188 197 172 198 H28 Q12 197 12 182 Z" fill="${C.water}" opacity=".9"/>
      <path d="M18 188 q10 -4 20 0 M120 192 q12 -4 24 0" stroke="${C.water2}" stroke-width="2.5" fill="none" stroke-linecap="round"/>`;
  }

  function base(pose, fl, glow) {
    return `
      <path d="M150 160 Q182 152 190 126 Q175 139 163 135 Q174 124 171 106 Q158 127 146 150 Z" fill="${C.dark}"/>
      ${tusk(glow)}
      <ellipse cx="100" cy="126" rx="62" ry="54" fill="${C.body}"/>
      <g fill="${C.spot}" opacity=".7">
        <ellipse cx="68" cy="92" rx="6" ry="3.5"/><ellipse cx="132" cy="90" rx="5" ry="3"/>
        <ellipse cx="150" cy="110" rx="4" ry="2.5"/><ellipse cx="52" cy="112" rx="4" ry="2.5"/><ellipse cx="116" cy="80" rx="3" ry="2"/>
      </g>
      <ellipse cx="100" cy="146" rx="42" ry="32" fill="${C.belly}"/>
      ${fl}
      <ellipse cx="68" cy="129" rx="7" ry="4.5" fill="${C.pink}" opacity=".6"/>
      <ellipse cx="132" cy="129" rx="7" ry="4.5" fill="${C.pink}" opacity=".6"/>
      ${eyes(pose)}${mouth(pose)}
      ${water()}`;
  }

  const restFlippers = flipper(42, 146, -28) + flipper(158, 146, 28);

  const POSES = {
    // loading: sonar pings from the tusk tip = reading a few slices of weights
    probe() {
      const ring = d => `<circle cx="116" cy="6" r="4" fill="none" stroke="${C.sonar}" stroke-width="2.5">
          <animate attributeName="r" values="4;20" dur="1.5s" begin="${d}s" repeatCount="indefinite"/>
          <animate attributeName="opacity" values=".9;0" dur="1.5s" begin="${d}s" repeatCount="indefinite"/></circle>`;
      return `<g><animateTransform attributeName="transform" type="translate" values="0 0;0 4;0 0" dur="1.5s" repeatCount="indefinite"/>`
        + base("probe", restFlippers) + `</g>` + ring(0) + ring(.5) + ring(1);
    },
    inspect() {
      const spark = `<path d="M116 -2 l2 5 5 2 -5 2 -2 5 -2 -5 -5 -2 5 -2 Z" fill="${C.gold}"/>`;
      return base("inspect", restFlippers) + spark;
    },
    happy() {
      const s = (x, y, r) => `<path d="M${x} ${y - r} L${x + r * .3} ${y - r * .3} L${x + r} ${y} L${x + r * .3} ${y + r * .3} L${x} ${y + r} L${x - r * .3} ${y + r * .3} L${x - r} ${y} L${x - r * .3} ${y - r * .3} Z" fill="${C.gold}"/>`;
      return base("happy", flipper(40, 116, -55) + flipper(160, 116, 55)) + s(34, 60, 8) + s(170, 58, 9) + s(182, 88, 5);
    },
    suspicious() {
      return base("suspicious", flipper(42, 146, -28) + flipper(150, 128, 70))
        + `<text x="40" y="70" font-family="Inter, Arial, sans-serif" font-size="30" font-weight="800" fill="#8a93a6">?</text>`;
    },
    alarmed() {
      return base("alarmed", flipper(48, 124, -60) + flipper(152, 124, 60))
        + `<path d="M150 94 q6 9 0 13 q-6 -4 0 -13 Z" fill="#7cc4f2"/>
           <g fill="${C.red}"><rect x="162" y="22" width="8" height="26" rx="4"/><circle cx="166" cy="56" r="4.5"/></g>`;
    },
  };

  function narwhal(pose = "inspect", opts = {}) {
    const vb = opts.viewBox || "0 -10 200 210";
    const size = opts.size ? `width="${opts.size}" height="${opts.size}"` : "";
    const label = opts.label || `Tusk the narwhal, ${pose}`;
    return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="${vb}" ${size} role="img" aria-label="${label}">${(POSES[pose] || POSES.inspect)()}</svg>`;
  }
  narwhal.mark = size => narwhal("inspect", { size, viewBox: "8 -4 184 196", label: "FinePrint" });
  narwhal.poses = Object.keys(POSES);
  global.narwhal = narwhal;
  if (typeof module !== "undefined") module.exports = narwhal;
})(typeof window !== "undefined" ? window : globalThis);
