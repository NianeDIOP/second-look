// Fictional pets and their drawings. No competition photo or listing is shipped.
const BACKDROPS = ["#ffd45c", "#8ad7ee", "#ff9e8a", "#a9dfb4", "#f7b7d2"];

const PETS = [
  { id: "bruno", name: "Bruno", Type: 1, Age: 60, Breed1: 307, Gender: 1, Color1: 1, Color2: 2, MaturitySize: 3, FurLength: 1, Vaccinated: 1, Dewormed: 1, Sterilized: 1, State: 41326, PhotoAmt: 1, line: "Walks nicely on a lead and naps under the table.", art: { fur: "#3b3230", mark: "#a8673c", ear: "flop" } },
  { id: "mochi", name: "Mochi", Type: 2, Age: 2, Breed1: 266, Gender: 2, Color1: 3, Color2: 7, MaturitySize: 1, FurLength: 1, Vaccinated: 2, Dewormed: 1, Sterilized: 2, State: 41401, PhotoAmt: 4, line: "Chases bottle caps, then falls asleep on them.", art: { fur: "#eba152", mark: "#fff4e3", ear: "cat", stripes: "#c97a2c" } },
  { id: "tompok", name: "Tompok", Type: 2, Age: 36, Breed1: 266, Gender: 1, Color1: 1, Color2: 7, MaturitySize: 2, FurLength: 1, Vaccinated: 1, Dewormed: 1, Sterilized: 1, State: 41327, PhotoAmt: 2, line: "Shy on day one, on your lap by day five.", art: { fur: "#2f3340", mark: "#ffffff", ear: "cat" } },
  { id: "kaya", name: "Kaya", Type: 1, Age: 8, Breed1: 307, Gender: 2, Color1: 2, Color2: 5, MaturitySize: 2, FurLength: 1, Vaccinated: 1, Dewormed: 1, Sterilized: 2, State: 41326, PhotoAmt: 2, line: "Knows sit, is working on stay.", art: { fur: "#b9783f", mark: "#f6dfbf", ear: "point" } },
  { id: "salji", name: "Salji", Type: 1, Age: 30, Breed1: 307, Gender: 2, Color1: 7, Color2: 0, MaturitySize: 2, FurLength: 2, Vaccinated: 1, Dewormed: 1, Sterilized: 1, State: 41336, PhotoAmt: 1, line: "Gentle with children and fond of rain.", art: { fur: "#f4efe6", mark: "#ffffff", ear: "flop" } },
  { id: "abu", name: "Abu", Type: 2, Age: 14, Breed1: 265, Gender: 1, Color1: 6, Color2: 0, MaturitySize: 2, FurLength: 2, Vaccinated: 1, Dewormed: 1, Sterilized: 1, State: 41330, PhotoAmt: 3, line: "Talks back when you ask about his day.", art: { fur: "#8a93a3", mark: "#c9d0da", ear: "cat", stripes: "#68707f" } },
  { id: "koko", name: "Koko", Type: 1, Age: 4, Breed1: 307, Gender: 1, Color1: 2, Color2: 7, MaturitySize: 2, FurLength: 1, Vaccinated: 2, Dewormed: 1, Sterilized: 2, State: 41332, PhotoAmt: 3, line: "Carries one shoe around, never a pair.", art: { fur: "#80502f", mark: "#fff3e2", ear: "flop" } },
].map((p, i) => ({ Breed2: 0, Color3: 0, Health: 1, Quantity: 1, Fee: 0, VideoAmt: 0, no_name: 0, sample: true, bg: BACKDROPS[i % BACKDROPS.length], ...p }));

// Studio portrait. Light comes from the top left.
function portrait(p) {
  const { fur, mark, ear, stripes } = p.art, id = "c" + p.id, cat = ear === "cat";
  const pale = fur === "#f4efe6", line = pale ? "#b9ab98" : "#1d1a20";
  const head = "M200 92 Q292 92 292 184 Q292 266 200 270 Q108 266 108 184 Q108 92 200 92Z";
  const body = "M84 400 Q92 268 200 258 Q308 268 316 400Z";
  const flopShape = "M134 104 Q74 92 66 168 Q62 232 96 246 Q124 240 126 190Z M266 104 Q326 92 334 168 Q338 232 304 246 Q276 240 274 190Z";
  const upright = {
    cat: `<path d="M112 168 L104 62 Q108 50 120 60 L184 112Z M288 168 L296 62 Q292 50 280 60 L216 112Z" fill="${fur}"/><path d="M122 138 L120 84 L156 114Z M278 138 L280 84 L244 114Z" fill="#f0a3a0"/>`,
    point: `<path d="M118 160 Q92 90 112 44 Q160 66 180 116Z M282 160 Q308 90 288 44 Q240 66 220 116Z" fill="${fur}"/><path d="M128 134 Q112 96 120 70 Q148 88 158 114Z M272 134 Q288 96 280 70 Q252 88 242 114Z" fill="${mark}" opacity=".75"/>`,
    flop: "",
  }[ear];
  const flop = ear === "flop" ? `<path d="${flopShape}" fill="${fur}"/><path d="${flopShape}" fill="#000" opacity="${pale ? .13 : .22}"/>` : "";
  const face = cat ? "M200 150 Q214 190 262 214 Q262 280 200 280 Q138 280 138 214 Q186 190 200 150Z" : "M200 84 Q222 150 238 196 Q262 280 200 280 Q138 280 162 196 Q178 150 200 84Z";
  const eyes = cat
    ? `<ellipse cx="160" cy="184" rx="17" ry="18" fill="#c5dd6b"/><ellipse cx="240" cy="184" rx="17" ry="18" fill="#c5dd6b"/><ellipse cx="160" cy="185" rx="8" ry="15" fill="#16131a"/><ellipse cx="240" cy="185" rx="8" ry="15" fill="#16131a"/>`
    : `<circle cx="158" cy="180" r="17" fill="#fff" opacity=".16"/><circle cx="242" cy="180" r="17" fill="#fff" opacity=".16"/><circle cx="158" cy="180" r="14" fill="#16131a"/><circle cx="242" cy="180" r="14" fill="#16131a"/>`;
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 400" width="1200" height="1200">
<defs><clipPath id="${id}"><path d="${head}"/></clipPath><clipPath id="${id}b"><path d="${body}"/></clipPath></defs>
<rect width="400" height="400" fill="${p.bg}"/><path d="M0 0H400V300Q300 250 0 330Z" fill="#fff" opacity=".2"/><path d="M220 400Q340 250 400 270V400Z" fill="#000" opacity=".09"/>
<path d="${body}" fill="${fur}"/><g clip-path="url(#${id}b)"><path d="M156 262 Q200 400 252 262 L258 420 H146Z" fill="${mark}"/><path d="M236 250 Q262 330 240 410 H330 V250Z" fill="#000" opacity=".14"/></g>
${upright}<path d="${head}" fill="${fur}"/>
<g clip-path="url(#${id})"><path d="${face}" fill="${mark}"/>
${stripes ? `<path d="M200 92V134M176 96L182 128M224 96L218 128M106 186L140 192M106 208L140 208M294 186L260 192M294 208L260 208" stroke="${stripes}" stroke-width="9" stroke-linecap="round"/>` : ""}
<path d="M246 80 Q300 180 222 284 H310 V80Z" fill="#000" opacity=".12"/></g>${flop}
<path d="M112 262 Q200 306 288 262 L284 288 Q200 330 116 288Z" fill="#d7352c"/><circle cx="200" cy="318" r="15" fill="#ffd45c"/><circle cx="196" cy="314" r="5" fill="#fff" opacity=".7"/>
${eyes}<circle cx="154" cy="175" r="5" fill="#fff"/><circle cx="236" cy="175" r="5" fill="#fff"/>
${cat ? `<path d="M190 212H210L200 223Z" fill="#e0787a"/>` : `<path d="M180 210 Q200 198 220 210 Q218 230 200 233 Q182 230 180 210Z" fill="#16131a"/><ellipse cx="193" cy="211" rx="6" ry="3" fill="#fff" opacity=".5"/>`}
<path d="M200 ${cat ? 223 : 233}V240M200 240Q188 254 174 244M200 240Q212 254 226 244" fill="none" stroke="${line}" stroke-width="4" stroke-linecap="round"/>
${cat ? `<path d="M148 226L92 216M148 234L94 240M252 226L308 216M252 234L306 240" stroke="#fff" stroke-width="2.5" opacity=".85" stroke-linecap="round"/>` : ""}</svg>`;
}
const portraitURL = p => "data:image/svg+xml;charset=utf-8," + encodeURIComponent(portrait(p));
