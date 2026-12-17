// Screens, simulated checkout and ledger.
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const usd = cents => "US$" + (cents / 100).toFixed(2);
const pct = p => Math.round(p * 100) + "%";

// ---------------------------------------------------------------- settings
const PRICE = 300;                           // cents
const FEE = { rate: 0.029, fixed: 30 };      // assumed card fee, to confirm with the provider
const SHELTER_SHARE = 0.8;                   // of what is left of the pack price after the fee
const DAILY_LIMIT = 20;                      // payments per browser per day

const STATES = { 41336: "Johor", 41325: "Kedah", 41367: "Kelantan", 41401: "Kuala Lumpur", 41415: "Labuan", 41324: "Melaka", 41332: "Negeri Sembilan", 41335: "Pahang", 41330: "Perak", 41380: "Perlis", 41327: "Pulau Pinang", 41345: "Sabah", 41342: "Sarawak", 41326: "Selangor", 41361: "Terengganu" };
const COLORS = { 1: "Black", 2: "Brown", 3: "Golden", 4: "Yellow", 5: "Cream", 6: "Gray", 7: "White" };
const YESNO = [[1, "Yes"], [2, "No"], [3, "Not sure"]];

const KIND = { 1: "dog", 2: "cat" };

// ---------------------------------------------------------------- saved state
const KEY = "second-look-v1";
let db = { pets: [], tx: [] };
try {
  const saved = JSON.parse(localStorage.getItem(KEY));
  if (Array.isArray(saved?.pets) && Array.isArray(saved?.tx)) db = saved;
} catch { /* private mode or damaged data: start fresh */ }
function save() {
  try { localStorage.setItem(KEY, JSON.stringify(db)); return true; } catch { return false; }
}

const allPets = () => [...db.pets, ...PETS];
const findPet = id => allPets().find(p => p.id === id) || (draft.id === id ? draft : null);
const funded = id => db.tx.find(t => t.petId === id);
const picture = p => p.photo || portraitURL(p);
const estimate = p => p.risk ?? Model.predict(p, "average");

function ageText(m) {
  if (m < 1) return "Under 1 month";
  if (m < 12) return m + (m === 1 ? " month" : " months");
  const y = Math.floor(m / 12);
  return y + (y === 1 ? " year" : " years");
}
function petFacts(p) {
  const kind = p.Type === 1 ? "dog" : "cat";
  return [ageText(p.Age), p.Quantity > 1 ? `group of ${p.Quantity} ${kind}s` : [{ 1: "male", 2: "female" }[p.Gender], kind].filter(Boolean).join(" "), STATES[p.State]].join(", ");
}

// ---------------------------------------------------------------- wall
let filter = 0;

function meter(p) {
  const base = Model.data.base_rate;
  return `<div class="meter"><div class="track"><i style="width:${pct(p)}"></i><b style="left:${pct(base)}"></b></div><span>The line marks the average, ${pct(base)}</span></div>`;
}

function renderWall() {
  const pets = allPets().map(p => ({ p, risk: estimate(p), paid: funded(p.id) })).sort((a, b) => !!a.paid - !!b.paid || b.risk - a.risk);
  const [{ p, risk, paid }] = pets;
  $("feature").innerHTML = `<div class="pic"><img src="${esc(picture(p))}" alt="${esc(p.name)}"></div><div class="txt">
    <h1>${paid ? "Every pet has a pack" : `Give ${esc(p.name)} a better first photo`}</h1>
    <p>${esc(petFacts(p))}. ${esc(p.line || "")}</p>
    <div class="numrow"><b class="num">${pct(risk)}</b><span>estimated chance of still waiting for a home after 100 days</span></div>${meter(risk)}
    <p>A photo pack turns the photos a rescuer already has into a clean profile photo, a poster and two posts to share.</p>
    ${paid ? `<button data-pack="${esc(p.id)}">See the pack</button>` : `<button class="go" data-give="${esc(p.id)}">Give a pack, ${usd(PRICE)}</button>`}</div>`;
  const rest = pets.slice(1).filter(x => !filter || x.p.Type === filter);
  $("wall").innerHTML = rest.map(({ p, risk, paid }) => `<article><img src="${esc(picture(p))}" alt="${esc(p.name)}" loading="lazy"><h3>${esc(p.name)}</h3>
    <p>${esc(petFacts(p))}<br>${paid ? `<span class="done">Pack given by ${esc(paid.from)}</span>` : `<span class="est">${pct(risk)} chance of a long wait</span>`}</p>
    ${paid ? `<button data-pack="${esc(p.id)}" aria-label="See the pack for ${esc(p.name)}">See the pack</button>` : `<button data-give="${esc(p.id)}" aria-label="Give a pack to ${esc(p.name)}">Give a pack</button>`}</article>`).join("") || "<p>No other pets here yet.</p>";
}

// ---------------------------------------------------------------- checkup
let photos = [];  // { url, img, emb, animal, focus, notes }
let draft = { id: "draft", name: "", bg: BACKDROPS[1] };
let chosen = 0;

const opt = (list, sel) => list.map(([v, t]) => `<option value="${v}"${+v === sel ? " selected" : ""}>${esc(t)}</option>`).join("");
const select = (id, label, list, sel) => `<label>${label}<select id="f_${id}">${opt(list, sel)}</select></label>`;
const number = (id, label, val, max) => `<label>${label}<input id="f_${id}" type="number" inputmode="numeric" min="${id === "Quantity" ? 1 : 0}" max="${max}" step="1" value="${val}"></label>`;
const pairs = o => Object.entries(o);

function buildForm() {
  $("mainFields").innerHTML = `<label>Name<input id="f_name" maxlength="24" autocomplete="off"></label>` +
    select("Type", "Animal", [[1, "Dog"], [2, "Cat"]], 1) + number("Age", "Age in months", 12, 255) +
    select("Gender", "Sex", [[1, "Male"], [2, "Female"], [3, "Mixed group"]], 1) +
    select("Breed1", "Breed", [], 0) + select("State", "State", pairs(STATES), 41326) +
    `<label class="wide">One line about them, for the poster<input id="f_line" maxlength="90" autocomplete="off"></label>`;
  $("moreFields").innerHTML = select("Breed2", "Second breed", [], 0) + select("Color1", "Main colour", pairs(COLORS), 2) +
    select("Color2", "Second colour", [[0, "None"], ...pairs(COLORS)], 0) + select("Color3", "Third colour", [[0, "None"], ...pairs(COLORS)], 0) +
    select("MaturitySize", "Adult size", [[1, "Small"], [2, "Medium"], [3, "Large"], [4, "Extra large"]], 2) +
    select("FurLength", "Fur", [[1, "Short"], [2, "Medium"], [3, "Long"]], 1) +
    select("Vaccinated", "Vaccinated", YESNO, 1) + select("Dewormed", "Dewormed", YESNO, 1) + select("Sterilized", "Sterilised", YESNO, 1) +
    select("Health", "Health", [[1, "Healthy"], [2, "Minor injury"], [3, "Serious injury"]], 1) +
    number("Quantity", "Animals in the listing", 1, 20) + number("Fee", "Adoption fee in RM", 0, 3000) + number("VideoAmt", "Videos", 0, 8);
  fillBreeds();
}

function fillBreeds() {
  const list = Model.data.breeds[$("f_Type").value];
  $("f_Breed1").innerHTML = opt(list, $("f_Type").value === "1" ? 307 : 266);
  $("f_Breed2").innerHTML = opt([[0, "None"], ...list], 0);
}

function readForm() {
  const f = {};
  for (const el of $("form").querySelectorAll("[id^=f_]")) {
    const k = el.id.slice(2);
    if (k === "name" || k === "line") { f[k] = el.value.trim(); continue; }
    const v = el.value === "" ? NaN : +el.value;
    const ok = el.tagName === "SELECT" || (Number.isInteger(v) && v >= +el.min && v <= +el.max);
    el.setAttribute("aria-invalid", !ok);
    f[k] = ok ? v : NaN;
  }
  f.valid = !$("form").querySelector("[aria-invalid=true]");
  f.no_name = +!f.name;
  f.PhotoAmt = photos.length;
  return f;
}

function renderCheck() {
  const f = readForm();
  if (!f.valid) {
    $("result").innerHTML = "<h2>Check the numbers</h2><p>One of the fields outlined in red is empty or out of range.</p>";
    return;
  }
  const each = photos.map(p => Model.predict(f, p.emb));
  const order = each.map((r, i) => i).sort((a, b) => (photos[b].animal > 0.1) - (photos[a].animal > 0.1) || each[a] - each[b]);
  chosen = order[0] ?? 0;
  const risk = photos.length ? each[chosen] : Model.predict(f, null);
  const close = order.length > 1 && Math.abs(each[order[1]] - each[chosen]) < 0.02;

  $("thumbs").innerHTML = photos.map((p, i) => {
    const notes = [i === chosen && photos.length > 1 ? "<b>Use this first</b>" : "", p.animal > 0.1 ? "" : "No dog or cat found", p.looks && p.looks !== f.Type ? `Looks like a ${KIND[p.looks]}` : "", ...p.notes].filter(Boolean);
    return `<figure class="${i === chosen ? "best" : ""}"><img src="${p.url}" alt="Photo ${i + 1}"><figcaption>${notes.join("<br>") || "Looks fine"}</figcaption><button type="button" class="plain" data-drop="${i}" aria-label="Remove photo ${i + 1}">Remove</button></figure>`;
  }).join("");

  const wrong = photos.length && photos[chosen].looks && photos[chosen].looks !== f.Type;
  const reused = photos.length && db.pets.some(p => p.print && Model.samePhoto(p.print, photos[chosen].print));
  const tips = [];
  if (wrong) tips.push(`The photo looks like a ${KIND[photos[chosen].looks]}, but the form says ${KIND[f.Type]}. Check the animal type.`);
  if (!photos.length) tips.push("Add a photo. In past listings without one, 63 in 100 were still waiting after 100 days.");
  else if (photos.length < 5) tips.push(`Add ${5 - photos.length} more. Listings with five or more photos waited less often, though part of that comes from who posts them.`);
  if (photos.length > 1 && chosen > 0) tips.push(`Put photo ${chosen + 1} first.${close ? " It is a close call, so pick another if you prefer it." : ""}`);
  if (photos.some(p => p.notes.length)) tips.push("Retake the photos marked dark, blurry or small. Daylight and eye level work well.");
  if (f.no_name) tips.push("Give your pet a name.");
  if ([f.Vaccinated, f.Dewormed, f.Sterilized].includes(3)) tips.push("Find out the health details marked not sure, since adopters will ask.");

  draft = { ...f, id: "draft", name: f.name || "This pet", bg: BACKDROPS[f.Type], risk, photo: photos[chosen]?.url, focus: photos[chosen]?.focus, print: photos[chosen]?.print };
  delete draft.valid;
  const usable = photos.length && photos[chosen].animal > 0.1 && !reused;
  $("result").innerHTML = `<h2>${esc(draft.name)}</h2><div class="numrow"><b class="num">${pct(risk)}</b><span>estimated chance of still waiting after 100 days</span></div>${meter(risk)}
    <p>Higher than ${Model.percentile(risk)}% of past listings.</p>
    ${tips.length ? `<h3>What you can do for free</h3><ul>${tips.map(t => `<li>${esc(t)}</li>`).join("")}</ul>` : ""}
    <h3>Photo pack, ${usd(PRICE)}</h3><p>Cropped profile photo, poster, square post and story. Rescuers can ask a donor to pay for it.</p>
    <div class="acts">${usable ? `<button data-pack="draft">Preview</button><button class="go" data-give="draft">Buy the pack</button><button data-list>Ask a donor</button>` : `<p class="small">${reused ? "This photo is already used by another pet on the wall." : photos.length ? "We could not find a dog or cat in these photos. Try a clearer one." : "Add a photo to see a preview."}</p>`}</div>
    <p class="small">The estimate compares this listing with similar past ones. A pack does not guarantee a faster adoption.</p>`;
}

const loadImage = src => new Promise((ok, fail) => {
  const img = new Image();
  img.onload = () => ok(img);
  img.onerror = () => fail(new Error("unreadable image"));
  img.src = src;
});

// Keep a copy of at most 1400 px: enough for the poster, light enough to store.
async function shrink(file) {
  const url = URL.createObjectURL(file);
  try {
    const img = await loadImage(url), k = Math.min(1, 1400 / Math.max(img.naturalWidth, img.naturalHeight));
    const c = document.createElement("canvas");
    c.width = Math.round(img.naturalWidth * k); c.height = Math.round(img.naturalHeight * k);
    const g = c.getContext("2d");
    g.fillStyle = "#fff"; g.fillRect(0, 0, c.width, c.height);
    g.imageSmoothingQuality = "high";
    g.drawImage(img, 0, 0, c.width, c.height);
    return c.toDataURL("image/jpeg", 0.9);
  } finally { URL.revokeObjectURL(url); }
}

let adding = false;
async function addPhotos(files) {
  if (adding) return;
  const list = [...files], msg = $("photoMsg"), problems = [];
  if (!list.length) return;
  adding = true;
  try {
    msg.textContent = "Loading the photo model, first time only";
    await Model.loadVision(p => { msg.textContent = `Loading the photo model, first time only: ${pct(p)}`; });
    for (const [i, file] of list.entries()) {
      if (photos.length >= 10) { problems.push("Only the first 10 photos were kept."); break; }
      msg.textContent = `Looking at photo ${i + 1} of ${list.length}`;
      try {
        const url = await shrink(file);
        if (photos.some(p => p.url === url)) { problems.push(`${file.name} is already here.`); continue; }
        const img = await loadImage(url);
        photos.push({ url, ...await Model.analyse(img) });
        renderCheck();
      } catch { problems.push(`${file.name} could not be read.`); }
    }
    msg.textContent = problems.join(" ");
  } catch {
    msg.textContent = "The photo model could not load. Check your connection and try again.";
  } finally { adding = false; $("files").value = ""; }
}

function listDraft() {
  const pet = { ...draft, id: "u" + crypto.randomUUID() };
  db.pets.unshift(pet);
  if (!save()) {
    db.pets.shift();
    $("photoMsg").textContent = "This browser has no room left to save the pet. Remove some data on the money page and try again.";
    return null;
  }
  return pet;
}

function resetDraft() {
  photos = [];
  $("form").reset();
  fillBreeds();
  renderCheck();
}

// ---------------------------------------------------------------- simulated payment
function splitMoney(extra) {
  const total = PRICE + extra, fee = Math.round(total * FEE.rate) + FEE.fixed;
  const petfinder = Math.round((PRICE - fee) * (1 - SHELTER_SHARE));
  return { total, fee, petfinder, shelters: total - fee - petfinder };
}

function openPay(id) {
  const own = id === "draft", pet = findPet(id), box = $("pay");
  if (!pet || funded(id)) return;
  box.innerHTML = `<div><h2 id="payTitle">Photo pack for ${esc(pet.name)}</h2><p>Simulated payment. No card is asked for and no money moves.</p>
    <label>Your name on the pack<input id="payName" maxlength="30" placeholder="Anonymous" autocomplete="off"></label>
    <label style="display:block;margin-top:14px">Extra gift for shelters<select id="payExtra"><option value="0">None</option><option value="200">US$2.00</option><option value="500">US$5.00</option><option value="1000">US$10.00</option></select></label>
    <dl id="paySum"></dl><p class="small">The card fee is an assumption of 2.9% plus US$0.30. The split is a proposal, not an agreement with PetFinder.my.</p><p id="payErr" class="msg" role="alert"></p>
    <div class="acts"><button class="go" id="payGo">Simulate payment</button><button data-close>Cancel</button></div></div>`;
  const show = () => {
    const s = splitMoney(+$("payExtra").value);
    $("paySum").innerHTML = `<dt>Shelters and rescuers</dt><dd>${usd(s.shelters)}</dd><dt>PetFinder.my</dt><dd>${usd(s.petfinder)}</dd><dt>Card fee</dt><dd>${usd(s.fee)}</dd><dt class="sum">Total</dt><dd class="sum">${usd(s.total)}</dd>`;
  };
  $("payExtra").onchange = show;
  show();
  $("payGo").onclick = () => {
    $("payGo").disabled = true; // a double click must not pay twice
    const today = new Date().toDateString();
    if (db.tx.filter(t => new Date(t.at).toDateString() === today).length >= DAILY_LIMIT) {
      $("payErr").textContent = `This demo accepts ${DAILY_LIMIT} payments a day per browser.`;
      return;
    }
    let target = pet;
    if (own) {
      target = listDraft();
      if (!target) { $("payErr").textContent = "This browser has no room left to save the pet."; return; }
    }
    if (funded(target.id)) return;
    db.tx.unshift({
      id: "SL-" + crypto.randomUUID().slice(0, 8).toUpperCase(), petId: target.id, pet: target.name,
      from: $("payName").value.trim() || "Anonymous", at: Date.now(), ...splitMoney(+$("payExtra").value),
    });
    save();
    if (own) resetDraft();
    box.close();
    render();
    openPack(target.id);
  };
  box.showModal();
}

// ---------------------------------------------------------------- pack viewer
async function openPack(id) {
  const pet = findPet(id), box = $("pack");
  if (!pet) return;
  const paid = funded(id), img = await loadImage(picture(pet));
  const view = { kind: "profile", focus: { ...(pet.focus || { x: 0.5, y: 0.47 }) }, zoom: 1, light: !pet.sample, locked: !paid };
  box.innerHTML = `<div><h2 id="packTitle">${esc(pet.name)}'s photo pack</h2>
    <p>${paid ? `Given by ${esc(paid.from)}. Receipt ${esc(paid.id)}, ${usd(paid.total)} (simulated).` : "This is a preview. Files without the mark come with the pack."}</p>
    <div class="packgrid"><div class="stage"><canvas id="packCanvas" role="img"></canvas></div><div class="opts">
    ${pairs(Pack.KINDS).map(([k, v]) => `<button data-kind="${k}" aria-pressed="${k === "profile"}">${v.label}<small>${v.hint}</small></button>`).join("")}
    <label>Zoom<input type="range" id="packZoom" min="1" max="2" step="0.05" value="1"></label>
    <label>Left to right<input type="range" id="packX" min="0" max="1" step="0.01" value="${view.focus.x}"></label>
    <label>Top to bottom<input type="range" id="packY" min="0" max="1" step="0.01" value="${view.focus.y}"></label>
    <label class="chk"><input type="checkbox" id="packLight"${view.light ? " checked" : ""}>Improve the light</label></div></div>
    <p class="small" style="margin-top:14px">Only the crop and the light change. The animal is never retouched.</p>
    <div class="acts">${paid ? `<button class="go" id="packSave">Download this image</button>` : `<button class="go" data-give="${esc(id)}">${id === "draft" ? "Buy" : "Give"} the pack, ${usd(PRICE)}</button>`}<button data-close>Close</button></div></div>`;
  const canvas = $("packCanvas");
  let busy = false, again = false;
  const draw = async () => { // one drawing at a time, always ending on the latest settings
    if (busy) { again = true; return; }
    busy = true;
    do { again = false; await Pack.draw(canvas, view.kind, pet, img, view); } while (again);
    canvas.setAttribute("aria-label", `${Pack.KINDS[view.kind].label} of ${pet.name}`);
    busy = false;
  };
  for (const b of box.querySelectorAll("[data-kind]")) b.onclick = () => {
    view.kind = b.dataset.kind;
    box.querySelectorAll("[data-kind]").forEach(x => x.setAttribute("aria-pressed", x === b));
    draw();
  };
  $("packZoom").oninput = e => { view.zoom = +e.target.value; draw(); };
  $("packX").oninput = e => { view.focus.x = +e.target.value; draw(); };
  $("packY").oninput = e => { view.focus.y = +e.target.value; draw(); };
  $("packLight").onchange = e => { view.light = e.target.checked; draw(); };
  if (paid) $("packSave").onclick = () => canvas.toBlob(b => download(b, `${pet.name.replace(/[^\w-]+/g, "_")}-${view.kind}.jpg`), "image/jpeg", 0.93);
  await draw();
  if (!box.open) box.showModal();
}

function download(blob, name) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}

// ---------------------------------------------------------------- ledger
function renderLedger() {
  const sum = k => db.tx.reduce((s, t) => s + t[k], 0), total = sum("total");
  const parts = [["shelters", "Shelters and rescuers", "k1"], ["petfinder", "PetFinder.my", "k2"], ["fee", "Card fees", "k3"]];
  $("ledger").innerHTML = `<h1>Where money goes</h1><p class="lead">Every simulated payment made in this browser, down to the cent.</p>` + (total ? `
    <div class="totals"><div><b>${usd(total)}</b>Given in ${db.tx.length} ${db.tx.length === 1 ? "payment" : "payments"}</div>${parts.map(([k, t, c]) => `<div><b>${usd(sum(k))}</b><span class="dot ${c}"></span>${t}</div>`).join("")}</div>
    <div class="split" aria-hidden="true">${parts.map(([k, , c]) => `<i class="${c}" style="width:${100 * sum(k) / total}%"></i>`).join("")}</div>
    <div class="scroll"><table><thead><tr><th>Pet</th><th>From</th><th class="hide">Date</th><th class="hide">Receipt</th><th class="r">Shelters</th><th class="r">Total</th></tr></thead><tbody>
    ${db.tx.map(t => `<tr><td>${esc(t.pet)}</td><td>${esc(t.from)}</td><td class="hide">${new Date(t.at).toLocaleDateString("en-GB")}</td><td class="hide">${esc(t.id)}</td><td class="r">${usd(t.shelters)}</td><td class="r">${usd(t.total)}</td></tr>`).join("")}</tbody></table></div>
    <div class="acts" style="margin-top:22px"><button id="csv">Download as CSV</button></div>` :
    `<div class="empty"><h2>No payments yet</h2><p style="margin-top:10px">Give a pack to a pet and the split will appear here.</p><a href="#help">See pets to help</a></div>`) +
    (db.tx.length || db.pets.length ? `<button class="plain" id="clear" style="margin-top:12px">Clear demo data</button>` : "") +
    `<h2 style="margin:34px 0 10px">What stops abuse</h2><p style="max-width:70ch">Each pet can receive one pack, a photo must show a dog or cat and cannot be reused for another pet, and each browser is limited to ${DAILY_LIMIT} payments a day. These checks run in the browser, so they only illustrate the idea. A real launch would repeat them on the payment provider's side.</p>`;
  if ($("csv")) $("csv").onclick = () => {
    // quotes are doubled and formulas defused, since names are free text
    const cell = v => `"${String(v).replace(/^[=+\-@\t\r]/, "'$&").replace(/"/g, '""')}"`;
    const rows = [["receipt", "date", "pet", "from", "total_usd", "shelters_usd", "petfinder_usd", "card_fee_usd"],
      ...db.tx.map(t => [t.id, new Date(t.at).toISOString(), t.pet, t.from, ...[t.total, t.shelters, t.petfinder, t.fee].map(c => (c / 100).toFixed(2))])];
    download(new Blob([rows.map(r => r.map(cell).join(",")).join("\r\n")], { type: "text/csv" }), "second-look-ledger.csv");
  };
  if ($("clear")) $("clear").onclick = () => {
    $("ask").innerHTML = `<div><h2 id="askTitle">Clear demo data?</h2><p>This removes the simulated payments and the pets you added in this browser.</p><div class="acts"><button class="go" id="yes">Clear data</button><button data-close>Keep it</button></div></div>`;
    $("yes").onclick = () => { db = { pets: [], tx: [] }; save(); $("ask").close(); render(); };
    $("ask").showModal();
  };
}

// ---------------------------------------------------------------- wiring
function render() { renderWall(); renderLedger(); }

function route() {
  const page = ["help", "check", "money"].includes(location.hash.slice(1)) ? location.hash.slice(1) : "help";
  for (const s of document.querySelectorAll("main>section")) s.hidden = s.id !== page;
  for (const a of document.querySelectorAll("nav a")) a.hash === "#" + page ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current");
  scrollTo(0, 0);
}

document.addEventListener("click", e => {
  const b = e.target.closest("button");
  if (!b) return;
  const d = b.dataset;
  if ("close" in d) b.closest("dialog").close();
  else if (d.give) { $("pack").close(); openPay(d.give); }
  else if (d.pack) openPack(d.pack);
  else if (d.drop) { photos.splice(+d.drop, 1); renderCheck(); }
  else if ("list" in d) { if (listDraft()) { resetDraft(); render(); location.hash = "help"; } }
  else if (d.filter) {
    filter = +d.filter;
    document.querySelectorAll("[data-filter]").forEach(x => x.setAttribute("aria-pressed", x === b));
    renderWall();
  }
});

(async () => {
  try { await Model.load(); } catch {
    $("feature").innerHTML = `<div class="inner"><h1>The model could not load</h1><p>Open this page through a web server, for example with <code>python tools/serve_app.py</code>.</p></div>`;
    return;
  }
  buildForm();
  $("form").addEventListener("submit", e => e.preventDefault());
  $("form").addEventListener("input", e => {
    if (e.target.id === "files") return;
    if (e.target.id === "f_Type") fillBreeds();
    renderCheck();
  });
  $("files").onchange = e => addPhotos(e.target.files);
  for (const t of ["dragenter", "dragover", "dragleave", "drop"]) $("drop").addEventListener(t, e => {
    e.preventDefault();
    $("drop").classList.toggle("over", t === "dragenter" || t === "dragover");
    if (t === "drop") addPhotos(e.dataTransfer.files);
  });
  render();
  renderCheck();
  addEventListener("hashchange", route);
  route();
})();
