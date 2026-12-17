// Risk model in plain JavaScript. Everything runs on the visitor's device:
// photos are never uploaded.
const Model = (() => {
  let risk, session;

  async function load() {
    risk = await (await fetch("models/risk.json")).json();
    return risk;
  }

  // The vision part (~34 MB with its runtime) is only fetched when someone adds a photo.
  let visionReady;
  function loadVision(onProgress) {
    visionReady ??= startVision(onProgress).catch(e => { visionReady = null; throw e; });
    return visionReady;
  }

  async function startVision(onProgress) {
    if (!window.ort) await new Promise((ok, fail) => {
      const s = document.createElement("script");
      s.src = "vendor/ort.wasm.min.js";
      s.onload = ok;
      s.onerror = () => { s.remove(); fail(new Error("runtime not found")); };
      document.head.append(s);
    });
    ort.env.logLevel = "error";
    ort.env.wasm.wasmPaths = new URL("vendor/", document.baseURI).href;
    ort.env.wasm.numThreads = 1; // threads need special server headers, static hosts rarely set them
    const res = await fetch("models/vision.onnx");
    if (!res.ok) throw new Error("photo model not found");
    const total = +res.headers.get("Content-Length") || 21.7e6;
    const chunks = [];
    let got = 0;
    for (const reader = res.body.getReader(); ;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      got += value.length;
      onProgress?.(Math.min(1, got / total));
    }
    const bytes = new Uint8Array(await new Blob(chunks).arrayBuffer());
    session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
  }

  // Same preprocessing as training: short side to 256, centre crop 224.
  function toTensor(img) {
    const w = img.naturalWidth, h = img.naturalHeight, scale = 256 / Math.min(w, h);
    const c = document.createElement("canvas");
    c.width = Math.round(w * scale);
    c.height = Math.round(h * scale);
    const g = c.getContext("2d", { willReadFrequently: true });
    g.imageSmoothingQuality = "high";
    g.drawImage(img, 0, 0, c.width, c.height);
    const px = g.getImageData(Math.round((c.width - 224) / 2), Math.round((c.height - 224) / 2), 224, 224).data;
    const out = new Float32Array(3 * 224 * 224);
    for (let i = 0; i < 224 * 224; i++)
      for (let k = 0; k < 3; k++) out[k * 224 * 224 + i] = px[4 * i + k] / 255;
    return { tensor: out, pixels: px };
  }

  // Where is the animal? Weighted centre of the activation map, in 0..1 of the full photo.
  function focusPoint(map, img) {
    const top = Math.max(...map), cut = top * 0.5;
    let sx = 0, sy = 0, sw = 0;
    if (top > 0) map.forEach((v, i) => {
      if (v < cut) return;
      sx += v * ((i % 7) + 0.5) / 7;
      sy += v * (Math.floor(i / 7) + 0.5) / 7;
      sw += v;
    });
    if (!sw) return { x: 0.5, y: 0.5 };
    const w = img.naturalWidth, h = img.naturalHeight, side = Math.min(w, h) * 224 / 256;
    return { x: ((w - side) / 2 + sx / sw * side) / w, y: ((h - side) / 2 + sy / sw * side) / h };
  }

  // Simple checks on things a person can fix with a second photo.
  function quality(px, img) {
    const n = 224, lum = new Float32Array(n * n);
    let mean = 0;
    for (let i = 0; i < lum.length; i++) mean += lum[i] = 0.299 * px[4 * i] + 0.587 * px[4 * i + 1] + 0.114 * px[4 * i + 2];
    mean /= lum.length;
    let s = 0, s2 = 0, m = 0;
    for (let y = 1; y < n - 1; y++) for (let x = 1; x < n - 1; x++) {
      const i = y * n + x, l = lum[i - 1] + lum[i + 1] + lum[i - n] + lum[i + n] - 4 * lum[i];
      s += l; s2 += l * l; m++;
    }
    const notes = [];
    if (mean < 70) notes.push("Dark");
    if (mean > 205) notes.push("Very bright");
    if (s2 / m - (s / m) ** 2 < 60) notes.push("Looks blurry");
    if (Math.min(img.naturalWidth, img.naturalHeight) < 300) notes.push("Small file");
    return notes;
  }

  // 64-bit difference hash: survives resizing and recompression, so the same
  // photo cannot easily be reused for several pets.
  function fingerprint(img) {
    const c = document.createElement("canvas");
    c.width = 9; c.height = 8;
    const g = c.getContext("2d", { willReadFrequently: true });
    g.imageSmoothingQuality = "high";
    g.drawImage(img, 0, 0, 9, 8);
    const d = g.getImageData(0, 0, 9, 8).data, at = i => d[4 * i] + 2 * d[4 * i + 1] + d[4 * i + 2];
    let bits = "";
    for (let y = 0; y < 8; y++) for (let x = 0; x < 8; x++) bits += +(at(y * 9 + x) > at(y * 9 + x + 1));
    return bits;
  }
  const samePhoto = (a, b) => [...a].filter((v, i) => v !== b[i]).length <= 4;

  // 1 = dog, 2 = cat as in the form, 0 = not sure enough to say. Kittens are
  // often taken for small dogs, so "dog" needs much stronger evidence.
  const species = (dog, cat) => dog > 0.8 && cat < 0.1 ? 1 : cat > 0.3 && dog < 0.1 ? 2 : 0;

  async function analyse(img) {
    const { tensor, pixels } = toTensor(img);
    const out = await session.run({ image: new ort.Tensor("float32", tensor, [1, 3, 224, 224]) });
    return {
      emb: Array.from(out.embedding.data),
      animal: out.p_animal.data[0] + out.p_animal.data[1],
      looks: species(...out.p_animal.data),
      print: fingerprint(img),
      focus: focusPoint(Array.from(out.animal_map.data), img),
      notes: quality(pixels, img),
    };
  }

  // photo: an embedding, null (no photo) or "average" (typical past photo)
  function vector(form, photo) {
    const f = { ...form };
    f.pure_breed = +(f.Breed2 === 0 || f.Breed2 === f.Breed1);
    f.n_colors = [f.Color1, f.Color2, f.Color3].filter(c => c > 0).length;
    f.fee_per_pet = f.Fee / f.Quantity;
    f.photos_per_pet = f.PhotoAmt / f.Quantity;
    risk.pca.forEach((row, k) => {
      let v = NaN;
      if (photo === "average") v = 0;
      else if (photo) { v = 0; for (let i = 0; i < row.length; i++) v += row[i] * (photo[i] - risk.pca_mean[i]); }
      f["img_" + k] = v;
    });
    return risk.features.map(name => {
      const cats = risk.cats[name];
      if (!cats) return f[name];
      const code = cats.indexOf(f[name]);
      return code < 0 ? NaN : code;
    });
  }

  function predict(form, photo) {
    const x = vector(form, photo);
    let sum = 0;
    for (const tree of risk.trees) {
      let node = tree[0];
      while (node.length > 1) {
        const [feat, isCat, thr, left, right, nanLeft] = node, v = x[feat];
        const goLeft = Number.isNaN(v) ? nanLeft : isCat ? thr.includes(v) : v <= thr;
        node = tree[goLeft ? left : right];
      }
      sum += node[0];
    }
    return 1 / (1 + Math.exp(-sum));
  }

  // Share of past listings with a lower estimate.
  const percentile = p => Math.max(0, risk.quantiles.filter(q => q < p).length - 1);

  return { load, loadVision, analyse, predict, percentile, samePhoto, get data() { return risk; } };
})();
