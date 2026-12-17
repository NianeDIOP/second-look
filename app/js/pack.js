// The photo pack: crop, light and layouts. Nothing in the animal itself is
// altered or generated, so adopters see the real pet.
const Pack = (() => {
  const KINDS = {
    profile: { label: "Profile photo", w: 1080, h: 1080, hint: "First photo of the listing" },
    poster: { label: "Poster", w: 1240, h: 1754, hint: "A4, ready to print" },
    post: { label: "Square post", w: 1080, h: 1080, hint: "Facebook and Instagram" },
    story: { label: "Story", w: 1080, h: 1920, hint: "Instagram and WhatsApp" },
  };

  // Crop of a given shape around the focus point, kept inside the photo.
  function crop(w, h, ratio, focus, zoom) {
    let cw = w, ch = w / ratio;
    if (ch > h) { ch = h; cw = h * ratio; }
    cw /= zoom; ch /= zoom;
    const clamp = (v, max) => Math.min(Math.max(v, 0), max);
    return [clamp(focus.x * w - cw / 2, w - cw), clamp(focus.y * h - ch / 2, h - ch), cw, ch];
  }

  // Gentle levels: stretch the 1st-99th percentile, with a cap so night shots stay natural.
  function relight(g, x, y, w, h) {
    const d = g.getImageData(x, y, w, h), px = d.data, hist = new Uint32Array(256);
    let n = 0;
    for (let i = 0; i < px.length; i += 16, n++) hist[(px[i] * 77 + px[i + 1] * 150 + px[i + 2] * 29) >> 8]++;
    const at = q => { let s = 0, v = 0; while (v < 255 && (s += hist[v]) < q * n) v++; return v; };
    const lo = Math.min(at(0.01), 40), hi = Math.max(at(0.99), 150), gain = 255 / (hi - lo);
    for (let i = 0; i < px.length; i += 4) for (let k = 0; k < 3; k++) px[i + k] = (px[i + k] - lo) * gain;
    g.putImageData(d, x, y);
  }

  // Largest title size that fits on one line.
  function fit(g, text, size, max) {
    for (; ; size -= 4) {
      g.font = `700 ${size}px Outfit, sans-serif`;
      if (size <= 28 || g.measureText(text).width <= max) return size;
    }
  }

  function wrap(g, text, x, y, max, lh, lines) {
    let row = "", used = 0;
    for (const word of text.split(/\s+/)) {
      if (row && g.measureText(row + " " + word).width > max) {
        if (++used === lines) { g.fillText(row + "…", x, y, max); return; }
        g.fillText(row, x, y, max);
        y += lh;
        row = word;
      } else row = row ? row + " " + word : word;
    }
    g.fillText(row, x, y, max);
  }

  async function draw(canvas, kind, pet, img, opt) {
    const { w, h } = KINDS[kind];
    await Promise.all([document.fonts.load("700 40px Outfit"), document.fonts.load("500 40px Figtree")]);
    canvas.width = w;
    canvas.height = h;
    const g = canvas.getContext("2d");
    const photo = (pw, ph) => {
      g.imageSmoothingQuality = "high";
      g.drawImage(img, ...crop(img.naturalWidth, img.naturalHeight, pw / ph, opt.focus, opt.zoom), 0, 0, pw, ph);
      if (opt.light) relight(g, 0, 0, pw, ph);
    };
    if (kind === "profile") photo(w, h);
    else {
      const [top, m, big, s] = { poster: [1180, 90, 190, 46], post: [730, 60, 120, 36], story: [1290, 80, 180, 46] }[kind];
      const max = w - 2 * m;
      photo(w, top);
      g.fillStyle = pet.bg;
      g.fillRect(0, top, w, h - top);
      g.fillStyle = "#17202b";
      const size = fit(g, pet.name, big, max);
      let y = top + size * 0.85 + m * 0.4;
      g.fillText(pet.name, m, y);
      g.font = `500 ${s}px Figtree, sans-serif`;
      g.fillText(petFacts(pet), m, y += s * 1.6, max);
      if (kind !== "post" && pet.line) wrap(g, pet.line, m, y += s * 1.6, max, s * 1.25, 2);
      g.font = `700 ${s}px Outfit, sans-serif`;
      g.fillText(`Meet ${pet.name} on PetFinder.my`, m, h - m * 0.8, max);
    }
    if (opt.locked) {
      g.save();
      g.translate(w / 2, h / 2);
      g.rotate(-0.5);
      g.textAlign = "center";
      g.font = `700 ${w / 9}px Outfit, sans-serif`;
      g.fillStyle = "rgba(255,255,255,.72)";
      g.strokeStyle = "rgba(23,32,43,.35)";
      g.lineWidth = 3;
      for (const dy of [-w * 0.42, 0, w * 0.42]) {
        g.strokeText("Preview  Preview", 0, dy);
        g.fillText("Preview  Preview", 0, dy);
      }
      g.restore();
    }
  }
  return { KINDS, draw };
})();
