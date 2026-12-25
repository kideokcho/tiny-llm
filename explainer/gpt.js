// The whole model: tokenizer, forward pass, sampling. Used by index.html and test.js.
const GPT = (() => {
  let C, W, vocab, ix, rank;
  function load(m) {
    C = m.cfg; W = {};
    for (const [k, t] of Object.entries(m.w)) {
      const b = atob(t.data), a = new Float32Array(b.length / 2);
      for (let i = 0; i < a.length; i++) a[i] = ((b.charCodeAt(2*i) | b.charCodeAt(2*i+1) << 8) << 16 >> 16) * t.scale;
      W[k] = a;
    }
    vocab = [...m.chars, ...m.merges.map(x => x[0] + x[1])];
    ix = new Map(vocab.map((v, i) => [v, i]));
    rank = new Map(m.merges.map((x, i) => [x[0] + "\u0000" + x[1], i]));
    return { cfg: C, vocab };
  }
  // Byte-pair encoding: start from letters, keep joining the pair learned earliest.
  function encode(text, limit = Infinity) {
    const out = [];
    for (const w of text.match(/ ?[A-Za-z']+| ?[^A-Za-z' \n]|\n| /g) || []) {
      let s = [...w].filter(c => ix.has(c));
      for (;;) {
        let best = limit, at = -1;
        for (let i = 0; i + 1 < s.length; i++) { const r = rank.get(s[i] + "\u0000" + s[i+1]); if (r < best) { best = r; at = i; } }
        if (at < 0) break;
        const a = s[at], b = s[at+1], o = [];
        for (let i = 0; i < s.length; i++) if (s[i] === a && s[i+1] === b) { o.push(a + b); i++; } else o.push(s[i]);
        s = o;
      }
      for (const x of s) out.push(ix.get(x));
    }
    return out;
  }
  const softmax = a => { const m = Math.max(...a), e = a.map(x => Math.exp(x - m)), s = e.reduce((p, c) => p + c, 0); return e.map(x => x / s); };
  const mul = (x, M, n, d) => { const o = new Float32Array(d); for (let i = 0; i < n; i++) for (let j = 0, v = x[i]; j < d; j++) o[j] += v * M[i*d+j]; return o; };
  const norm = (x, k) => {
    const n = x.length, g = W[k + "_g"], b = W[k + "_b"]; let m = 0, v = 0;
    for (const a of x) m += a / n; for (const a of x) v += (a - m) * (a - m) / n;
    const s = Math.sqrt(v + 1e-5); return x.map((a, i) => (a - m) / s * g[i] + b[i]);
  };
  const gelu = x => .5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + .044715 * x * x * x)));
  const emb = i => W.wte.subarray(i * C.D, (i + 1) * C.D), pos = i => W.wpe.subarray(i * C.D, (i + 1) * C.D);
  const read = h => { const z = norm(h, "lnf"), o = []; for (let v = 0; v < vocab.length; v++) { let s = 0; const e = emb(v); for (let j = 0; j < C.D; j++) s += z[j] * e[j]; o.push(s); } return o; };
  // opt: noPos, hide:Set(position), cut:Set("l.h.q.k"), mute:Set("l.h"), off:Set("a0"|"m0"...), mix:{at,to,amt}
  function run(ids, opt = {}) {
    const { D, H, L } = C, d = D / H, n = ids.length, has = (s, k) => !!(s && s.has(k));
    let h = ids.map((id, i) => { const e = emb(id), p = pos(i), m = opt.mix && opt.mix.at === i ? opt.mix : null, t = m && emb(m.to);
      return Float32Array.from(e, (x, j) => (m ? x * (1 - m.amt) + t[j] * m.amt : x) + (opt.noPos ? 0 : p[j])); });
    const att = [], score = [], lens = [read(h[n-1])];
    for (let l = 0; l < L; l++) {
      att.push([]); score.push([]);
      if (!has(opt.off, "a" + l)) {
        const z = h.map(x => norm(x, l + ".ln1")), Q = z.map(x => mul(x, W[l+".q"], D, D)), K = z.map(x => mul(x, W[l+".k"], D, D)), V = z.map(x => mul(x, W[l+".v"], D, D));
        const out = ids.map(() => new Float32Array(D));
        for (let c = 0; c < H; c++) {
          const A = [], S = [];
          for (let q = 0; q < n; q++) {
            const s = [];
            for (let k = 0; k <= q; k++) {
              let x = 0; for (let j = c*d; j < (c+1)*d; j++) x += Q[q][j] * K[k][j];
              s.push(k !== q && (has(opt.hide, k) || has(opt.cut, [l, c, q, k].join("."))) ? -Infinity : x / Math.sqrt(d));
            }
            const a = softmax(s); A.push(a); S.push(s);
            if (!has(opt.mute, l + "." + c)) for (let k = 0; k <= q; k++) for (let j = c*d; j < (c+1)*d; j++) out[q][j] += a[k] * V[k][j];
          }
          att[l].push(A); score[l].push(S);
        }
        h = h.map((x, i) => { const o = mul(out[i], W[l+".o"], D, D); return x.map((v, j) => v + o[j]); });
      }
      if (!has(opt.off, "m" + l)) h = h.map(x => {
        const u = mul(norm(x, l + ".ln2"), W[l+".up"], D, 4*D).map((v, j) => gelu(v + W[l+".upb"][j])), o = mul(u, W[l+".dn"], 4*D, D);
        return x.map((v, j) => v + o[j] + W[l+".dnb"][j]);
      });
      lens.push(read(h[n-1]));
    }
    return { att, score, lens, logits: lens[L], all: () => h.map(read) };
  }
  // Temperature, then top-k, then top-p. Returns the distribution that is actually drawn from.
  function shape(logits, T, k, p) {
    const pr = softmax(logits.map(x => x / T)), order = pr.map((_, i) => i).sort((a, b) => pr[b] - pr[a]), o = pr.map(() => 0);
    let sum = 0; for (const i of order.slice(0, k)) { o[i] = pr[i]; sum += pr[i]; }
    let c = 0, s2 = 0; for (const i of order.slice(0, k)) { if (c >= p * sum && c > 0) o[i] = 0; else { c += pr[i]; s2 += pr[i]; } }
    return o.map(x => x / s2);
  }
  const draw = p => { let r = Math.random(), last = 0; for (let i = 0; i < p.length; i++) if (p[i] > 0) { last = i; if ((r -= p[i]) < 0) return i; } return last; };
  function near(i, n) { const cos = j => { const a = emb(i), b = emb(j); let s = 0, x = 0, y = 0; for (let k = 0; k < C.D; k++) { s += a[k]*b[k]; x += a[k]*a[k]; y += b[k]*b[k]; } return s / Math.sqrt(x*y); };
    return vocab.map((_, j) => [j, cos(j)]).filter(x => x[0] !== i).sort((a, b) => b[1] - a[1]).slice(0, n); }
  return { load, encode, run, softmax, shape, draw, near, emb, pos, weights: () => W };
})();
if (typeof module !== "undefined") module.exports = GPT;
