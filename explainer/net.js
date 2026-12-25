// Parameter arithmetic for GPT-style models, and a small trainable network. Used by internals.html.
const NET = (() => {
  // One row per tensor group: [part, name, rows, cols, copies]
  function tensors(c) {
    const { V, T, d, L } = c, u = Math.round(d * c.r), o = [["emb", "토큰 임베딩", V, d, 1]];
    if (c.pos === "learned") o.push(["pos", "위치 임베딩", T, d, 1]);
    const n = (p, k) => { o.push([p, "크기 조절 γ", 1, d, k]); if (c.norm === "ln") o.push([p, "이동 β", 1, d, k]); };
    n("norm1", L);
    for (const x of ["Q", "K", "V", "출력 O"]) o.push(["attn", x, d, d, L]);
    if (c.abias) o.push(["attn", "편향", 4, d, L]);
    n("norm2", L);
    if (c.act === "swiglu") o.push(["mlp", "게이트", d, u, L]);
    o.push(["mlp", "넓히기", d, u, L], ["mlp", "좁히기", u, d, L]);
    if (c.mbias) o.push(["mlp", "편향", 1, u * (c.act === "swiglu" ? 2 : 1) + d, L]);
    n("normf", 1);
    if (!c.tied) o.push(["out", "출력 행렬", d, V, 1]);
    return o;
  }
  const count = (c, part) => tensors(c).filter(t => !part || t[0] === part).reduce((s, t) => s + t[2] * t[3] * t[4], 0);
  const sg = x => 1 / (1 + Math.exp(-x)), cdf = x => .5 * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + .044715 * x ** 3)));
  const act = {
    linear: [x => x, () => 1], sigmoid: [sg, x => sg(x) * (1 - sg(x))], tanh: [Math.tanh, x => 1 - Math.tanh(x) ** 2], relu: [x => x > 0 ? x : 0, x => x > 0 ? 1 : 0],
    gelu: [x => x * cdf(x), x => cdf(x) + x * (1 - Math.tanh(Math.sqrt(2 / Math.PI) * (x + .044715 * x ** 3)) ** 2) * .5 * Math.sqrt(2 / Math.PI) * (1 + .134145 * x * x)],
    silu: [x => x * sg(x), x => sg(x) + x * sg(x) * (1 - sg(x))]
  };
  const rng = s => () => { s = s + 0x6D2B79F5 | 0; let t = Math.imul(s ^ s >>> 15, 1 | s); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  // Plain layers: h = act(W h + b). With norm: act(W norm(h) + b). With res: h + ... . cfg: {act, w, depth, norm, res, gain}
  function net(cfg, seed = 1) {
    const r = rng(seed), g = () => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(6.283185 * r()), { w, depth } = cfg, gain = cfg.gain ?? 1, [f, df] = act[cfg.act], P = [];
    const add = (n, fn) => { const a = Float64Array.from({ length: n }, fn); P.push({ a, g: new Float64Array(n), m: new Float64Array(n), v: new Float64Array(n) }); };
    add(w, () => 3 * g()); add(w, () => 6 * r() - 3);
    for (let l = 1; l < depth; l++) { add(w * w, () => gain * g() / Math.sqrt(w)); add(w, () => 0); }
    add(w, () => g() / Math.sqrt(w)); add(1, () => 0);
    let step = 0; const rms = a => { let s = 0; for (const x of a) s += x * x; return Math.sqrt(s / a.length); };
    function forward(X) {
      const n = X.length, C = []; let h = new Float64Array(n * w), z = new Float64Array(n * w);
      for (let i = 0; i < n; i++) for (let j = 0; j < w; j++) { const k = i*w+j; z[k] = X[i] * P[0].a[j] + P[1].a[j]; h[k] = f(z[k]); }
      C.push({ z, h });
      for (let l = 1; l < depth; l++) {
        const W = P[2*l].a, b = P[2*l+1].a, x = cfg.norm ? new Float64Array(n * w) : h, sd = [], z = new Float64Array(n * w), o = new Float64Array(n * w);
        if (cfg.norm) for (let i = 0; i < n; i++) { let m = 0, v = 0; for (let j = 0; j < w; j++) m += h[i*w+j] / w; for (let j = 0; j < w; j++) v += (h[i*w+j] - m) ** 2 / w; const s = Math.sqrt(v + 1e-5); sd.push(s); for (let j = 0; j < w; j++) x[i*w+j] = (h[i*w+j] - m) / s; }
        for (let i = 0; i < n; i++) { for (let k = 0; k < w; k++) { const v = x[i*w+k]; if (v) for (let j = 0; j < w; j++) z[i*w+j] += v * W[k*w+j]; } for (let j = 0; j < w; j++) { const q = i*w+j; z[q] += b[j]; o[q] = f(z[q]) + (cfg.res ? h[q] : 0); } }
        C.push({ x, sd, z, h: o }); h = o;
      }
      const W = P[2*depth].a, y = new Float64Array(n); for (let i = 0; i < n; i++) { y[i] = P[2*depth+1].a[0]; for (let j = 0; j < w; j++) y[i] += h[i*w+j] * W[j]; }
      return { y, C };
    }
    // dy: gradient of the loss at the output. Returns the gradient size (RMS) reaching each layer.
    function backward(X, { C }, dy) {
      const n = X.length, sizes = []; for (const p of P) p.g.fill(0);
      let d = new Float64Array(n * w); const W = P[2*depth].a, gw = P[2*depth].g, last = C[depth-1].h;
      for (let i = 0; i < n; i++) { P[2*depth+1].g[0] += dy[i]; for (let j = 0; j < w; j++) { gw[j] += dy[i] * last[i*w+j]; d[i*w+j] = dy[i] * W[j]; } }
      for (let l = depth - 1; l >= 0; l--) {
        sizes[l] = rms(d); const { z, x, sd } = C[l], e = new Float64Array(n * w); for (let k = 0; k < e.length; k++) e[k] = d[k] * df(z[k]);
        const gW = P[2*l].g, gb = P[2*l+1].g;
        if (!l) { for (let i = 0; i < n; i++) for (let j = 0; j < w; j++) { gW[j] += e[i*w+j] * X[i]; gb[j] += e[i*w+j]; } break; }
        const A = P[2*l].a, b = new Float64Array(n * w);
        for (let i = 0; i < n; i++) {
          for (let j = 0; j < w; j++) gb[j] += e[i*w+j];
          for (let k = 0; k < w; k++) { const v = x[i*w+k]; let s = 0; for (let j = 0; j < w; j++) { const q = e[i*w+j]; s += q * A[k*w+j]; gW[k*w+j] += v * q; } b[i*w+k] = s; }
          if (cfg.norm) { let m = 0, t = 0; for (let k = 0; k < w; k++) { m += b[i*w+k] / w; t += b[i*w+k] * x[i*w+k] / w; } for (let k = 0; k < w; k++) b[i*w+k] = (b[i*w+k] - m - x[i*w+k] * t) / sd[i]; }
        }
        if (cfg.res) for (let k = 0; k < b.length; k++) b[k] += d[k]; d = b;
      }
      return sizes;
    }
    function train(X, Y, lr) {
      const F = forward(X), n = X.length, dy = new Float64Array(n); let loss = 0; for (let i = 0; i < n; i++) { const e = F.y[i] - Y[i]; loss += e * e / n; dy[i] = 2 * e / n; }
      const sizes = backward(X, F, dy); step++;
      for (const p of P) for (let i = 0; i < p.a.length; i++) { p.m[i] = .9 * p.m[i] + .1 * p.g[i]; p.v[i] = .99 * p.v[i] + .01 * p.g[i] ** 2; p.a[i] -= lr * (p.m[i] / (1 - .9 ** step)) / (Math.sqrt(p.v[i] / (1 - .99 ** step)) + 1e-8); }
      return { loss, sizes };
    }
    // Share of nodes whose activation is flat (derivative ~0) for every input: they can no longer learn.
    const dead = X => { const { C } = forward(X); let c = 0; for (const { z } of C) for (let j = 0; j < w; j++) { let on = 0; for (let i = 0; i < X.length; i++) if (Math.abs(df(z[i*w+j])) > 1e-3) on = 1; c += !on; } return c / (w * depth); };
    return { P, forward, backward, train, dead, rms, size: P.reduce((s, p) => s + p.a.length, 0), get step() { return step; } };
  }
  return { tensors, count, act, net, rng };
})();
if (typeof module !== "undefined") module.exports = NET;
