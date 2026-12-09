const $ = id => document.getElementById(id);
const stage = $('stage'), gcv = $('gpu'), ccv = $('cpu'), c2 = ccv.getContext('2d');
const ui = { who: $('who'), preset: $('preset'), gif: $('gif'), speed: $('speed'), speedv: $('speedv'), play: $('play'), reverse: $('reverse'), video: $('video'), png: $('png'), res: $('res'), quality: $('quality'), pw: $('pw'), pwv: $('pwv'), neu: $('new'), file: $('file'), status: $('status'), prog: $('prog') };

const SOLVE = `
struct P { mask: u32, seed: u32, temp: f32, pw: f32, lg: u32, ox: u32, oy: u32 }
@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read> tgt: array<u32>;
@group(0) @binding(2) var<storage, read_write> asg: array<u32>;
@group(0) @binding(3) var<uniform> p: P;
fn pos(i: u32) -> vec2f {
  return vec2f(f32(i & ((1u << p.lg) - 1u)), f32(i >> p.lg)) / f32(1u << p.lg);
}
fn lab(c: u32) -> vec3f {
  return vec3f(f32(c & 1023u) / 1023.0, f32((c >> 10u) & 2047u) * (2.2 / 2047.0), f32(c >> 21u) * (2.2 / 2047.0));
}
fn cost(s: u32, j: u32) -> f32 {
  let c = lab(src[s]) - lab(tgt[j]);
  let d = pos(s) - pos(j);
  return dot(c, c) + p.pw * dot(d, d);
}
fn hash(x: u32) -> u32 {
  var v = x;
  v ^= v >> 16u; v *= 0x7feb352du; v ^= v >> 15u; v *= 0x846ca68bu; v ^= v >> 16u;
  return v;
}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let n = 1u << (2u * p.lg);
  let a = g.x + g.y * nw.x * 256u;
  if (a >= n) { return; }
  let m = (1u << p.lg) - 1u;
  let ax = ((a & m) + p.ox) & m;
  let ay = ((a >> p.lg) + p.oy) & m;
  let bx = ((ax ^ (p.mask & m)) + (m + 1u) - p.ox) & m;
  let by = ((ay ^ (p.mask >> p.lg)) + (m + 1u) - p.oy) & m;
  let b = (by << p.lg) | bx;
  if (b <= a) { return; }
  let sa = asg[a];
  let sb = asg[b];
  let d = cost(sa, b) + cost(sb, a) - cost(sa, a) - cost(sb, b);
  var ok = d < 0.0;
  if (!ok && p.temp > 0.0) {
    let r = f32(hash(a ^ hash(p.seed)) >> 8u) / 16777216.0;
    ok = r < exp(-d / p.temp);
  }
  if (ok) { asg[a] = sb; asg[b] = sa; }
}`;

const COMMON = `
struct R { t: f32, step: u32, lg: u32, k: f32, w: u32 }
@group(0) @binding(0) var<storage, read> asg: array<u32>;
@group(0) @binding(4) var<uniform> r: R;
const NONE = 0xffffffffu;
fn hsh(x: u32) -> u32 {
  var v = x;
  v ^= v >> 16u; v *= 0x7feb352du; v ^= v >> 15u; v *= 0x846ca68bu; v ^= v >> 16u;
  return v;
}
fn ppos(j: u32) -> vec2f {
  let s = asg[j];
  let m = (1u << r.lg) - 1u;
  let h = f32(hsh(s)) / 4294967295.0;
  let lt = clamp((r.t - h * 0.35) / 0.65, 0.0, 1.0);
  var e = 4.0 * lt * lt * lt;
  if (lt >= 0.5) { let q = 2.0 - 2.0 * lt; e = 1.0 - q * q * q / 2.0; }
  let a = vec2f(f32(s & m), f32(s >> r.lg));
  let b = vec2f(f32(j & m), f32(j >> r.lg));
  return (mix(a, b, e) + 0.5) * r.k;
}`;

const SPLAT = COMMON + `
@group(0) @binding(3) var<storage, read_write> gout: array<atomic<u32>>;
@compute @workgroup_size(256)
fn splat(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let j = g.x + g.y * nw.x * 256u;
  if (j >= (1u << (2u * r.lg))) { return; }
  let p = clamp(floor(ppos(j)), vec2f(0.0), vec2f(f32(r.w - 1u)));
  atomicMin(&gout[u32(p.y) * r.w + u32(p.x)], j);
}`;

const FLOOD = COMMON + `
@group(0) @binding(1) var<storage, read> col: array<u32>;
@group(0) @binding(2) var<storage, read_write> gin: array<u32>;
@group(0) @binding(3) var<storage, read_write> gout: array<u32>;
@compute @workgroup_size(256)
fn clear(@builtin(global_invocation_id) g: vec3u) {
  if (g.x < r.w * r.w) { gout[g.x] = NONE; }
}
@compute @workgroup_size(16, 16)
fn jfa(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= r.w || g.y >= r.w) { return; }
  let f = vec2f(g.xy) + 0.5;
  var best = gin[g.y * r.w + g.x];
  var bd = 1e30;
  if (best != NONE) { let d = ppos(best) - f; bd = dot(d, d); }
  let st = i32(r.step);
  let w = i32(r.w);
  for (var oy = -1; oy <= 1; oy++) {
    for (var ox = -1; ox <= 1; ox++) {
      let q = vec2i(g.xy) + vec2i(ox, oy) * st;
      if (q.x < 0 || q.y < 0 || q.x >= w || q.y >= w) { continue; }
      let c = gin[u32(q.y) * r.w + u32(q.x)];
      if (c == NONE || c == best) { continue; }
      let d = ppos(c) - f;
      let dd = dot(d, d);
      if (dd < bd) { bd = dd; best = c; }
    }
  }
  gout[g.y * r.w + g.x] = best;
}
@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4f(p * 2.0 - 1.0, 0.0, 1.0);
}
@fragment
fn fs(@builtin(position) p: vec4f) -> @location(0) vec4f {
  let s = gin[u32(p.y) * r.w + u32(p.x)];
  if (s == NONE) { return vec4f(0.0, 0.0, 0.0, 1.0); }
  return vec4f(unpack4x8unorm(col[asg[s]]).rgb, 1.0);
}`;

const T0 = 0.012;
const BATCH = 200;
const SLOT = 256;
const grid = items => {
  const groups = Math.ceil(items / 256);
  const x = Math.min(groups, 32768);
  return [x, Math.ceil(groups / x)];
};

let wasm, gpu = null, rend = null, target = null, source = null, job = null, anim = 0, lastT = 1, recording = null;

const mem = () => wasm.memory.buffer;
const alloc = n => ({ ptr: wasm.mem_alloc(n), size: n });
const free = b => b && wasm.mem_free(b.ptr, b.size);
const u8 = b => new Uint8Array(mem(), b.ptr, b.size);
const u32 = b => new Uint32Array(mem(), b.ptr, b.size >> 2);
const f32 = b => new Float32Array(mem(), b.ptr, b.size >> 2);

async function loadWasm() {
  const res = await fetch('solver.wasm');
  const { instance } = await WebAssembly.instantiate(await res.arrayBuffer(), {});
  wasm = instance.exports;
}

async function loadGpu() {
  if (!navigator.gpu) return null;
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) return null;
  const device = await adapter.requestDevice({ requiredLimits: { maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize, maxBufferSize: adapter.limits.maxBufferSize } });
  device.lost.then(info => setStatus('gpu lost: ' + info.message));
  const C = GPUShaderStage.COMPUTE;
  const layout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: C, buffer: { type: 'read-only-storage' } },
      { binding: 1, visibility: C, buffer: { type: 'read-only-storage' } },
      { binding: 2, visibility: C, buffer: { type: 'storage' } },
      { binding: 3, visibility: C, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 32 } }
    ]
  });
  const pipeline = await device.createComputePipelineAsync({
    layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
    compute: { module: device.createShaderModule({ code: SOLVE }), entryPoint: 'main' }
  });
  return { device, layout, pipeline };
}

async function makeRenderer(device) {
  const vis = GPUShaderStage.COMPUTE | GPUShaderStage.FRAGMENT;
  const layout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: vis, buffer: { type: 'read-only-storage' } },
      { binding: 1, visibility: vis, buffer: { type: 'read-only-storage' } },
      { binding: 2, visibility: vis, buffer: { type: 'storage' } },
      { binding: 3, visibility: vis, buffer: { type: 'storage' } },
      { binding: 4, visibility: vis, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 32 } }
    ]
  });
  const pl = device.createPipelineLayout({ bindGroupLayouts: [layout] });
  const flood = device.createShaderModule({ code: FLOOD });
  const spl = device.createShaderModule({ code: SPLAT });
  const format = navigator.gpu.getPreferredCanvasFormat();
  const ctx = gcv.getContext('webgpu');
  ctx.configure({ device, format, alphaMode: 'opaque' });
  const [clear, jfa, splat, draw] = await Promise.all([
    device.createComputePipelineAsync({ layout: pl, compute: { module: flood, entryPoint: 'clear' } }),
    device.createComputePipelineAsync({ layout: pl, compute: { module: flood, entryPoint: 'jfa' } }),
    device.createComputePipelineAsync({ layout: pl, compute: { module: spl, entryPoint: 'splat' } }),
    device.createRenderPipelineAsync({ layout: pl, vertex: { module: flood, entryPoint: 'vs' }, fragment: { module: flood, entryPoint: 'fs', targets: [{ format }] }, primitive: { topology: 'triangle-list' } })
  ]);
  const S = GPUBufferUsage.STORAGE, D = GPUBufferUsage.COPY_DST;
  let st = null;
  const kill = (...bs) => bs.forEach(b => b && b.destroy());
  const self = {
    asg: null,
    bind(j) {
      if (st) kill(st.col, st.A, st.B, st.U);
      kill(self.asg);
      self.asg = device.createBuffer({ size: j.n * 4, usage: S | D });
      const col = device.createBuffer({ size: j.n * 4, usage: S | D });
      device.queue.writeBuffer(col, 0, u8(j.rgba).slice());
      device.queue.writeBuffer(self.asg, 0, u32(j.asg).slice());
      st = { col, lg: j.lg, n: j.n, side: j.side, w: 0 };
    },
    resize(w) {
      if (!st || st.w === w) return;
      kill(st.A, st.B, st.U);
      const steps = [];
      for (let s = 1 << Math.ceil(Math.log2(w / 2)); s >= 1; s >>= 1) steps.push(s);
      steps.push(1);
      const A = device.createBuffer({ size: w * w * 4, usage: S });
      const B = device.createBuffer({ size: w * w * 4, usage: S });
      const U = device.createBuffer({ size: SLOT * (steps.length + 1), usage: GPUBufferUsage.UNIFORM | D });
      const bg = (i, o) => device.createBindGroup({ layout, entries: [
        { binding: 0, resource: { buffer: self.asg } }, { binding: 1, resource: { buffer: st.col } },
        { binding: 2, resource: { buffer: i } }, { binding: 3, resource: { buffer: o } },
        { binding: 4, resource: { buffer: U, size: 32 } }
      ] });
      Object.assign(st, { w, A, B, U, steps, bg0: bg(B, A), bg1: bg(A, B) });
    },
    capture(t, size) {
      const prev = st.w;
      const off = new OffscreenCanvas(size, size);
      const octx = off.getContext('webgpu');
      octx.configure({ device, format, alphaMode: 'opaque' });
      self.resize(size);
      self.frame(t, octx);
      const bmp = off.transferToImageBitmap();
      self.resize(prev);
      return bmp;
    },
    frame(t, target = ctx) {
      if (!st || !st.w) return;
      const { w, steps, U, bg0, bg1 } = st;
      const buf = new ArrayBuffer(SLOT * (steps.length + 1));
      const pu = new Uint32Array(buf), pf = new Float32Array(buf);
      for (let i = 0; i <= steps.length; i++) {
        const o = i * SLOT / 4;
        pf[o] = t;
        pu[o + 1] = i ? steps[i - 1] : 0;
        pu[o + 2] = st.lg;
        pf[o + 3] = w / st.side;
        pu[o + 4] = w;
      }
      device.queue.writeBuffer(U, 0, buf);
      const enc = device.createCommandEncoder();
      const cp = enc.beginComputePass();
      cp.setBindGroup(0, bg0, [0]);
      cp.setPipeline(clear);
      cp.dispatchWorkgroups(Math.ceil(w * w / 256));
      cp.setPipeline(splat);
      cp.dispatchWorkgroups(...grid(st.n));
      cp.setPipeline(jfa);
      const g = Math.ceil(w / 16);
      let cur = 0;
      steps.forEach((_, i) => {
        cp.setBindGroup(0, cur ? bg0 : bg1, [(i + 1) * SLOT]);
        cur ^= 1;
        cp.dispatchWorkgroups(g, g);
      });
      cp.end();
      const rp = enc.beginRenderPass({ colorAttachments: [{ view: target.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }] });
      rp.setPipeline(draw);
      rp.setBindGroup(0, cur ? bg0 : bg1, [0]);
      rp.draw(3);
      rp.end();
      device.queue.submit([enc.finish()]);
    }
  };
  return self;
}

function loadImage(src) {
  return new Promise((ok, fail) => {
    const img = new Image();
    img.onload = () => ok(img);
    img.onerror = fail;
    img.src = src;
  });
}

function pixels(img, side) {
  const c = new OffscreenCanvas(side, side);
  const g = c.getContext('2d', { willReadFrequently: true });
  const w = img.naturalWidth || img.width, h = img.naturalHeight || img.height;
  const s = Math.min(w, h);
  g.imageSmoothingQuality = 'high';
  g.drawImage(img, (w - s) / 2, (h - s) / 2, s, s, 0, 0, side, side);
  return g.getImageData(0, 0, side, side).data;
}

function setStatus(t, p) {
  ui.status.textContent = t;
  if (p !== undefined) ui.prog.style.width = (p * 100).toFixed(2) + '%';
}

function fit() {
  const size = Math.max(64, Math.min(stage.clientWidth, stage.clientHeight));
  for (const c of [gcv, ccv]) c.style.width = c.style.height = size + 'px';
  return Math.min(2048, Math.round(size * devicePixelRatio));
}

function useGpuView(on) {
  gcv.hidden = !on;
  ccv.hidden = on;
}

function showTarget() {
  ccv.width = ccv.height = 1024;
  const w = target.naturalWidth, h = target.naturalHeight, s = Math.min(w, h);
  c2.drawImage(target, (w - s) / 2, (h - s) / 2, s, s, 0, 0, 1024, 1024);
  useGpuView(false);
}

function pickMask(lg) {
  for (;;) {
    const rad = 1 << ((Math.random() * (lg + 1)) | 0);
    const m = (((Math.random() * rad) | 0) << lg) | ((Math.random() * rad) | 0);
    if (m) return m;
  }
}

const temp = (i, total) => {
  const x = i / total;
  return x > 0.8 ? 0 : T0 * Math.exp(-7 * x / 0.8);
};

function prepare(lg) {
  const side = 1 << lg, n = side * side;
  const k = Math.max(1, Math.floor(512 / side));
  const j = {
    lg, side, n, k, w: side * k,
    rgba: alloc(n * 4), src: alloc(n * 4), tgt: alloc(n * 4), asg: alloc(n * 4), out: null,
    pw: parseFloat(ui.pw.value)
  };
  u8(j.rgba).set(pixels(source, side));
  const trgba = alloc(n * 4);
  u8(trgba).set(pixels(target, side));
  wasm.to_lab(j.rgba.ptr, j.src.ptr, n);
  wasm.to_lab(trgba.ptr, j.tgt.ptr, n);
  free(trgba);
  wasm.init_assign(j.src.ptr, j.tgt.ptr, n, j.asg.ptr);
  return j;
}

function release(j) {
  if (j) ['rgba', 'src', 'tgt', 'asg', 'out'].forEach(key => free(j[key]));
}

function cpuDraw(j, t, cv = ccv) {
  if (!j.out) j.out = alloc(j.w * j.w * 4);
  wasm.render(j.rgba.ptr, j.asg.ptr, j.lg, j.k, t, j.out.ptr);
  if (cv.width !== j.w) cv.width = cv.height = j.w;
  cv.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(mem(), j.out.ptr, j.out.size).slice(), j.w, j.w), 0, 0);
}

function draw(j, t) {
  lastT = t;
  if (rend) {
    const w = fit();
    if (gcv.width !== w) gcv.width = gcv.height = w;
    rend.resize(w);
    rend.frame(t);
  } else {
    cpuDraw(j, t);
  }
}

async function solveGpu(j, total, alive) {
  const { device, layout, pipeline } = gpu;
  const mk = (data, usage) => {
    const b = device.createBuffer({ size: data.byteLength, usage, mappedAtCreation: true });
    new data.constructor(b.getMappedRange()).set(data);
    b.unmap();
    return b;
  };
  const S = GPUBufferUsage.STORAGE, C = GPUBufferUsage.COPY_SRC, D = GPUBufferUsage.COPY_DST;
  const bs = mk(u32(j.src), S), bt = mk(u32(j.tgt), S), ba = mk(u32(j.asg), S | C);
  const bu = device.createBuffer({ size: SLOT * BATCH, usage: GPUBufferUsage.UNIFORM | D });
  const br = device.createBuffer({ size: j.n * 4, usage: GPUBufferUsage.MAP_READ | D });
  const bg = device.createBindGroup({ layout, entries: [
    { binding: 0, resource: { buffer: bs } }, { binding: 1, resource: { buffer: bt } },
    { binding: 2, resource: { buffer: ba } }, { binding: 3, resource: { buffer: bu, size: 32 } }
  ] });
  const groups = grid(j.n);
  const per = Math.max(2, Math.min(BATCH, Math.round(BATCH * 65536 / j.n)));
  const t0 = performance.now();
  let shown = 0;
  const params = new ArrayBuffer(SLOT * BATCH);
  const pu = new Uint32Array(params), pf = new Float32Array(params);
  try {
    for (let i = 0; i < total && alive(); i += per) {
      const cnt = Math.min(per, total - i);
      for (let q = 0; q < cnt; q++) {
        const o = q * SLOT / 4;
        pu[o] = pickMask(j.lg);
        pu[o + 1] = (Math.random() * 4294967296) >>> 0;
        pf[o + 2] = temp(i + q, total);
        pf[o + 3] = j.pw;
        pu[o + 4] = j.lg;
        pu[o + 5] = (Math.random() * j.side) | 0;
        pu[o + 6] = (Math.random() * j.side) | 0;
      }
      device.queue.writeBuffer(bu, 0, params, 0, cnt * SLOT);
      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(pipeline);
      for (let q = 0; q < cnt; q++) {
        pass.setBindGroup(0, bg, [q * SLOT]);
        pass.dispatchWorkgroups(...groups);
      }
      pass.end();
      const now = performance.now();
      const preview = rend && alive() && now - shown > 120;
      if (preview) enc.copyBufferToBuffer(ba, 0, rend.asg, 0, j.n * 4);
      device.queue.submit([enc.finish()]);
      if (preview) { draw(j, 1); shown = now; }
      await device.queue.onSubmittedWorkDone();
      if (!alive()) break;
      const done = i + cnt, spent = (performance.now() - t0) / 1000;
      const eta = spent / done * (total - done);
      setStatus(`solving on gpu · ${done} / ${total}${spent > 3 ? ` · ~${eta < 60 ? Math.ceil(eta) + 's' : Math.ceil(eta / 60) + 'm'} left` : ''}`, done / total);
    }
    if (!alive()) return;
    const enc = device.createCommandEncoder();
    enc.copyBufferToBuffer(ba, 0, br, 0, j.n * 4);
    device.queue.submit([enc.finish()]);
    await br.mapAsync(GPUMapMode.READ);
    u32(j.asg).set(new Uint32Array(br.getMappedRange()));
    br.unmap();
  } finally {
    [bs, bt, ba, bu, br].forEach(b => b.destroy());
  }
}

async function solveCpu(j, total, alive) {
  const work = total * j.n / 16;
  const chunk = 1 << 20;
  const steps = Math.ceil(work / chunk);
  for (let s = 0; s < steps && alive(); s++) {
    wasm.refine(j.src.ptr, j.tgt.ptr, j.asg.ptr, j.lg, chunk, j.pw, temp(s, steps) * 0.5, (Math.random() * 4294967296) >>> 0);
    if (s % 8 === 7 || s === steps - 1) {
      if (!alive()) break;
      cpuDraw(j, 1);
      setStatus(`solving in wasm · ${s + 1} / ${steps}`, (s + 1) / steps);
      await new Promise(r => setTimeout(r));
    }
  }
}

const BASE = 7000, HOLD = 700;
const duration = () => BASE / parseFloat(ui.speed.value);

function play(j, onEnd, onFrame) {
  cancelAnimationFrame(anim);
  const rev = ui.reverse.checked;
  const dur = duration(), hold = HOLD;
  let el = 0, last = performance.now();
  const tick = now => {
    el += Math.min(now - last, 50);
    last = now;
    const x = Math.min(1, Math.max(0, (el - hold) / dur));
    draw(j, rev ? 1 - x : x);
    if (onFrame) onFrame();
    if (el < dur + hold * 2) anim = requestAnimationFrame(tick);
    else if (onEnd) onEnd();
  };
  anim = requestAnimationFrame(tick);
}

function buttons(on) {
  ui.play.disabled = ui.video.disabled = ui.png.disabled = ui.gif.disabled = !on;
}

async function run() {
  if (!source || !wasm) return;
  cancelAnimationFrame(anim);
  const id = Symbol();
  const prev = job;
  let finish;
  const me = { id, running: true, finished: new Promise(r => { finish = r; }) };
  job = me;
  const alive = () => job === me;
  buttons(false);
  try {
    if (prev) {
      await prev.finished;
      release(prev.data);
      prev.data = null;
    }
    if (!alive()) return;
    const lg = parseInt(ui.res.value, 10);
    const total = parseInt(ui.quality.value, 10);
    if (lg >= 10) {
      setStatus(`preparing ${(1 << lg)}×${(1 << lg)}…`, 0);
      await new Promise(r => setTimeout(r, 30));
      if (!alive()) return;
    }
    const j = prepare(lg);
    me.data = j;
    if (rend) rend.bind(j);
    useGpuView(!!rend);
    const t0 = performance.now();
    if (gpu) await solveGpu(j, total, alive); else await solveCpu(j, total, alive);
    if (!alive()) return;
    me.running = false;
    if (rend) rend.bind(j);
    const e = wasm.energy(j.src.ptr, j.tgt.ptr, j.asg.ptr, j.lg, j.pw);
    setStatus(`${j.side}×${j.side} · ${((performance.now() - t0) / 1000).toFixed(2)}s · cost ${e.toFixed(5)} · ${gpu ? 'webgpu + wasm' : 'wasm'}`, 0);
    buttons(true);
    play(j);
  } finally {
    finish();
  }
}

async function usePreset(name) {
  ui.preset.value = name;
  try {
    source = await loadImage(`templates/${name}.jpg`);
    run();
  } catch {
    setStatus('could not load preset');
  }
}

async function setSource(blob) {
  try {
    const url = URL.createObjectURL(blob);
    source = await loadImage(url);
    URL.revokeObjectURL(url);
    ui.preset.value = 'custom';
    run();
  } catch {
    setStatus('could not read that image');
  }
}

function download(blob, name) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}

const TARGETS = { carter: ['target.jpg', 'carterify'], kirk: ['targets/kirk.jpg', 'kirkify'] };

async function useTarget(who) {
  const [file, verb] = TARGETS[who];
  try {
    target = await loadImage(file);
  } catch {
    setStatus(`missing ${file}`);
    ui.who.value = who === 'carter' ? 'kirk' : 'carter';
    return;
  }
  ui.neu.textContent = `${verb} new image`;
  if (source) run(); else showTarget();
}

ui.who.addEventListener('change', () => useTarget(ui.who.value));
ui.neu.addEventListener('click', () => ui.file.click());
ui.preset.addEventListener('change', () => ui.preset.value !== 'custom' && usePreset(ui.preset.value));
ui.file.addEventListener('change', () => { if (ui.file.files[0]) setSource(ui.file.files[0]); ui.file.value = ''; });
ui.pw.addEventListener('input', () => { ui.pwv.textContent = parseFloat(ui.pw.value).toFixed(2); });
ui.pw.addEventListener('change', run);
let lastRes = ui.res.value;
ui.res.addEventListener('change', () => {
  const lg = parseInt(ui.res.value, 10);
  if (lg >= 11) {
    const side = 1 << lg, mp = (side * side / 1e6).toFixed(1);
    const ok = confirm(`${side}×${side} is ${mp} million pixels.

This can take ${lg >= 12 ? '5–60 seconds on a fast GPU and several minutes on a slow one' : 'a few seconds on a fast GPU and up to a minute on a slow one'}, uses ${lg >= 12 ? 'about 500 MB' : 'about 130 MB'} of GPU memory and over ${lg >= 12 ? '600' : '150'} MB of RAM, and the page may freeze for a few seconds while it prepares.

Continue?`);
    if (!ok) { ui.res.value = lastRes; return; }
  }
  lastRes = ui.res.value;
  run();
});
ui.quality.addEventListener('change', run);
ui.play.addEventListener('click', () => job && job.data && !job.running && play(job.data));
ui.png.addEventListener('click', () => {
  if (!job || !job.data || job.running) return;
  const j = job.data;
  const img = new ImageData(j.side, j.side);
  const px = u8(j.rgba), a = u32(j.asg), d = img.data;
  if (ui.reverse.checked) d.set(px);
  else for (let i = 0; i < j.n; i++) {
    const s = a[i] * 4, o = i * 4;
    d[o] = px[s]; d[o + 1] = px[s + 1]; d[o + 2] = px[s + 2]; d[o + 3] = 255;
  }
  const size = Math.max(j.side, 1024);
  const c = document.createElement('canvas');
  c.width = c.height = size;
  const g = c.getContext('2d');
  g.imageSmoothingEnabled = false;
  g.drawImage(createCanvasFromData(img), 0, 0, size, size);
  setStatus('encoding png…');
  c.toBlob(b => { download(b, 'carterified.png'); setStatus(`png saved · ${size}×${size}`); });
});
function createCanvasFromData(img) {
  const c = document.createElement('canvas');
  c.width = img.width;
  c.height = img.height;
  c.getContext('2d').putImageData(img, 0, 0);
  return c;
}

function frameRGBA(j, t, size) {
  const c = new OffscreenCanvas(size, size);
  const g = c.getContext('2d', { willReadFrequently: true });
  if (rend) {
    const bmp = rend.capture(t, size);
    g.drawImage(bmp, 0, 0);
    bmp.close();
  } else {
    const tmp = document.createElement('canvas');
    cpuDraw(j, t, tmp);
    g.imageSmoothingEnabled = false;
    g.drawImage(tmp, 0, 0, size, size);
  }
  return g.getImageData(0, 0, size, size).data;
}

async function saveGif() {
  if (!job || !job.data || job.running || recording) return;
  const j = job.data;
  recording = true;
  buttons(false);
  cancelAnimationFrame(anim);
  try {
    const size = 480, npx = size * size, fps = 25, delay = Math.round(100 / fps);
    const moving = Math.max(2, Math.round(duration() / 1000 * fps));
    const rev = ui.reverse.checked;
    const px = alloc(npx * 4), pal = alloc(768), lut = alloc(32768), cap = npx * 2 + 4096, out = alloc(cap);
    const parts = [];
    const head = new Uint8Array([71, 73, 70, 56, 57, 97, size & 255, size >> 8, size & 255, size >> 8, 0xF7, 0, 0]);
    wasm.gif_palette(j.rgba.ptr, j.n, pal.ptr, lut.ptr);
    parts.push(head, u8(pal).slice());
    parts.push(new Uint8Array([0x21, 0xFF, 0x0B, ...[...'NETSCAPE2.0'].map(c => c.charCodeAt(0)), 3, 1, 0, 0, 0]));
    for (let f = 0; f <= moving; f++) {
      const x = f / moving;
      const t = rev ? 1 - x : x;
      u8(px).set(frameRGBA(j, t, size));
      const len = wasm.gif_lzw(px.ptr, npx, lut.ptr, out.ptr, cap);
      const d = f === 0 || f === moving ? Math.round(HOLD / 10) + delay : delay;
      parts.push(new Uint8Array([0x21, 0xF9, 4, 0, d & 255, d >> 8, 0, 0, 0x2C, 0, 0, 0, 0, size & 255, size >> 8, size & 255, size >> 8, 0]));
      parts.push(new Uint8Array(mem(), out.ptr, len).slice());
      if (f % 4 === 0) {
        setStatus(`encoding gif · ${f + 1} / ${moving + 1}`, (f + 1) / (moving + 1));
        await yieldNow();
      }
    }
    parts.push(new Uint8Array([0x3B]));
    [px, pal, lut, out].forEach(free);
    const blob = new Blob(parts, { type: 'image/gif' });
    download(blob, 'carterified.gif');
    setStatus(`gif saved · ${(blob.size / 1048576).toFixed(1)} MB`, 0);
  } finally {
    recording = null;
    buttons(true);
    draw(j, ui.reverse.checked ? 0 : 1);
  }
}

const yieldNow = () => new Promise(r => {
  const ch = new MessageChannel();
  ch.port1.onmessage = r;
  ch.port2.postMessage(0);
});

function mp4(samples, w, h, fps, avcc) {
  const ts = 90000, delta = ts / fps, dur = delta * samples.length;
  const cat = parts => {
    const len = parts.reduce((a, p) => a + p.length, 0);
    const out = new Uint8Array(len);
    let o = 0;
    for (const p of parts) { out.set(p, o); o += p.length; }
    return out;
  };
  const n32 = (...v) => { const b = new Uint8Array(v.length * 4); const d = new DataView(b.buffer); v.forEach((x, i) => d.setUint32(i * 4, x >>> 0)); return b; };
  const n16 = (...v) => { const b = new Uint8Array(v.length * 2); const d = new DataView(b.buffer); v.forEach((x, i) => d.setUint16(i * 2, x & 0xffff)); return b; };
  const str = t => new Uint8Array([...t].map(c => c.charCodeAt(0)));
  const zero = k => new Uint8Array(k);
  const box = (type, ...parts) => { const body = cat(parts); return cat([n32(body.length + 8), str(type), body]); };
  const full = (type, v, f, ...parts) => box(type, n32((v << 24) | f), ...parts);
  const matrix = n32(0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x40000000);
  const ftyp = box('ftyp', str('isom'), n32(512), str('isomiso2avc1mp41'));
  const total = samples.reduce((a, s) => a + s.data.length, 0);
  const mdatHead = cat([n32(total + 8), str('mdat')]);
  const offset = ftyp.length + mdatHead.length;
  const avc1 = box('avc1', zero(6), n16(1), zero(16), n16(w, h), n32(0x480000, 0x480000, 0), n16(1), zero(32), n16(0x18, 0xffff), box('avcC', avcc));
  const keys = samples.map((s, i) => s.key ? i + 1 : 0).filter(Boolean);
  const stbl = box('stbl',
    full('stsd', 0, 0, n32(1), avc1),
    full('stts', 0, 0, n32(1, samples.length, delta)),
    full('stss', 0, 0, n32(keys.length, ...keys)),
    full('stsc', 0, 0, n32(1, 1, samples.length, 1)),
    full('stsz', 0, 0, n32(0, samples.length, ...samples.map(s => s.data.length))),
    full('stco', 0, 0, n32(1, offset)));
  const minf = box('minf', full('vmhd', 0, 1, zero(8)), box('dinf', full('dref', 0, 0, n32(1), full('url ', 0, 1))), stbl);
  const mdia = box('mdia', full('mdhd', 0, 0, n32(0, 0, ts, dur), n16(0x55c4, 0)), full('hdlr', 0, 0, n32(0), str('vide'), zero(12), str('VideoHandler'), zero(1)), minf);
  const tkhd = full('tkhd', 0, 3, n32(0, 0, 1, 0, dur, 0, 0), n16(0, 0, 0, 0), matrix, n32(w << 16, h << 16));
  const mvhd = full('mvhd', 0, 0, n32(0, 0, ts, dur, 0x10000), n16(0x100), zero(10), matrix, zero(24), n32(2));
  const moov = box('moov', mvhd, box('trak', tkhd, mdia));
  return new Blob([ftyp, mdatHead, ...samples.map(s => s.data), moov], { type: 'video/mp4' });
}

async function encodeVideo() {
  const j = job.data;
  recording = true;
  buttons(false);
  cancelAnimationFrame(anim);
  try {
    const size = Math.min(1080, rend ? fit() : j.w * 2) & ~15;
    const fps = 30, bitrate = 14e6;
    let config = null;
    for (const codec of ['avc1.640033', 'avc1.64002a', 'avc1.4d0033', 'avc1.42003e']) {
      const c = { codec, width: size, height: size, bitrate, framerate: fps, avc: { format: 'avc' } };
      if ((await VideoEncoder.isConfigSupported(c)).supported) { config = c; break; }
    }
    if (!config) throw new Error('no h.264 encoder');
    const samples = [];
    let avcc = null, fail = null;
    const enc = new VideoEncoder({
      output: (chunk, meta) => {
        if (meta && meta.decoderConfig && meta.decoderConfig.description) avcc = new Uint8Array(meta.decoderConfig.description);
        const data = new Uint8Array(chunk.byteLength);
        chunk.copyTo(data);
        samples.push({ data, key: chunk.type === 'key' });
      },
      error: e => { fail = e; }
    });
    enc.configure(config);
    const rev = ui.reverse.checked;
    const hold = Math.round(HOLD / 1000 * fps), moving = Math.max(2, Math.round(duration() / 1000 * fps));
    const count = hold * 2 + moving + 1;
    const cv = new OffscreenCanvas(size, size);
    const g = cv.getContext('2d');
    const tmp = rend ? null : document.createElement('canvas');
    for (let f = 0; f < count; f++) {
      if (fail) throw fail;
      const x = Math.min(1, Math.max(0, (f - hold) / moving));
      const t = rev ? 1 - x : x;
      if (rend) {
        const bmp = rend.capture(t, size);
        g.drawImage(bmp, 0, 0);
        bmp.close();
      } else {
        cpuDraw(j, t, tmp);
        g.drawImage(tmp, 0, 0, size, size);
      }
      const frame = new VideoFrame(cv, { timestamp: Math.round(f * 1e6 / fps), duration: Math.round(1e6 / fps) });
      enc.encode(frame, { keyFrame: f % 60 === 0 });
      frame.close();
      while (enc.encodeQueueSize > 6) await new Promise(r => enc.addEventListener('dequeue', r, { once: true }));
      if (f % 5 === 0) {
        setStatus(`encoding video · ${f + 1} / ${count}`, (f + 1) / count);
        await yieldNow();
      }
    }
    await enc.flush();
    enc.close();
    if (fail) throw fail;
    if (!avcc) throw new Error('missing codec config');
    const blob = mp4(samples, size, size, fps, avcc);
    download(blob, 'carterified.mp4');
    setStatus(`video saved · ${(blob.size / 1048576).toFixed(1)} MB · mp4`, 0);
  } finally {
    recording = null;
    buttons(true);
    draw(j, ui.reverse.checked ? 0 : 1);
  }
}

function recordVideo() {
  const src = rend ? gcv : ccv;
  const size = Math.min(1080, src.width) & ~1;
  const rc = document.createElement('canvas');
  rc.width = rc.height = size;
  const rg = rc.getContext('2d');
  rg.imageSmoothingEnabled = !!rend;
  const stream = rc.captureStream(0);
  const track = stream.getVideoTracks()[0];
  const type = ['video/mp4;codecs=avc1.640028', 'video/mp4', 'video/webm;codecs=vp9', 'video/webm'].find(t => MediaRecorder.isTypeSupported(t));
  const rec = new MediaRecorder(stream, { mimeType: type, videoBitsPerSecond: 16e6 });
  const parts = [];
  rec.ondataavailable = e => e.data.size && parts.push(e.data);
  rec.onstop = () => {
    recording = null;
    buttons(true);
    const ext = rec.mimeType.includes('mp4') ? 'mp4' : 'webm';
    const blob = new Blob(parts, { type: rec.mimeType });
    setStatus(`video saved · ${(blob.size / 1048576).toFixed(1)} MB · ${ext}`, 0);
    download(blob, 'carterified.' + ext);
  };
  recording = rec;
  buttons(false);
  setStatus('recording video…');
  const vis = () => {
    if (rec.state === 'recording' && document.hidden) rec.pause();
    else if (rec.state === 'paused' && !document.hidden) rec.resume();
  };
  document.addEventListener('visibilitychange', vis);
  rec.addEventListener('stop', () => document.removeEventListener('visibilitychange', vis));
  rec.start(250);
  if (document.hidden) rec.pause();
  play(job.data, () => setTimeout(() => rec.stop(), 100), () => {
    rg.drawImage(src, 0, 0, size, size);
    track.requestFrame();
  });
}

ui.gif.addEventListener('click', saveGif);
ui.video.addEventListener('click', () => {
  if (!job || !job.data || job.running || recording) return;
  if (typeof VideoEncoder === 'undefined') return recordVideo();
  encodeVideo().catch(e => {
    recording = null;
    buttons(true);
    setStatus('video encoder failed, recording instead · ' + e.message);
    recordVideo();
  });
});
ui.speed.addEventListener('input', () => { ui.speedv.textContent = parseFloat(ui.speed.value).toFixed(2) + '×'; });
stage.addEventListener('dragover', e => { e.preventDefault(); stage.classList.add('over'); });
stage.addEventListener('dragleave', () => stage.classList.remove('over'));
stage.addEventListener('drop', e => {
  e.preventDefault();
  stage.classList.remove('over');
  const f = [...e.dataTransfer.files].find(f => f.type.startsWith('image/'));
  if (f) setSource(f);
});
window.addEventListener('paste', e => {
  const it = [...e.clipboardData.items].find(i => i.type.startsWith('image/'));
  if (it) setSource(it.getAsFile());
});
window.addEventListener('resize', () => {
  const w = fit();
  if (rend && job && job.data && !gcv.hidden) {
    gcv.width = gcv.height = w;
    rend.resize(w);
    rend.frame(lastT);
  }
});

(async () => {
  try {
    [, gpu, target] = await Promise.all([loadWasm(), loadGpu().catch(() => null), loadImage('target.jpg')]);
    if (gpu) rend = await makeRenderer(gpu.device).catch(() => null);
    const w = fit();
    gcv.width = gcv.height = w;
    if (!gpu) [...ui.res.options].forEach(o => { if (+o.value >= 10) { o.disabled = true; o.textContent += ' (needs webgpu)'; } });
    showTarget();
    const names = [...ui.preset.options].map(o => o.value).filter(v => v !== 'custom');
    usePreset(names[(Math.random() * names.length) | 0]);
  } catch (e) {
    setStatus('failed to start: ' + e.message);
  }
})();
