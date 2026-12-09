use std::alloc::{alloc, dealloc, Layout};
use std::slice::{from_raw_parts as rs, from_raw_parts_mut as rm};

#[no_mangle]
pub extern "C" fn mem_alloc(size: usize) -> *mut u8 {
    unsafe { alloc(Layout::from_size_align_unchecked(size.max(16), 16)) }
}

#[no_mangle]
pub extern "C" fn mem_free(p: *mut u8, size: usize) {
    unsafe { dealloc(p, Layout::from_size_align_unchecked(size.max(16), 16)) }
}

fn lin(c: f32) -> f32 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

fn fl(t: f32) -> f32 {
    if t > 0.008856 { t.cbrt() } else { 7.787 * t + 16.0 / 116.0 }
}

#[no_mangle]
pub extern "C" fn to_lab(rgba: *const u8, out: *mut u32, n: u32) {
    let n = n as usize;
    let s = unsafe { rs(rgba, n * 4) };
    let o = unsafe { rm(out, n) };
    for i in 0..n {
        let r = lin(s[i * 4] as f32 / 255.0);
        let g = lin(s[i * 4 + 1] as f32 / 255.0);
        let b = lin(s[i * 4 + 2] as f32 / 255.0);
        let x = fl((0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.95047);
        let y = fl(0.2126 * r + 0.7152 * g + 0.0722 * b);
        let z = fl((0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.08883);
        let l = (((116.0 * y - 16.0) / 100.0).clamp(0.0, 1.0) * 1023.0).round() as u32;
        let a = (((5.0 * (x - y) + 1.1) / 2.2).clamp(0.0, 1.0) * 2047.0).round() as u32;
        let b = (((2.0 * (y - z) + 1.1) / 2.2).clamp(0.0, 1.0) * 2047.0).round() as u32;
        o[i] = l | (a << 10) | (b << 21);
    }
}

#[no_mangle]
pub extern "C" fn init_assign(src: *const u32, tgt: *const u32, n: u32, asg: *mut u32) {
    let n = n as usize;
    let s = unsafe { rs(src, n) };
    let t = unsafe { rs(tgt, n) };
    let a = unsafe { rm(asg, n) };
    let mut si: Vec<u32> = (0..n as u32).collect();
    let mut ti = si.clone();
    si.sort_unstable_by_key(|x| s[*x as usize] & 1023);
    ti.sort_unstable_by_key(|x| t[*x as usize] & 1023);
    for k in 0..n {
        a[ti[k] as usize] = si[k];
    }
}

struct Ctx<'a> {
    s: &'a [u32],
    t: &'a [u32],
    lg: u32,
    m: u32,
    inv: f32,
    pw: f32,
}

impl<'a> Ctx<'a> {
    #[inline(always)]
    fn cost(&self, s: u32, j: u32) -> f32 {
        let cs = self.s[s as usize];
        let cj = self.t[j as usize];
        let dl = ((cs & 1023) as f32 - (cj & 1023) as f32) * (1.0 / 1023.0);
        let da = (((cs >> 10) & 2047) as f32 - ((cj >> 10) & 2047) as f32) * (2.2 / 2047.0);
        let db = ((cs >> 21) as f32 - (cj >> 21) as f32) * (2.2 / 2047.0);
        let dx = ((s & self.m) as f32 - (j & self.m) as f32) * self.inv;
        let dy = ((s >> self.lg) as f32 - (j >> self.lg) as f32) * self.inv;
        dl * dl + da * da + db * db + self.pw * (dx * dx + dy * dy)
    }
}

struct Rng(u32);

impl Rng {
    #[inline(always)]
    fn next(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        x
    }
    #[inline(always)]
    fn f(&mut self) -> f32 {
        (self.next() >> 8) as f32 / 16777216.0
    }
}

#[no_mangle]
pub extern "C" fn refine(src: *const u32, tgt: *const u32, asg: *mut u32, lg: u32, iters: u32, pw: f32, temp: f32, seed: u32) -> u32 {
    let side = 1u32 << lg;
    let n = (side * side) as usize;
    let c = Ctx { s: unsafe { rs(src, n) }, t: unsafe { rs(tgt, n) }, lg, m: side - 1, inv: 1.0 / side as f32, pw };
    let a = unsafe { rm(asg, n) };
    let mut r = Rng(seed | 1);
    let nm = n as u32 - 1;
    let mut acc = 0u32;
    for _ in 0..iters {
        let rad = 1u32 << (r.next() % (lg + 1));
        let msk = ((r.next() % rad) << lg) | (r.next() % rad);
        if msk == 0 {
            continue;
        }
        let ox = r.next() & (side - 1);
        let oy = r.next() & (side - 1);
        let x = r.next() & nm;
        let ax = ((x & (side - 1)) + ox) & (side - 1);
        let ay = ((x >> lg) + oy) & (side - 1);
        let bx = ((ax ^ (msk & (side - 1))) + side - ox) & (side - 1);
        let by = ((ay ^ (msk >> lg)) + side - oy) & (side - 1);
        let y = (by << lg) | bx;
        let sx = a[x as usize];
        let sy = a[y as usize];
        let d = c.cost(sx, y) + c.cost(sy, x) - c.cost(sx, x) - c.cost(sy, y);
        if d < 0.0 || (temp > 0.0 && r.f() < (-d / temp).exp()) {
            a[x as usize] = sy;
            a[y as usize] = sx;
            acc += 1;
        }
    }
    acc
}

#[no_mangle]
pub extern "C" fn energy(src: *const u32, tgt: *const u32, asg: *const u32, lg: u32, pw: f32) -> f64 {
    let side = 1u32 << lg;
    let n = (side * side) as usize;
    let c = Ctx { s: unsafe { rs(src, n) }, t: unsafe { rs(tgt, n) }, lg, m: side - 1, inv: 1.0 / side as f32, pw };
    let a = unsafe { rs(asg, n) };
    let mut e = 0f64;
    for j in 0..n {
        e += c.cost(a[j], j as u32) as f64;
    }
    e / n as f64
}

fn hash(mut v: u32) -> u32 {
    v ^= v >> 16;
    v = v.wrapping_mul(0x7feb352d);
    v ^= v >> 15;
    v = v.wrapping_mul(0x846ca68b);
    v ^= v >> 16;
    v
}

static mut POS: Vec<f32> = Vec::new();
static mut GA: Vec<u32> = Vec::new();
static mut GB: Vec<u32> = Vec::new();

const NONE: u32 = u32::MAX;

#[inline(always)]
fn ease(t: f32, s: u32) -> f32 {
    let h = hash(s) as f32 / u32::MAX as f32;
    let lt = ((t - h * 0.35) / 0.65).clamp(0.0, 1.0);
    if lt < 0.5 { 4.0 * lt * lt * lt } else { 1.0 - (-2.0 * lt + 2.0).powi(3) / 2.0 }
}

#[no_mangle]
#[allow(static_mut_refs)]
pub extern "C" fn render(rgba: *const u8, asg: *const u32, lg: u32, k: u32, t: f32, out: *mut u8) {
    let side = 1usize << lg;
    let n = side * side;
    let kf = k as f32;
    let w = side * k as usize;
    let cells = w * w;
    let px = unsafe { rs(rgba, n * 4) };
    let a = unsafe { rs(asg, n) };
    let o = unsafe { rm(out, cells * 4) };
    let (pos, ga, gb) = unsafe { (&mut POS, &mut GA, &mut GB) };
    pos.resize(n * 2, 0.0);
    ga.resize(cells, NONE);
    gb.resize(cells, NONE);
    ga.fill(NONE);
    let m = side - 1;
    let lim = (w - 1) as f32;
    for j in 0..n {
        let s = a[j] as usize;
        let e = ease(t, s as u32);
        let sx = (s & m) as f32;
        let sy = (s >> lg) as f32;
        let x = (sx + ((j & m) as f32 - sx) * e + 0.5) * kf;
        let y = (sy + ((j >> lg) as f32 - sy) * e + 0.5) * kf;
        pos[j * 2] = x;
        pos[j * 2 + 1] = y;
        let cx = x.floor().clamp(0.0, lim) as usize;
        let cy = y.floor().clamp(0.0, lim) as usize;
        ga[cy * w + cx] = j as u32;
    }
    let mut step = w / 2;
    let mut extra = true;
    let (mut src, mut dst) = (ga, gb);
    while step > 0 {
        let st = step as isize;
        for cy in 0..w {
            let fy = cy as f32 + 0.5;
            for cx in 0..w {
                let fx = cx as f32 + 0.5;
                let mut best = src[cy * w + cx];
                let mut bd = f32::INFINITY;
                if best != NONE {
                    let b = best as usize * 2;
                    let dx = pos[b] - fx;
                    let dy = pos[b + 1] - fy;
                    bd = dx * dx + dy * dy;
                }
                for oy in -1isize..=1 {
                    let qy = cy as isize + oy * st;
                    if qy < 0 || qy >= w as isize {
                        continue;
                    }
                    for ox in -1isize..=1 {
                        if ox == 0 && oy == 0 {
                            continue;
                        }
                        let qx = cx as isize + ox * st;
                        if qx < 0 || qx >= w as isize {
                            continue;
                        }
                        let c = src[qy as usize * w + qx as usize];
                        if c == NONE || c == best {
                            continue;
                        }
                        let b = c as usize * 2;
                        let dx = pos[b] - fx;
                        let dy = pos[b + 1] - fy;
                        let d = dx * dx + dy * dy;
                        if d < bd {
                            bd = d;
                            best = c;
                        }
                    }
                }
                dst[cy * w + cx] = best;
            }
        }
        std::mem::swap(&mut src, &mut dst);
        if step == 1 && extra {
            extra = false;
        } else {
            step /= 2;
        }
    }
    for i in 0..cells {
        let c = src[i];
        let q = i * 4;
        if c == NONE {
            o[q] = 10;
            o[q + 1] = 10;
            o[q + 2] = 14;
        } else {
            let s = a[c as usize] as usize * 4;
            o[q] = px[s];
            o[q + 1] = px[s + 1];
            o[q + 2] = px[s + 2];
        }
        o[q + 3] = 255;
    }
}

#[no_mangle]
pub extern "C" fn gif_palette(rgba: *const u8, n: u32, pal: *mut u8, lut: *mut u8) {
    let n = n as usize;
    let px = unsafe { rs(rgba, n * 4) };
    let pal = unsafe { rm(pal, 768) };
    let lut = unsafe { rm(lut, 32768) };
    let step = (n / 262144).max(1);
    let mut cols: Vec<[u8; 3]> = (0..n).step_by(step).map(|i| [px[i * 4], px[i * 4 + 1], px[i * 4 + 2]]).collect();
    let m = cols.len();
    let mut boxes: Vec<(usize, usize)> = vec![(0, m)];
    let range = |c: &[[u8; 3]]| {
        let mut lo = [255u8; 3];
        let mut hi = [0u8; 3];
        for p in c {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        let r = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
        let ch = if r[0] >= r[1] && r[0] >= r[2] { 0 } else if r[1] >= r[2] { 1 } else { 2 };
        (r[ch] as usize, ch)
    };
    while boxes.len() < 256 {
        let mut best = usize::MAX;
        let mut score = 0usize;
        let mut bch = 0;
        for (i, &(a, b)) in boxes.iter().enumerate() {
            if b - a < 2 {
                continue;
            }
            let (r, ch) = range(&cols[a..b]);
            let s = r * r * (b - a);
            if r > 0 && s > score {
                score = s;
                best = i;
                bch = ch;
            }
        }
        if best == usize::MAX {
            break;
        }
        let (a, b) = boxes[best];
        cols[a..b].sort_unstable_by_key(|p| p[bch]);
        let m = a + (b - a) / 2;
        boxes[best] = (a, m);
        boxes.push((m, b));
    }
    pal.fill(0);
    for (i, &(a, b)) in boxes.iter().enumerate() {
        let mut s = [0u64; 3];
        for p in &cols[a..b] {
            for k in 0..3 {
                s[k] += p[k] as u64;
            }
        }
        let c = (b - a).max(1) as u64;
        for k in 0..3 {
            pal[i * 3 + k] = (s[k] / c) as u8;
        }
    }
    let np = boxes.len();
    for key in 0..32768usize {
        let r = (((key >> 10) & 31) << 3 | 4) as i32;
        let g = (((key >> 5) & 31) << 3 | 4) as i32;
        let b = ((key & 31) << 3 | 4) as i32;
        let mut bi = 0;
        let mut bd = i32::MAX;
        for i in 0..np {
            let dr = pal[i * 3] as i32 - r;
            let dg = pal[i * 3 + 1] as i32 - g;
            let db = pal[i * 3 + 2] as i32 - b;
            let d = 2 * dr * dr + 4 * dg * dg + 3 * db * db;
            if d < bd {
                bd = d;
                bi = i;
            }
        }
        lut[key] = bi as u8;
    }
}

static mut LZW: Vec<u32> = Vec::new();

struct Bits<'a> {
    out: &'a mut [u8],
    len: usize,
    block: [u8; 255],
    bl: usize,
    acc: u32,
    nb: u32,
}

impl<'a> Bits<'a> {
    fn byte(&mut self, b: u8) {
        self.block[self.bl] = b;
        self.bl += 1;
        if self.bl == 255 {
            self.flush();
        }
    }
    fn flush(&mut self) {
        if self.bl > 0 {
            self.out[self.len] = self.bl as u8;
            self.out[self.len + 1..self.len + 1 + self.bl].copy_from_slice(&self.block[..self.bl]);
            self.len += self.bl + 1;
            self.bl = 0;
        }
    }
    fn emit(&mut self, code: u32, size: u32) {
        self.acc |= code << self.nb;
        self.nb += size;
        while self.nb >= 8 {
            self.byte(self.acc as u8);
            self.acc >>= 8;
            self.nb -= 8;
        }
    }
}

#[no_mangle]
#[allow(static_mut_refs)]
pub extern "C" fn gif_lzw(rgba: *const u8, npx: u32, lut: *const u8, out: *mut u8, cap: u32) -> u32 {
    let npx = npx as usize;
    let px = unsafe { rs(rgba, npx * 4) };
    let lut = unsafe { rs(lut, 32768) };
    let table = unsafe { &mut LZW };
    if table.len() != 4096 * 256 {
        table.clear();
        table.resize(4096 * 256, 0);
    }
    let mut gen = table.iter().map(|v| v >> 12).max().unwrap_or(0) + 1;
    let idx = |i: usize| -> u32 {
        let r = (px[i * 4] >> 3) as usize;
        let g = (px[i * 4 + 1] >> 3) as usize;
        let b = (px[i * 4 + 2] >> 3) as usize;
        lut[(r << 10) | (g << 5) | b] as u32
    };
    let o = unsafe { rm(out, cap as usize) };
    o[0] = 8;
    let mut w = Bits { out: &mut o[1..], len: 0, block: [0; 255], bl: 0, acc: 0, nb: 0 };
    let clear = 256u32;
    let eoi = 257u32;
    let mut size = 9u32;
    let mut next = 258u32;
    w.emit(clear, size);
    if npx == 0 {
        w.emit(eoi, size);
    } else {
        let mut prefix = idx(0);
        for i in 1..npx {
            let k = idx(i);
            let key = (prefix as usize) << 8 | k as usize;
            let v = table[key];
            if v >> 12 == gen {
                prefix = v & 0xfff;
                continue;
            }
            w.emit(prefix, size);
            if next > (1 << size) - 1 && size < 12 {
                size += 1;
            }
            if next < 4096 {
                table[key] = (gen << 12) | next;
                next += 1;
            } else {
                w.emit(clear, size);
                gen += 1;
                next = 258;
                size = 9;
            }
            prefix = k;
        }
        w.emit(prefix, size);
        if next > (1 << size) - 1 && size < 12 {
            size += 1;
        }
        w.emit(eoi, size);
    }
    if w.nb > 0 {
        let b = w.acc as u8;
        w.byte(b);
    }
    w.flush();
    let l = w.len;
    o[1 + l] = 0;
    (l + 2) as u32
}
