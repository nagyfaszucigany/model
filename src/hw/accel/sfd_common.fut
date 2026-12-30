let sanitize_f32 (v: f32) : f32 =
  assert (!f32.isnan v && !f32.isinf v) v

let finite32 (v: f64) : f32 =
  let largest = 3.4028234663852886e38f64
  in assert (!f64.isnan v && f64.abs v <= largest) (f32.f64 v)

let wide (x: f32) = f64.f32 (sanitize_f32 x)

type optimizer = {lr:f64, beta:f64, gamma:f64, mc:f64, fc:f64, eps:f64, trust:f64, floor:f64}

let coefficients (lr: f32) (beta: f32) (gamma: f32) (step: i64)
                 (eps: f32) (trust: f32) (floor: f32) : optimizer =
  let decay v = f64.f32 (f32.max 0 (f32.min 0.99999994f32 (sanitize_f32 v)))
  let b = decay beta
  let g = decay gamma
  let t = f64.i64 (i64.max 1 step)
  in {lr=f64.max 0 (wide lr), beta=b, gamma=g, mc=1-b f64.** t, fc=1-g f64.** t,
      eps=f64.max 1e-12 (wide eps), trust=f64.max 0 (f64.min 1 (wide trust)),
      floor=f64.max 1e-12 (wide floor)}

let momentum_next (p: optimizer) (m: f32) (g: f32) =
  finite32 (p.beta * wide m + (1-p.beta) * wide g)

let trust_scale (p: optimizer) (w: f32) (delta: f64) =
  let limit = p.trust * f64.max p.floor (f64.abs (wide w))
  in if f64.abs delta > limit then limit / f64.abs delta else 1f64

let apply_step (weight: f32) (delta: f64) (factor: f64) =
  let updated = f32.f64 (wide weight - factor * delta)
  in sanitize_f32 updated

let cap_fisher_diag (v: f64) =
  f32.f64 (f64.min 1e6 (f64.max 0 v))

let fisher_block (a: f64) (b: f64) (c: f64) =
  let aa = cap_fisher_diag a
  let cc = cap_fisher_diag c
  let product = f64.f32 aa * f64.f32 cc
  let bound = f64.sqrt product
  let cross = f32.f64 (f64.max (-bound) (f64.min bound b))
  let bb = if f64.f32 cross * f64.f32 cross > product
           then f32.from_bits (f32.to_bits cross - 1u32) else cross
  in [aa,bb,cc]

let sfd_block_2x2_update [width] (p: optimizer) (w: [2]f32) (sample: [width]f32) (m: [2]f32) (f: [3]f32)
                         : ([2]f32, [2]f32, [3]f32) =
  let g = assert (width==2 || width==5) [sample[0],sample[1]]
  let mn = map2 (momentum_next p) m g
  let prev = fisher_block (wide f[0]) (wide f[1]) (wide f[2])
  let gw = wide g[0]
  let gb = wide g[1]
  let blend i x = p.gamma * f64.f32 prev[i] + (1-p.gamma) * x
  let (aa,ab,bb) = if width==5 then (wide sample[2],wide sample[3],wide sample[4])
                   else (gw*gw,gw*gb,gb*gb)
  let fn = fisher_block (blend 0 aa) (blend 1 ab) (blend 2 bb)
  let a = f64.f32 fn[0]
  let b = f64.f32 fn[1]
  let c = f64.f32 fn[2]
  let lam = p.eps * p.fc
  let det = (a*c - b*b) + lam * (a + c + lam)
  let x = f64.f32 mn[0]
  let y = f64.f32 mn[1]
  let rate = p.lr * p.fc / p.mc
  let dw = rate * ((c*x - b*y) + lam*x) / det
  let db = rate * ((a*y - b*x) + lam*y) / det
  let factor = f64.min (trust_scale p w[0] dw) (trust_scale p w[1] db)
  in ([apply_step w[0] dw factor, apply_step w[1] db factor], mn, fn)
