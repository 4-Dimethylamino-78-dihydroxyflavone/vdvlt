//! Is this card, with this driver, computing what the model needs? Every
//! shader is run against the same arithmetic on the CPU (`check`), and the
//! tensor-core kernels are repeated for a while and each result compared
//! with the first (`soak`): a driver can be right once and wrong a few
//! seconds later, and only repeating finds that.
//!
//! Worth running once on a card or a driver that has not been tried.

use super::gpu::{Gpu, Run};
use super::ops::{self, cpu, tf, End, Ops, Weight};
use super::weights;
use std::time::Instant;

/// Repeatable noise in -1..1.
fn noise(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(747796405).wrapping_add(2891336453);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s >> 8) as f32 / 8388608.0 - 1.0
        })
        .collect()
}

/// Does the GPU result agree with the CPU one? With rounding on, both must
/// land on the same bf16 value or its neighbour (the two add in a different
/// order, so a sum sitting on a rounding edge can fall either way), and
/// nearly all must land on the same one.
fn agree(name: &str, got: &[f32], want: &[f32], round: bool) -> bool {
    let top = want.iter().fold(0f32, |a, &v| a.max(v.abs()));
    let (mut worst, mut off, mut bad) = (0f32, 0usize, 0usize);
    for (&a, &b) in got.iter().zip(want) {
        let d = (a - b).abs();
        worst = worst.max(d);
        off += (a != b) as usize;
        let slack = if round { b.abs() / 128.0 + 1e-5 * top } else { 1e-4 * top };
        bad += (!(d <= slack) || (round && a.to_bits() & 0xffff != 0)) as usize;
    }
    let share = 100.0 * off as f32 / want.len().max(1) as f32;
    let ok = got.len() == want.len() && bad == 0 && (!round || share < 5.0);
    let mode = if round { "bf16" } else { "f32 " };
    if round {
        println!("  {} {name:<34} {mode} worst {worst:.2e}, {share:.2}% one step apart", if ok { "ok  " } else { "FAIL" });
    } else {
        println!("  {} {name:<34} {mode} worst {worst:.2e} of {top:.2e}", if ok { "ok  " } else { "FAIL" });
    }
    ok
}

pub fn check(g: &Gpu) -> bool {
    let ops = Ops::new(g);
    let mut all = true;
    for round in [false, true] {
        let pre = |v: Vec<f32>| -> Vec<f32> { if round { v.into_iter().map(ops::bf).collect() } else { v } };

        // Linear: a width that is not a multiple of 4, outputs past one workgroup.
        for (end, name) in [(End::Plain, "linear"), (End::Bias, "linear + bias"), (End::GeluErf, "linear + gelu (erf)"), (End::GeluTanh, "linear + gelu (tanh)"), (End::BiasRelu, "linear + bias + relu")] {
            let (m, k, n) = (70, 38, 100);
            let (x, w, b) = (pre(noise(m * k, 1)), pre(noise(n * k, 2)), pre(noise(n, 3)));
            let (xb, wb, bb, yb) = (g.upload(&x), g.upload(&w), g.upload(&b), g.scratch(m * n));
            let mut run = Run::new(g);
            ops.linear(&mut run, &xb, &Weight::plain(wb.clone()), Some(&bb), &yb, m, k, n, end, round);
            run.flush();
            all &= agree(name, &g.read(&yb, m * n), &cpu::linear(&x, &w, &b, m, k, n, end, round), round);
        }

        // Layer norm.
        {
            let (rows, d) = (130, 768);
            let x: Vec<f32> = pre(noise(rows * d, 4).iter().map(|v| v * 3.0 + 0.5).collect());
            let (ga, be) = (pre(noise(d, 5)), pre(noise(d, 6)));
            let (xb, gb, bb, yb) = (g.upload(&x), g.upload(&ga), g.upload(&be), g.scratch(rows * d));
            let mut run = Run::new(g);
            ops.norm(&mut run, &xb, &gb, &bb, &yb, rows, d, 1e-6, round);
            run.flush();
            all &= agree("layer norm", &g.read(&yb, rows * d), &cpu::norm(&x, &ga, &be, d, 1e-6, round), round);
        }

        // Attention: two frames, two heads, soft and sharp rows.
        for (gain, name) in [(1.0, "attention"), (12.0, "attention, sharp rows")] {
            let (frames, t, heads) = (2, 70, 2);
            let d = heads * 64;
            let qkv: Vec<f32> = pre(noise(frames * t * 3 * d, 7).iter().map(|v| v * gain).collect());
            let (qb, yb) = (g.upload(&qkv), g.scratch(frames * t * d));
            let mut run = Run::new(g);
            ops.attn(&mut run, &qb, &yb, frames, t, heads, 0.125, round);
            run.flush();
            let tiled = g.read(&yb, frames * t * d);
            all &= agree(name, &tiled, &cpu::attn(&qkv, frames, t, heads, 0.125, round), round);
            // The tiled kernels against the one-pass kernel: same order of
            // arithmetic, so the same bits.
            let pb = g.scratch(frames * t * d);
            let mut run = Run::new(g);
            ops.attn_plain(&mut run, &qb, &pb, frames, t, heads, 0.125, round);
            run.flush();
            let plain = g.read(&pb, frames * t * d);
            let same = tiled.iter().zip(&plain).filter(|(a, b)| a.to_bits() == b.to_bits()).count();
            println!("       {name}: tiled against one pass, {:.2}% of bits the same", 100.0 * same as f64 / plain.len() as f64);
            all &= agree(&format!("{name}, one pass"), &plain, &cpu::attn(&qkv, frames, t, heads, 0.125, round), round);
        }

        // The fast linear kernel (widths that are a multiple of 4), rows and
        // columns that do not fill its 4 x 4 blocks.
        for (end, name) in [(End::Plain, "linear, fast"), (End::GeluTanh, "linear + gelu (tanh), fast")] {
            let (m, k, n) = (70, 40, 102);
            let (x, w, b) = (pre(noise(m * k, 32)), pre(noise(n * k, 33)), pre(noise(n, 34)));
            let (xb, wb, bb, yb) = (g.upload(&x), g.upload(&w), g.upload(&b), g.scratch(m * n));
            let mut run = Run::new(g);
            ops.linear(&mut run, &xb, &Weight::plain(wb.clone()), Some(&bb), &yb, m, k, n, end, round);
            run.flush();
            all &= agree(name, &g.read(&yb, m * n), &cpu::linear(&x, &w, &b, m, k, n, end, round), round);
        }

        // A linear layer large enough for tensor cores (in the CUDA rounding
        // mode, on a card that has them), rows that do not fill its tiles.
        for (end, name) in [(End::Plain, "linear, large"), (End::GeluTanh, "linear + gelu (tanh), large")] {
            let (m, k, n) = (200, 64, 384);
            let (x, w, b) = (pre(noise(m * k, 37)), pre(noise(n * k, 38)), pre(noise(n, 39)));
            // As the weight file hands a matrix over: bf16 bit patterns.
            let raw = if round { weights::Raw::bf16(w.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect()) } else { weights::Raw::Full(w.clone()) };
            let (xb, wt, bb, yb) = (g.upload(&x), ops.weight(g, &raw, n, k, round), g.upload(&b), g.scratch(m * n));
            let mut run = Run::new(g);
            ops.linear(&mut run, &xb, &wt, Some(&bb), &yb, m, k, n, end, round);
            run.flush();
            all &= agree(name, &g.read(&yb, m * n), &cpu::linear(&x, &w, &b, m, k, n, end, round), round);
        }

        // A 3x3 filter read as the file stores it and reordered on the card,
        // with rows wider than its inputs.
        {
            let (cout, cin, cw) = (64, 22, 24);
            let w = pre(noise(cout * cin * 9, 44));
            let raw = if round { weights::Raw::bf16(w.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect()) } else { weights::Raw::Full(w.clone()) };
            let (h, wd) = (5, 33);
            let x = pre(noise(h * wd * cw, 45));
            let (xb, wb, yb) = (g.upload(&x), ops.filter(g, &raw, cout, cin, cw, round), g.scratch(h * wd * cout));
            let mut run = Run::new(g);
            ops.conv3(&mut run, &xb, &wb, &yb, h, wd, cw, cout, round);
            run.flush();
            all &= agree("3x3 filter from the file", &g.read(&yb, h * wd * cout), &cpu::conv3(&x, &cpu::filter(&w, cout, cin, cw, round), h, wd, cw, cout, round), round);
        }

        // A 3x3 convolution large enough for tensor cores: a width and a
        // channel count that do not fill its tiles.
        {
            let (h, w, cin, cout) = (11, 37, 20, 64);
            let (x, wt) = (pre(noise(h * w * cin, 40)), pre(noise(cout * 9 * cin, 41)));
            let (xb, wb, yb) = (g.upload(&x), ops.conv_weight(g, g.upload(&wt), cout, cin, round), g.scratch(h * w * cout));
            let mut run = Run::new(g);
            ops.conv3(&mut run, &xb, &wb, &yb, h, w, cin, cout, round);
            run.flush();
            all &= agree("3x3 convolution, large", &g.read(&yb, h * w * cout), &cpu::conv3(&x, &wt, h, w, cin, cout, round), round);
        }

        // The fast 3x3 convolution: pixels and channels that do not fill its blocks.
        {
            let (h, w, cin, cout) = (7, 9, 24, 70);
            let (x, wt) = (pre(noise(h * w * cin, 35)), pre(noise(cout * 9 * cin, 36)));
            let (xb, wb, yb) = (g.upload(&x), ops.conv_weight(g, g.upload(&wt), cout, cin, round), g.scratch(h * w * cout));
            let mut run = Run::new(g);
            ops.conv3(&mut run, &xb, &wb, &yb, h, w, cin, cout, round);
            run.flush();
            all &= agree("3x3 convolution, fast", &g.read(&yb, h * w * cout), &cpu::conv3(&x, &wt, h, w, cin, cout, round), round);
        }

        // Query/key preparation, without and with rotation by patch position.
        for (pw, name) in [(0, "q/k norm"), (3, "q/k norm + rotation")] {
            let (rows, heads, p) = (2 * 11, 2, 11); // 5 special tokens + a 2 x 3 grid
            let d = heads * 64;
            let qkv: Vec<f32> = pre(noise(rows * 3 * d, 12).iter().map(|v| v * 2.0).collect());
            let (bias, qn, rope) = (pre(noise(3 * d, 13)), pre(noise(256, 14)), weights::rope(8));
            let (qb, bb, nb, rb, yb) = (g.upload(&qkv), g.upload(&bias), g.upload(&qn), g.upload(&rope), g.scratch(rows * 3 * d));
            let mut run = Run::new(g);
            ops.qkprep(&mut run, &qb, &bb, &nb, &rb, &yb, rows, heads, 1e-5, pw, p, round);
            run.flush();
            all &= agree(name, &g.read(&yb, rows * 3 * d), &cpu::qkprep(&qkv, &bias, &qn, &rope, heads, 1e-5, pw, p, round), round);
        }

        // Channel gains.
        {
            let (rows, d) = (70, 128);
            let (x, sc) = (pre(noise(rows * d, 15)), noise(d, 16));
            let (xb, sb) = (g.upload(&x), g.upload(&sc));
            let mut run = Run::new(g);
            ops.scale(&mut run, &xb, &sb, rows, d, round);
            run.flush();
            all &= agree("channel gains", &g.read(&xb, rows * d), &cpu::scale(&x, &sc, d, round), round);
        }

        // Skip connection.
        {
            let (rows, d) = (70, 128);
            let (x, dl, b, ga) = (pre(noise(rows * d, 8)), pre(noise(rows * d, 9)), pre(noise(d, 10)), pre(noise(d, 11)));
            let (xb, db, bb, gb) = (g.upload(&x), g.upload(&dl), g.upload(&b), g.upload(&ga));
            let mut run = Run::new(g);
            ops.residual(&mut run, &xb, &db, &bb, &gb, rows, d, round);
            run.flush();
            all &= agree("skip connection", &g.read(&xb, rows * d), &cpu::residual(&x, &dl, &b, &ga, d, round), round);
        }

        // The heads' skip connection: no gain, summed left to right.
        {
            let (rows, d) = (70, 128);
            let (x, dl, b) = (pre(noise(rows * d, 17)), pre(noise(rows * d, 18)), noise(d, 19));
            let (xb, db, bb) = (g.upload(&x), g.upload(&dl), g.upload(&b));
            let mut run = Run::new(g);
            ops.skip(&mut run, &xb, &db, &bb, rows, d, round);
            run.flush();
            all &= agree("skip connection, plain", &g.read(&xb, rows * d), &cpu::skip(&x, &dl, &b, d, round), round);
        }

        // Transposed convolution: odd sizes and a channel count that is not a
        // multiple of 4, then sizes the tensor cores take (with rows to pad).
        for (name, hi, wi, cprev, cout) in [("transposed convolution", 5, 7, 38, 70), ("transposed convolution, large", 9, 11, 64, 48)] {
            let x = pre(noise(hi * wi * cprev, 20));
            let w: Vec<f32> = noise(4 * cout * (cprev + 2), 21).iter().map(|&v| if round { tf(v) } else { v }).collect();
            let uv: Vec<f32> = noise(hi * wi * 2, 22).iter().map(|&v| if round { tf(v) } else { v }).collect();
            let b = noise(cout, 23);
            let (xb, wb, ub, bb, yb) = (g.upload(&x), ops.convt_weight(g, &w, cprev, cout, round), g.upload(&uv), g.upload(&b), g.scratch(4 * hi * wi * cout));
            let mut run = Run::new(g);
            ops.convt(&mut run, &xb, &wb, &ub, &bb, &yb, hi, wi, cprev, cout, round);
            run.flush();
            all &= agree(name, &g.read(&yb, 4 * hi * wi * cout), &cpu::convt(&x, &w, &uv, &b, hi, wi, cprev, cout, round), round);
        }

        // 3x3 convolution, borders included.
        {
            let (h, w, cin, cout) = (6, 9, 22, 70);
            let (x, wt) = (pre(noise(h * w * cin, 24)), pre(noise(cout * 9 * cin, 25)));
            let (xb, wb, yb) = (g.upload(&x), ops.conv_weight(g, g.upload(&wt), cout, cin, round), g.scratch(h * w * cout));
            let mut run = Run::new(g);
            ops.conv3(&mut run, &xb, &wb, &yb, h, w, cin, cout, round);
            run.flush();
            all &= agree("3x3 convolution", &g.read(&yb, h * w * cout), &cpu::conv3(&x, &wt, h, w, cin, cout, round), round);
        }

        // Per-channel (x + a) * b + d, with relu.
        {
            let (rows, c) = (70, 96);
            let (x, t) = (pre(noise(rows * c, 26)), noise(3 * c, 27));
            let (xb, tb, yb) = (g.upload(&x), g.upload(&t), g.scratch(rows * c));
            let mut run = Run::new(g);
            ops.chan(&mut run, &xb, &tb, &yb, rows, c, true, round);
            run.flush();
            all &= agree("channel table + relu", &g.read(&yb, rows * c), &cpu::chan(&x, &t, c, true, round), round);
        }

        // Group norm's channel table, with and without a bias folded in,
        // against one f64 pass. The numbers sit far from zero so that a sum
        // which lost digits would show.
        for (grps, biased, seed) in [(2, true, 28), (1, false, 60)].into_iter().filter(|_| !round) {
            let (h, w, c) = (13, 21, 64);
            let x: Vec<f32> = noise(h * w * c, seed).iter().map(|v| v + 3.0).collect();
            let (b, gamma, beta) = (noise(c, seed + 1), noise(c, seed + 2), noise(c, seed + 3));
            let (xb, bb, gb, tb) = (g.upload(&x), g.upload(&b), g.upload(&[&gamma[..], &beta[..]].concat()), g.scratch(3 * c));
            let mut run = Run::new(g);
            ops.group_norm(&mut run, &xb, biased.then_some(&bb), &gb, &tb, h, w, c, grps, 1e-5);
            run.flush();
            let want = cpu::group_norm(&x, biased.then_some(&b[..]), &gamma, &beta, c, grps, 1e-5);
            all &= agree("group norm table", &g.read(&tb, 3 * c), &want, false);
        }

        // Resize with the two position channels appended.
        {
            let (hi, wi, ho, wo, c, co) = (5, 7, 11, 16, 6, 12);
            let (x, uv) = (pre(noise(hi * wi * c, 30)), pre(noise(ho * wo * 2, 31)));
            let (xb, ub, yb) = (g.upload(&x), g.upload(&uv), g.scratch(ho * wo * co));
            let mut run = Run::new(g);
            ops.resize(&mut run, &xb, &ub, &yb, hi, wi, ho, wo, c, co, round);
            run.flush();
            all &= agree("resize + position channels", &g.read(&yb, ho * wo * co), &cpu::resize(&x, &uv, hi, wi, ho, wo, c, co, round), round);
        }
    }
    all
}

/// One repeat against the first: how many numbers differ, and which rows
/// (mod 16) of width `n` they sit in.
fn differ(first: &mut Option<Vec<f32>>, got: Vec<f32>, n: usize) -> (usize, u16) {
    let Some(f) = first else {
        *first = Some(got);
        return (0, 0);
    };
    let (mut cnt, mut rows) = (0, 0u16);
    for (i, (a, b)) in got.iter().zip(f.iter()).enumerate() {
        if a.to_bits() != b.to_bits() {
            cnt += 1;
            rows |= 1 << ((i / n) % 16);
        }
    }
    (cnt, rows)
}

fn tell(name: &str, t0: Instant, reps: usize, bad: &[(f64, usize, u16)]) -> bool {
    println!("  {name}: {} of {reps} repeats differ from the first in {:.1} s", bad.len(), t0.elapsed().as_secs_f64());
    if let (Some(a), Some(b)) = (bad.first(), bad.last()) {
        let rows = bad.iter().fold(0u16, |m, b| m | b.2);
        let most = bad.iter().map(|b| b.1).max().unwrap_or(0);
        let hit: Vec<String> = (0..16).filter(|r| rows >> r & 1 == 1).map(|r| r.to_string()).collect();
        println!("    from {:.2} s to {:.2} s, up to {most} numbers a repeat, rows mod 16: {}", a.0, b.0, hit.join(" "));
    }
    bad.is_empty()
}

/// Repeat the tensor-core kernels for `secs` each and compare every result
/// with the first, bit for bit.
pub fn soak(g: &Gpu, secs: f64, which: &str) -> bool {
    let ops = Ops::new(g);
    let mut all = true;
    let half = |w: &[f32]| weights::Raw::bf16(w.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect());
    let bfv = |v: Vec<f32>| -> Vec<f32> { v.into_iter().map(ops::bf).collect() };
    if which == "all" || which == "gemm" {
        for (m, k, n) in [(2048usize, 1024usize, 4096usize), (4096, 768, 3072)] {
            let (x, w, b) = (bfv(noise(m * k, 1)), bfv(noise(n * k, 2)), bfv(noise(n, 3)));
            let (xb, wt, bb, yb) = (g.upload(&x), ops.weight(g, &half(&w), n, k, true), g.upload(&b), g.scratch(m * n));
            let (t0, mut first, mut reps, mut bad) = (Instant::now(), None, 0, Vec::new());
            while t0.elapsed().as_secs_f64() < secs {
                let mut run = Run::new(g);
                ops.linear(&mut run, &xb, &wt, Some(&bb), &yb, m, k, n, End::Bias, true);
                run.flush();
                let d = differ(&mut first, g.read(&yb, m * n), n);
                reps += 1;
                if d.0 > 0 { bad.push((t0.elapsed().as_secs_f64(), d.0, d.1)); }
            }
            all &= tell(&format!("linear {m}x{k}x{n}"), t0, reps, &bad);
        }
    }
    if which == "all" || which == "conv" {
        let (h, w, cin, cout) = (128usize, 192usize, 256usize, 256usize);
        let (x, wt) = (bfv(noise(h * w * cin, 40)), bfv(noise(cout * 9 * cin, 41)));
        let (xb, wb, yb) = (g.upload(&x), ops.conv_weight(g, g.upload(&wt), cout, cin, true), g.scratch(h * w * cout));
        let (t0, mut first, mut reps, mut bad) = (Instant::now(), None, 0, Vec::new());
        while t0.elapsed().as_secs_f64() < secs {
            let mut run = Run::new(g);
            ops.conv3(&mut run, &xb, &wb, &yb, h, w, cin, cout, true);
            run.flush();
            let d = differ(&mut first, g.read(&yb, h * w * cout), cout);
            reps += 1;
            if d.0 > 0 { bad.push((t0.elapsed().as_secs_f64(), d.0, d.1)); }
        }
        all &= tell(&format!("3x3 convolution {h}x{w}, {cin} to {cout}"), t0, reps, &bad);
    }
    if which == "all" || which == "attn" {
        let (frames, t, heads) = (1usize, 4000usize, 12usize);
        let d = heads * 64;
        let qkv = bfv(noise(frames * t * 3 * d, 7));
        let (qb, yb) = (g.upload(&qkv), g.scratch(frames * t * d));
        let (t0, mut first, mut reps, mut bad) = (Instant::now(), None, 0, Vec::new());
        while t0.elapsed().as_secs_f64() < secs {
            let mut run = Run::new(g);
            ops.attn(&mut run, &qb, &yb, frames, t, heads, 0.125, true);
            run.flush();
            let df = differ(&mut first, g.read(&yb, frames * t * d), d);
            reps += 1;
            if df.0 > 0 { bad.push((t0.elapsed().as_secs_f64(), df.0, df.1)); }
        }
        all &= tell(&format!("attention {t} tokens x {heads} heads"), t0, reps, &bad);
    }
    all
}
