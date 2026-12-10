//! Rejoue en natif les calculs d'un rendu du Studio (journal ?trace=1 de upscaler-extension/test/studio.js) :
//! même suite de paires et d'images intermédiaires, sur les mêmes images (ffmpeg, réduites à la définition de travail).
//! Réseaux sur TensorRT for RTX (ONNX de tools/nakawari/native_graph.py : pair, rife, fuse), splatting par un noyau
//! CUDA compilé à l'exécution (NVRTC) : TensorRT n'a pas l'addition par dispersion. Toutes les données restent sur la
//! carte ; seules les images source montent (et les images calculées descendent avec --out).
//!
//!   replay <onnxruntime.dll> <providers_nv_tensorrt_rtx.dll> <dossier onnx> <vidéo> <journal.json> [--fps 23.976]
//!          [--out sortie.mp4] [--keep N]
use cudarc::driver::{result as cu, CudaContext, LaunchConfig, PushKernelArg};
use half::f16;
use ort::{
    memory::{AllocationDevice, Allocator, AllocatorType, MemoryInfo, MemoryType},
    session::Session,
    value::Tensor,
};
use std::io::{Read, Write};
use std::process::{Command, Stdio};
use std::time::Instant;

const EP: &str = "NvTensorRTRTXExecutionProvider";
const W: usize = 1280;
const H: usize = 768;
const VH: usize = 720; // hauteur utile (le reste : remplissage à un multiple de 128)
const W2: usize = W / 2;
const H2: usize = H / 2;

const KERNELS: &str = r#"
// sans en-têtes CUDA (NVRTC seul) : f16 en entiers 16 bits, conversions PTX
typedef unsigned short __half;
__device__ __forceinline__ float __half2float(__half x) { float f; asm("{ .reg .b16 t; mov.b16 t, %1; cvt.f32.f16 %0, t; }" : "=f"(f) : "h"(x)); return f; }
__device__ __forceinline__ __half __float2half(float f) { __half x; asm("{ .reg .b16 t; cvt.rn.f16.f32 t, %1; mov.b16 %0, t; }" : "=h"(x) : "f"(f)); return x; }
// image pleine taille → demi-taille (bilinéaire 0,5 sans coins alignés = moyenne 2×2)
extern "C" __global__ void halve(const __half* a, __half* o, int w, int h, int c) {
  int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
  int w2 = w / 2, h2 = h / 2;
  if (x >= w2 || y >= h2) return;
  for (int k = 0; k < c; k++) {
    const __half* p = a + (size_t)k * w * h;
    float s = __half2float(p[(2*y)*w + 2*x]) + __half2float(p[(2*y)*w + 2*x+1]) + __half2float(p[(2*y+1)*w + 2*x]) + __half2float(p[(2*y+1)*w + 2*x+1]);
    o[(size_t)k * w2 * h2 + y * w2 + x] = __float2half(0.25f * s);
  }
}
// mouvement et métrique au temps s, aux trois niveaux (1, 1/2, 1/4) : F en px du niveau, Z
extern "C" __global__ void levels(const __half* f, const __half* m, float s, float* F0, float* Z0, float* F1, float* Z1, float* F2, float* Z2, int w, int h) {
  int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
  int n = w * h;
  if (x < w && y < h) {
    int i = y * w + x;
    F0[i] = s * __half2float(f[i]); F0[n + i] = s * __half2float(f[n + i]); Z0[i] = s * __half2float(m[i]);
  }
  int w1 = w / 2, h1 = h / 2;
  if (x < w1 && y < h1) {   // 0,5 : moyenne 2×2, mouvement ×0,5
    int n1 = w1 * h1, i = y * w1 + x;
    for (int c = 0; c < 3; c++) {
      const __half* p = c < 2 ? f + c * n : m;
      float v = 0.25f * (__half2float(p[(2*y)*w + 2*x]) + __half2float(p[(2*y)*w + 2*x+1]) + __half2float(p[(2*y+1)*w + 2*x]) + __half2float(p[(2*y+1)*w + 2*x+1]));
      if (c < 2) F1[c * n1 + i] = 0.5f * s * v; else Z1[i] = s * v;
    }
  }
  int w2 = w / 4, h2 = h / 4;
  if (x < w2 && y < h2) {   // 0,25 : échantillon en 4x+1,5 = moyenne des pixels 4x+1 et 4x+2, mouvement ×0,25
    int n2 = w2 * h2, i = y * w2 + x;
    for (int c = 0; c < 3; c++) {
      const __half* p = c < 2 ? f + c * n : m;
      float v = 0.25f * (__half2float(p[(4*y+1)*w + 4*x+1]) + __half2float(p[(4*y+1)*w + 4*x+2]) + __half2float(p[(4*y+2)*w + 4*x+1]) + __half2float(p[(4*y+2)*w + 4*x+2]));
      if (c < 2) F2[c * n2 + i] = 0.25f * s * v; else Z2[i] = s * v;
    }
  }
}
// softmax splatting : chaque pixel source ajoute (x·e, e) à ses 4 voisins d'arrivée (acc : C+1 plans f32, à zéro)
extern "C" __global__ void splat(const __half* src, int C, const float* F, const float* Z, float* acc, int w, int h) {
  int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= w || y >= h) return;
  int n = w * h, i = y * w + x;
  float e = __expf(Z[i]);
  float gx = x + F[i], gy = y + F[n + i];
  float x0 = floorf(gx), y0 = floorf(gy);
  for (int d = 0; d < 4; d++) {
    float ix = x0 + (d & 1), iy = y0 + (d >> 1);
    if (ix < 0 || iy < 0 || ix >= w || iy >= h) continue;
    float wt = (1.f - fabsf(gx - ix)) * (1.f - fabsf(gy - iy)) * e;
    int j = (int)iy * w + (int)ix;
    for (int c = 0; c < C; c++) atomicAdd(acc + (size_t)c * n + j, __half2float(src[(size_t)c * n + i]) * wt);
    atomicAdd(acc + (size_t)C * n + j, wt);
  }
}
// division par le poids, en f16, vers les plans de sortie (dst : déjà décalé au premier canal voulu)
extern "C" __global__ void kira_norm(const float* acc, int C, __half* dst, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float d = acc[(size_t)C * n + i] + 1e-7f;
  for (int c = 0; c < C; c++) dst[(size_t)c * n + i] = __float2half(acc[(size_t)c * n + i] / d);
}
"#;

fn gpu_mem() -> ort::Result<MemoryInfo<'static>> {
    MemoryInfo::new(AllocationDevice::CUDA, 0, AllocatorType::Device, MemoryType::Default)
}

type T16 = Tensor<f16>;
fn ptr(t: &T16) -> u64 {
    t.data_ptr() as u64
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let opt = |k: &str| args.iter().position(|a| a == k).map(|i| args[i + 1].clone());
    let (ort_dll, ep_dll, dir, video, trace) = (&args[1], &args[2], &args[3], &args[4], &args[5]);
    let fps: f64 = opt("--fps").map(|v| v.parse().unwrap()).unwrap_or(24000.0 / 1001.0);
    let out_path = opt("--out");

    // ---- images source (ffmpeg : réduites à 1280×720, comme la définition de travail du Studio) ----
    let t0 = Instant::now();
    let mut ff = Command::new("ffmpeg")
        .args(["-v", "error", "-i", video, "-vf", &format!("scale={W}:{VH}:flags=area"), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
        .stdout(Stdio::piped())
        .spawn()?;
    let mut raw = Vec::new();
    ff.stdout.take().unwrap().read_to_end(&mut raw)?;
    ff.wait()?;
    let fsz = W * VH * 3;
    let frames: Vec<Vec<f16>> = raw
        .chunks_exact(fsz)
        .map(|rgb| {
            // NCHW f16 0..1, bas rempli en répétant la dernière ligne
            let mut v = vec![f16::ZERO; 3 * W * H];
            for c in 0..3 {
                for y in 0..H {
                    let sy = y.min(VH - 1);
                    for x in 0..W {
                        v[c * W * H + y * W + x] = f16::from_f32(rgb[(sy * W + x) * 3 + c] as f32 / 255.0);
                    }
                }
            }
            v
        })
        .collect();
    println!("{} images décodées en {:.1} s", frames.len(), t0.elapsed().as_secs_f64());

    let trace: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(trace)?)?;
    let pairs = trace.as_array().unwrap();

    // ---- ONNX Runtime + TensorRT for RTX ----
    let env = ort::init_from(ort_dll).expect("onnxruntime.dll").with_name("kira-replay").build()?;
    env.register_ep_library(EP, ep_dll)?;
    let is_trt = |d: &ort::device::Device| d.ep().map(|e| e == EP).unwrap_or(false);
    let t1 = Instant::now();
    let open = |n: &str| -> ort::Result<Session> {
        Session::builder(&env)?.with_devices(env.devices().filter(is_trt), None)?.commit_from_file(format!("{dir}/{n}-{W}x{H}.onnx"))
    };
    let mut pair = open("pair")?;
    let mut rife = open("rife")?;
    let mut fuse = open("fuse")?;
    println!("réseaux prêts en {:.1} s", t1.elapsed().as_secs_f64());

    let alloc = Allocator::new(&pair, gpu_mem()?)?;
    let t = |sh: [i64; 4]| T16::new(&alloc, sh);
    let (w2, h2) = (W2 as i64, H2 as i64);
    let a = t([1, 3, H as i64, W as i64])?;
    let b = t([1, 3, H as i64, W as i64])?;
    let tt = t([1, 1, 1, 1])?;
    let names = ["f01", "f10", "m0", "m1", "fa1", "fa2", "fa3", "fb1", "fb2", "fb3"];
    let shapes = [[1, 2, h2, w2], [1, 2, h2, w2], [1, 1, h2, w2], [1, 1, h2, w2], [1, 64, h2, w2], [1, 128, h2 / 2, w2 / 2], [1, 192, h2 / 4, w2 / 4], [1, 64, h2, w2], [1, 128, h2 / 2, w2 / 2], [1, 192, h2 / 4, w2 / 4]];
    let mut po: Vec<T16> = shapes.iter().map(|s| t(*s)).collect::<ort::Result<_>>()?;
    let mut mid = t([1, 3, h2, w2])?;
    let (i1, i2) = (t([1, 3, h2, w2])?, t([1, 3, h2, w2])?);
    let g1 = t([1, 128, h2, w2])?;
    let g2 = t([1, 256, h2 / 2, w2 / 2])?;
    let g3 = t([1, 384, h2 / 4, w2 / 4])?;
    let mut out = t([1, 3, H as i64, W as i64])?;

    let mut pb = pair.create_binding()?;
    pb.bind_input("a", &a)?;
    pb.bind_input("b", &b)?;
    for (n, v) in names.iter().zip(po.iter_mut()) {
        pb.bind_output(*n, v.view_mut())?;
    }
    let mut rb = rife.create_binding()?;
    rb.bind_input("a", &a)?;
    rb.bind_input("b", &b)?;
    rb.bind_input("t", &tt)?;
    rb.bind_output("mid", mid.view_mut())?;
    let mut fb = fuse.create_binding()?;
    for (n, v) in [("i1", &i1), ("mid", &mid), ("i2", &i2), ("g1", &g1), ("g2", &g2), ("g3", &g3)] {
        fb.bind_input(n, v)?;
    }
    fb.bind_output("out", out.view_mut())?;

    // ---- noyaux CUDA ----
    let ctx = CudaContext::new(0)?;
    let st = ctx.default_stream();
    let ptx = cudarc::nvrtc::compile_ptx(KERNELS)?;
    let module = ctx.load_module(ptx)?;
    let (k_halve, k_levels, k_splat, k_norm) = (module.load_function("halve")?, module.load_function("levels")?, module.load_function("splat")?, module.load_function("kira_norm")?);
    let n0 = W2 * H2;
    let h0 = st.alloc_zeros::<u16>(3 * n0)?;
    let h1 = st.alloc_zeros::<u16>(3 * n0)?;
    let lv: Vec<_> = (0..12).map(|i| st.alloc_zeros::<f32>(if i % 2 == 0 { 2 * n0 } else { n0 })).collect::<Result<_, _>>()?;
    let acc = st.alloc_zeros::<f32>(65 * n0)?;
    let grid2 = |w: usize, h: usize| LaunchConfig { grid_dim: (w.div_ceil(16) as u32, h.div_ceil(16) as u32, 1), block_dim: (16, 16, 1), shared_mem_bytes: 0 };
    use cudarc::driver::DevicePtr;
    let dp = |s: &cudarc::driver::CudaSlice<f32>| s.device_ptr(&st).0;
    let dph = |s: &cudarc::driver::CudaSlice<u16>| s.device_ptr(&st).0;

    // splatting d'une paire au temps tm : i1, i2, g1, g2, g3
    let do_splat = |tm: f32| -> Result<(), Box<dyn std::error::Error>> {
        let (wi, hi) = (W2 as i32, H2 as i32);
        unsafe {
            let (pa, pbp) = (ptr(&a), ptr(&b));
            st.launch_builder(&k_halve).arg(&pa).arg(&dph(&h0)).arg(&(W as i32)).arg(&(H as i32)).arg(&3i32).launch(grid2(W2, H2))?;
            st.launch_builder(&k_halve).arg(&pbp).arg(&dph(&h1)).arg(&(W as i32)).arg(&(H as i32)).arg(&3i32).launch(grid2(W2, H2))?;
            for side in 0..2 {
                let s = if side == 0 { tm } else { 1.0 - tm };
                let (f, m) = (ptr(&po[side]), ptr(&po[2 + side]));
                let l = &lv[side * 6..side * 6 + 6];
                st.launch_builder(&k_levels).arg(&f).arg(&m).arg(&s).arg(&dp(&l[0])).arg(&dp(&l[1])).arg(&dp(&l[2])).arg(&dp(&l[3])).arg(&dp(&l[4])).arg(&dp(&l[5])).arg(&wi).arg(&hi).launch(grid2(W2, H2))?;
            }
            // (source, canaux, niveau, sortie, décalage en canaux)
            let jobs: [(u64, i32, usize, usize, u64, usize); 8] = [
                (dph(&h0), 3, 0, 0, ptr(&i1), 0),
                (dph(&h1), 3, 1, 0, ptr(&i2), 0),
                (ptr(&po[4]), 64, 0, 0, ptr(&g1), 0),
                (ptr(&po[7]), 64, 1, 0, ptr(&g1), 64),
                (ptr(&po[5]), 128, 0, 1, ptr(&g2), 0),
                (ptr(&po[8]), 128, 1, 1, ptr(&g2), 128),
                (ptr(&po[6]), 192, 0, 2, ptr(&g3), 0),
                (ptr(&po[9]), 192, 1, 2, ptr(&g3), 192),
            ];
            for (src, c, side, lvl, dst, off) in jobs {
                let (w, h) = (W2 >> lvl, H2 >> lvl);
                let n = w * h;
                cu::memset_d8_async(dp(&acc), 0, (c as usize + 1) * n * 4, st.cu_stream())?;
                let l = &lv[side * 6 + lvl * 2..];
                st.launch_builder(&k_splat).arg(&src).arg(&c).arg(&dp(&l[0])).arg(&dp(&l[1])).arg(&dp(&acc)).arg(&(w as i32)).arg(&(h as i32)).launch(grid2(w, h))?;
                let d = dst + (off * n * 2) as u64;
                let cfg = LaunchConfig { grid_dim: (n.div_ceil(256) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                st.launch_builder(&k_norm).arg(&dp(&acc)).arg(&c).arg(&d).arg(&(n as i32)).launch(cfg)?;
            }
        }
        st.synchronize()?;
        Ok(())
    };

    // ---- sortie (facultative) ----
    let mut enc = out_path.as_ref().map(|p| {
        Command::new("ffmpeg")
            .args(["-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", &format!("{W}x{VH}"), "-r", "24", "-i", "-", "-c:v", "hevc_nvenc", "-cq", "18", p])
            .stdin(Stdio::piped())
            .spawn()
            .unwrap()
    });
    let mut host = vec![f16::ZERO; 3 * W * H];
    let mut rgb = vec![0u8; W * VH * 3];

    // ---- rejeu ----
    let idx = |s: f64| ((s * fps).round() as usize).min(frames.len() - 1);
    let (mut tp, mut ts, mut tr, mut tf) = (0.0, 0.0, 0.0, 0.0);
    let mut nm = 0;
    let all = Instant::now();
    for p in pairs {
        let (ia, ib) = (idx(p["a"].as_f64().unwrap()), idx(p["b"].as_f64().unwrap()));
        let c = Instant::now();
        unsafe {
            cu::memcpy_htod_sync(ptr(&a), &frames[ia])?;
            cu::memcpy_htod_sync(ptr(&b), &frames[ib])?;
        }
        pair.run_binding(&pb)?;
        pb.synchronize()?;
        tp += c.elapsed().as_secs_f64();
        for m in p["m"].as_array().map(|v| v.as_slice()).unwrap_or(&[]) {
            let tm = m.as_f64().unwrap() as f32;
            let c = Instant::now();
            unsafe { cu::memcpy_htod_sync(ptr(&tt), &[f16::from_f32(tm)])? };
            rife.run_binding(&rb)?;
            rb.synchronize()?;
            let c2 = Instant::now();
            tr += (c2 - c).as_secs_f64();
            do_splat(tm)?;
            let c3 = Instant::now();
            ts += (c3 - c2).as_secs_f64();
            fuse.run_binding(&fb)?;
            fb.synchronize()?;
            tf += c3.elapsed().as_secs_f64();
            nm += 1;
            if let Some(e) = enc.as_mut() {
                unsafe { cu::memcpy_dtoh_sync(&mut host, ptr(&out))? };
                for y in 0..VH {
                    for x in 0..W {
                        for ch in 0..3 {
                            rgb[(y * W + x) * 3 + ch] = (host[ch * W * H + y * W + x].to_f32() * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                        }
                    }
                }
                e.stdin.as_mut().unwrap().write_all(&rgb)?;
            }
        }
    }
    let total = all.elapsed().as_secs_f64();
    if let Some(mut e) = enc {
        drop(e.stdin.take());
        e.wait()?;
    }
    println!("{} paires, {nm} images calculées", pairs.len());
    println!("paires {:.2} s ({:.1} ms/paire)", tp, tp * 1e3 / pairs.len() as f64);
    println!("par image : RIFE {:.2} ms, splatting {:.2} ms, fusion {:.2} ms", tr * 1e3 / nm as f64, ts * 1e3 / nm as f64, tf * 1e3 / nm as f64);
    println!("calcul {:.2} s (rejeu complet {:.2} s{})", tp + tr + ts + tf, total, if out_path.is_some() { ", écriture comprise" } else { "" });
    Ok(())
}
