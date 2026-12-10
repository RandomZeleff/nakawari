//! Banc natif de Kira Studio : la fusion de Nakawari (ONNX, tools/nakawari/fusion_onnx.py) sur TensorRT for RTX,
//! via ONNX Runtime (crate `ort`, DLL chargée à l'exécution). Données sur la carte graphique (liaison d'E/S) :
//! seul le calcul est chronométré, comme les noyaux WebGPU du Studio.
//!   kira-bench <onnxruntime.dll> <onnxruntime_providers_nv_tensorrt_rtx.dll> <fusion-1280x768-f16.onnx> [...]
use half::f16;
use ort::{memory::{AllocationDevice, Allocator, AllocatorType, MemoryInfo, MemoryType}, session::Session, value::Tensor};
use std::time::Instant;

const EP: &str = "NvTensorRTRTXExecutionProvider";

fn main() -> ort::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("usage : kira-bench <onnxruntime.dll> <providers_nv_tensorrt_rtx.dll> <modèle.onnx> [...]");
        std::process::exit(1);
    }
    let env = ort::init_from(&args[1]).expect("onnxruntime.dll introuvable").with_name("kira-bench").build()?;
    env.register_ep_library(EP, &args[2])?;
    let is_trt = |d: &ort::device::Device| d.ep().map(|e| e == EP).unwrap_or(false);
    let dev = env.devices().find(is_trt).expect("TensorRT for RTX : aucune carte compatible");
    println!("{} sur {} ({:?})", EP, dev.hardware_device().vendor().unwrap_or("?"), dev.hardware_device().ty());

    for model in &args[3..] {
        // taille et précision dans le nom : fusion-<W>x<H>-<f16|f32>.onnx
        let stem = std::path::Path::new(model).file_stem().unwrap().to_string_lossy().to_string();
        let parts: Vec<&str> = stem.split('-').collect();
        let (w, h) = parts[1].split_once('x').map(|(a, b)| (a.parse::<i64>().unwrap(), b.parse::<i64>().unwrap())).unwrap();
        let half = parts[2] == "f16";

        let t = Instant::now();
        let mut session = Session::builder(&env)?.with_devices(env.devices().filter(is_trt), None)?.commit_from_file(model)?;
        let load = t.elapsed().as_secs_f64();

        let alloc = Allocator::new(&session, gpu_mem()?)?;
        let mut binding = session.create_binding()?;
        let shapes = [("x", 9, 2), ("x1", 128, 2), ("x2", 256, 4), ("x3", 384, 8)];
        let mut keep_f16 = Vec::new();
        let mut keep_f32 = Vec::new();
        for (name, c, s) in shapes {
            let shape = [1i64, c, h / s, w / s];
            if half {
                let v = Tensor::<f16>::new(&alloc, shape)?;
                binding.bind_input(name, &v)?;
                keep_f16.push(v);
            } else {
                let v = Tensor::<f32>::new(&alloc, shape)?;
                binding.bind_input(name, &v)?;
                keep_f32.push(v);
            }
        }
        // sortie allouée une fois (image pleine taille, 3 canaux)
        if half {
            let o = Tensor::<f16>::new(&alloc, [1i64, 3, h, w])?;
            binding.bind_output("out", o)?;
        } else {
            let o = Tensor::<f32>::new(&alloc, [1i64, 3, h, w])?;
            binding.bind_output("out", o)?;
        }

        for _ in 0..20 {
            session.run_binding(&binding)?;
        }
        let n = 300;
        let t = Instant::now();
        for _ in 0..n {
            session.run_binding(&binding)?;
        }
        binding.synchronize()?;
        let ms = t.elapsed().as_secs_f64() * 1000.0 / n as f64;
        println!("{stem} : {ms:.2} ms par image (chargement {load:.1} s)");
    }
    Ok(())
}

// Mémoire de la carte graphique (allocateur CUDA, celui qu'utilise TensorRT for RTX)
fn gpu_mem() -> ort::Result<MemoryInfo<'static>> {
    MemoryInfo::new(AllocationDevice::CUDA, 0, AllocatorType::Device, MemoryType::Default)
}
