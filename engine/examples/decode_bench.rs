//! Time raw llama.cpp decodes by batch shape. Synthetic token ids, no text.
//!   decode_bench MODEL.gguf [threads,threads,...] [reps]
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::token::LlamaToken;
use std::num::NonZeroU32;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let threads: Vec<i32> = args.get(2).map_or(vec![8], |t| {
        t.split(',').map(|n| n.parse().expect("threads")).collect()
    });
    let reps: usize = args.get(3).map_or(9, |n| n.parse().expect("reps"));
    let mut backend = LlamaBackend::init().unwrap();
    backend.void_logs();
    let params = LlamaModelParams::default().with_n_gpu_layers(0);
    let model = LlamaModel::load_from_file(&backend, &args[1], &params).expect("model");
    for t in threads {
        let cp = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(1024))
            .with_n_batch(512)
            .with_n_ubatch(512)
            .with_n_seq_max(33)
            .with_kv_unified(true)
            .with_n_threads(t)
            .with_n_threads_batch(t);
        let mut ctx = model.new_context(&backend, cp).expect("context");
        let mut base = LlamaBatch::new(64, 33);
        for k in 0..24 {
            base.add(LlamaToken(1000 + 37 * k), k, &[0], k == 23)
                .unwrap();
        }
        ctx.decode(&mut base).unwrap();
        // shape: chain, only the last row's logits | chain, all logits |
        // one sequence per token, all logits (beam step, candidate batch)
        for shape in ["chain-last", "chain-all", "branches"] {
            print!("threads={t:<2} {shape:<10}");
            for n in [1i32, 2, 4, 8, 12, 16, 24, 32] {
                let mut ms = Vec::new();
                for _ in 0..reps {
                    for s in 0..33 {
                        let from = if s == 0 { Some(24) } else { None };
                        ctx.kv_cache_seq_rm(s, from, None).unwrap();
                    }
                    let mut b = LlamaBatch::new(n as usize, 33);
                    for k in 0..n {
                        let token = LlamaToken(2000 + 91 * k);
                        if shape == "branches" {
                            ctx.kv_cache_seq_cp(0, k + 1, None, None).unwrap();
                            b.add(token, 24, &[k + 1], true).unwrap();
                        } else {
                            b.add(token, 24 + k, &[0], shape == "chain-all" || k + 1 == n)
                                .unwrap();
                        }
                    }
                    let start = Instant::now();
                    ctx.decode(&mut b).unwrap();
                    ctx.synchronize();
                    ms.push(start.elapsed().as_secs_f64() * 1000.0);
                }
                ms.sort_by(f64::total_cmp);
                print!("  {n}:{:.0}", ms[ms.len() / 2]);
            }
            println!("  (tokens:median ms)");
        }
    }
}
