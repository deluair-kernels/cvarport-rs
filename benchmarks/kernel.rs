use cvarport_core::{Constraints, Risk, Scenarios};
use serde_json::json;
use std::{
    hint::black_box,
    io::{self, Read},
    time::Instant,
};

fn main() {
    let mut bytes = Vec::new();
    io::stdin().read_to_end(&mut bytes).unwrap();
    let data: Vec<_> = bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| f64::from_le_bytes(*b))
        .collect();
    let mut args = std::env::args().skip(1);
    let mode = args.next().unwrap();
    let assets = args.next().unwrap().parse::<usize>().unwrap();
    let batch = args.next().unwrap().parse::<usize>().unwrap();
    let set = Scenarios::new(assets, data).unwrap();
    let w = vec![1. / assets as f64; assets];
    let mut eval = set.evaluator();
    let mut out = vec![[0.; 2]; set.observations() - 252 + 1];
    let targets = args
        .map(|arg| arg.parse::<f64>().unwrap())
        .collect::<Vec<_>>();
    let mut results = Vec::with_capacity(9);
    for i in 0..11 {
        if mode == "rolling" {
            let start = Instant::now();
            for _ in 0..batch {
                eval.rolling_cvar(black_box(&w), 252, 0.95, &mut out)
                    .unwrap();
                black_box(&out);
            }
            let ns = start.elapsed().as_nanos();
            if i >= 2 {
                results.push((ns, out.clone()));
            }
        } else {
            let start = Instant::now();
            let points = set
                .frontier(
                    Risk::Cvar(0.95),
                    &Constraints::default(),
                    black_box(&targets),
                )
                .unwrap();
            black_box(&points);
            let ns = start.elapsed().as_nanos();
            if i >= 2 {
                println!("{} {}", ns, json!(points));
            }
        }
    }
    for (ns, row) in results {
        println!("{} {}", ns, json!(row));
    }
}
