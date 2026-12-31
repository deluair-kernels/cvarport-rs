use cvarport_core::{Risk, Scenarios};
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
        .map(|b| f64::from_ne_bytes(*b))
        .collect();
    assert_eq!(data.len(), 16384 * 512);
    let set = Scenarios::new(512, data).unwrap();
    let mut e = set.evaluator();
    let w = [1. / 512.; 512];
    for i in 0..11 {
        let start = Instant::now();
        let v = e.evaluate(black_box(&w), Risk::Cvar(0.96875)).unwrap();
        black_box(e.gradient());
        let ns = start.elapsed().as_nanos();
        if i >= 2 {
            println!("{} {} {:?}", ns, v, e.gradient());
        }
    }
}
