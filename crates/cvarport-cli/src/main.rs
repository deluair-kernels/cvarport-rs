use cvarport_core::{Constraints, Risk, Scenarios};
use std::{env, fs, process::ExitCode};

fn run() -> Result<(), String> {
    let args: Vec<_> = env::args().skip(1).collect();
    let usage = "usage: cvarport-cli RETURNS.csv cvar:ALPHA|cdar:ALPHA|mad [TARGET ...]";
    if args.len() < 2 {
        return Err(usage.into());
    }
    let parse = |s: &str| s.parse::<f64>().map_err(|_| format!("invalid number: {s}"));
    let risk = match args[1].split_once(':') {
        Some(("cvar", a)) => Risk::Cvar(parse(a)?),
        Some(("cdar", a)) => Risk::Cdar(parse(a)?),
        None if args[1] == "mad" => Risk::Mad,
        _ => return Err(usage.into()),
    };
    let data = fs::read_to_string(&args[0]).map_err(|e| e.to_string())?;
    let mut flat = Vec::new();
    let mut m = 0;
    for (i, line) in data.lines().enumerate() {
        let start = flat.len();
        for v in line.split(',') {
            flat.push(parse(v.trim())?);
        }
        if i == 0 {
            m = flat.len();
        }
        if flat.len() - start != m {
            return Err(format!("ragged row {}", i + 1));
        }
    }
    let set = Scenarios::new(m, flat).map_err(|e| format!("{e:?}"))?;
    let targets = args[2..]
        .iter()
        .map(|v| parse(v))
        .collect::<Result<Vec<_>, _>>()?;
    let c = Constraints::default();
    let points = if targets.is_empty() {
        set.minimize(risk, &c, None).map(|p| vec![p])
    } else {
        set.frontier(risk, &c, &targets)
    }
    .map_err(|e| format!("{e:?}"))?;
    for p in points {
        println!(
            "{{\"risk\":{},\"net_return\":{},\"weights\":{:?}}}",
            p.risk, p.net_return, p.weights
        );
    }
    Ok(())
}
fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
