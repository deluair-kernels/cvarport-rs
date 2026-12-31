use cvarport_core::{Constraints, Error, Panel, Risk};
use serde_json::json;
use std::{env, fs::File, process::ExitCode};

fn run() -> Result<(), String> {
    let mut args = env::args().skip(1);
    let usage="usage: cvarport-cli RETURNS.csv|RETURNS.json cvar:ALPHA|cdar:ALPHA|mad [TARGET ...] [--constraints FILE.json] [--drop-missing] [--rank] [--bootstrap REPS BLOCK SEED]";
    let path = args.next().ok_or(usage)?;
    let method = args.next().ok_or(usage)?;
    let parse = |s: &str| s.parse::<f64>().map_err(|_| format!("invalid number: {s}"));
    let risk = match method.split_once(':') {
        Some(("cvar", a)) => Risk::Cvar(parse(a)?),
        Some(("cdar", a)) => Risk::Cdar(parse(a)?),
        None if method == "mad" => Risk::Mad,
        _ => return Err(usage.into()),
    };
    let (mut drop_missing, mut rank) = (false, false);
    let mut limits = Constraints::default();
    let mut bootstrap = None;
    let mut targets = vec![];
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--drop-missing" => drop_missing = true,
            "--rank" => rank = true,
            "--constraints" => {
                let file = File::open(args.next().ok_or(usage)?).map_err(|e| e.to_string())?;
                limits = serde_json::from_reader(file).map_err(|e| e.to_string())?;
            }
            "--bootstrap" => {
                bootstrap = Some((
                    args.next().ok_or(usage)?.parse().map_err(|_| usage)?,
                    args.next().ok_or(usage)?.parse().map_err(|_| usage)?,
                    args.next().ok_or(usage)?.parse().map_err(|_| usage)?,
                ))
            }
            _ => targets.push(parse(&arg)?),
        }
    }
    let panel = Panel::read(path, drop_missing)?;
    let set = &panel.scenarios;
    let err = |e: Error| format!("{e:?}");
    let points = if targets.is_empty() {
        set.minimize(risk, &limits, None).map(|p| vec![p])
    } else {
        set.frontier(risk, &limits, &targets)
    }
    .map_err(err)?;
    let mut evaluator = set.evaluator();
    for p in points {
        let mut obj = serde_json::to_value(&p).map_err(|e| e.to_string())?;
        obj["observations"] = json!(set.observations());
        obj["assets"] = json!(panel.assets);
        obj["dropped"] = json!(panel.dropped);
        if rank {
            obj["centered_rank"] = json!(set.centered_rank().map_err(err)?);
        }
        if let Risk::Cvar(a) = risk {
            obj["euler"] = json!(evaluator.euler_cvar(&p.weights, a).map_err(err)?);
        }
        if let Some((reps, block, seed)) = bootstrap {
            obj["bootstrap"] = json!(evaluator
                .bootstrap(&p.weights, risk, reps, block, seed)
                .map_err(err)?);
        }
        println!("{obj}");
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
