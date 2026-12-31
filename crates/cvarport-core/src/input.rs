use super::Scenarios;
use chrono::NaiveDate;
use serde::Deserialize;
use std::{collections::HashSet, fs::File, io::BufReader, path::Path};

pub struct Panel {
    pub scenarios: Scenarios,
    pub assets: Vec<String>,
    pub dates: Vec<NaiveDate>,
    pub dropped: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Table {
    assets: Vec<String>,
    #[serde(default)]
    dates: Option<Vec<String>>,
    returns: Vec<Vec<Option<f64>>>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum JsonInput {
    Table(Table),
    Matrix(Vec<Vec<Option<f64>>>),
}

fn missing(s: &str) -> bool {
    s.is_empty()
        || ["na", "nan", "n/a", "null"]
            .iter()
            .any(|x| s.eq_ignore_ascii_case(x))
}

fn names(n: usize) -> Vec<String> {
    (1..=n).map(|i| format!("asset_{i}")).collect()
}

impl Panel {
    /// JSON matrices or named tables, otherwise CSV. Never impute a return.
    pub fn read(path: impl AsRef<Path>, drop_missing: bool) -> Result<Self, String> {
        let path = path.as_ref();
        let reader = BufReader::new(File::open(path).map_err(|e| e.to_string())?);
        let Table {
            assets,
            dates,
            returns,
        } =
            if path
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("json"))
            {
                match serde_json::from_reader(reader).map_err(|e| e.to_string())? {
                    JsonInput::Table(t) => t,
                    JsonInput::Matrix(rows) => Table {
                        assets: names(rows.first().map_or(0, Vec::len)),
                        dates: None,
                        returns: rows,
                    },
                }
            } else {
                let mut csv = csv::ReaderBuilder::new()
                    .has_headers(false)
                    .trim(csv::Trim::All)
                    .from_reader(reader);
                let mut t = Table {
                    assets: vec![],
                    dates: None,
                    returns: vec![],
                };
                for (i, rec) in csv.records().enumerate() {
                    let r = rec.map_err(|e| e.to_string())?;
                    if i == 0 {
                        let dated = r[0].eq_ignore_ascii_case("date");
                        if dated || r.iter().all(|s| !missing(s) && s.parse::<f64>().is_err()) {
                            t.assets = r
                                .iter()
                                .skip(usize::from(dated))
                                .map(String::from)
                                .collect();
                            t.dates = dated.then(Vec::new);
                            continue;
                        }
                        t.assets = names(r.len());
                    }
                    if let Some(d) = &mut t.dates {
                        d.push(r[0].to_string());
                    }
                    let mut row = Vec::with_capacity(t.assets.len());
                    for s in r.iter().skip(usize::from(t.dates.is_some())) {
                        row.push(if missing(s) {
                            None
                        } else {
                            Some(s.parse::<f64>().map_err(|_| {
                                format!("invalid return {s:?} in CSV record {}", i + 1)
                            })?)
                        });
                    }
                    t.returns.push(row);
                }
                t
            };
        let mut seen = HashSet::new();
        if assets.is_empty()
            || assets
                .iter()
                .any(|s| s.trim().is_empty() || !seen.insert(s.trim()))
            || dates.as_ref().is_some_and(|d| d.len() != returns.len())
        {
            return Err("expected unique asset names and one date per dated observation".into());
        }
        let mut last = None;
        let mut kept = Vec::new();
        let mut dropped = 0;
        let mut flat = Vec::with_capacity(returns.len() * assets.len());
        for (i, row) in returns.into_iter().enumerate() {
            if let Some(d) = &dates {
                let s = &d[i];
                let fmt = if s.len() == 8 { "%Y%m%d" } else { "%Y-%m-%d" };
                let day =
                    NaiveDate::parse_from_str(s, fmt).map_err(|_| format!("invalid date {s}"))?;
                if last.is_some_and(|p| p >= day) {
                    return Err(format!("dates must increase at {s}"));
                }
                last = Some(day);
            }
            if row.len() != assets.len() || row.iter().flatten().any(|v| !v.is_finite()) {
                return Err(format!(
                    "non-finite value or wrong width at observation {}",
                    i + 1
                ));
            }
            if row.contains(&None) {
                if !drop_missing {
                    return Err(format!(
                        "missing return at observation {} (use --drop-missing to omit whole rows)",
                        i + 1
                    ));
                }
                dropped += 1;
                continue;
            }
            if let Some(day) = last {
                kept.push(day);
            }
            flat.extend(row.into_iter().flatten());
        }
        let scenarios = Scenarios::new(assets.len(), flat)
            .map_err(|e| format!("invalid or empty panel: {e:?}"))?;
        Ok(Self {
            scenarios,
            assets,
            dates: kept,
            dropped,
        })
    }
}
