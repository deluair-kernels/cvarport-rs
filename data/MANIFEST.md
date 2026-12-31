# Daily US industry returns

**VERIFIED 2026-12-30 (New York).** Kenneth R. French, [Data Library, 49 Industry Portfolios, Daily](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html), [CSV archive](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_daily_CSV.zip). The ZIP header identifies the 202610 CRSP database. The upstream URL rolls forward and may contain revisions.

[ff49.csv](ff49.csv) contains 6,748 observations from 2000-01-03 through 2026-10-30 inclusive, in strictly increasing order. The 50 fields are a YYYYMMDD date and 49 industry returns in source order (Agric through Other). The first daily table uses value weights within each industry. All 330,652 returns matched the archive in decimal arithmetic after dividing percent returns by 100. No missing observations or source missing-value codes occur in this slice.

The staged extract already used decimal returns. Preserve its header and dates, strip four trailing zeros from every eight-place return, and write LF line endings with a final newline. The four-place CSV is lossless.

| Object | SHA-256 |
|---|---|
| Upstream ZIP used for the comparison | `40f34cf571d1f6ae4aed9474ef4445adfdd06a34f6bd826b5830853d50d68353` |
| Staged ff49_daily_2000_2026.csv | `b33bf9a4eca813beae2462d85c132370d05588fb1cd495fec8c0e0e8a5021951` |
| Committed ff49.csv | `3084c5fdceeb16c0f46186f32bcf0da7a391e52ccd288bf0f3620421e126ead3` |
