# Partial Colab Tesla T4 rehearsal

This is a partial run of the pre-registered D3 GPU confirmation. The measurement checkout was
`8c327ad2546d328018f10db148cf53285a44b207`. The summary was regenerated from the
preserved raw files with `summarize --allow-incomplete`, without device work.

G-env and G-count passed. G-mem, G-model and G-headline are incomplete. The observed
peaks and available timing ratios are measurements, not results for the missing units.

## Missing units

- Scale tier: 0 of 8 records.
  - `P2_512_E0b_0.0001`
  - `P2_512_E0b_0.0003`
  - `P2_512_S0_1e-05`
  - `P2_512_S0_3e-05`
  - `P5_256_E0b_1e-06`
  - `P5_256_E0b_3e-06`
  - `P5_256_S0_1e-07`
  - `P5_256_S0_3e-08`
- Session B, P5/128: 134 of 200 planned runs.
  - `P5_128_E0b_1e-06`: 32 of 50.
  - `P5_128_E0b_3e-06`: 33 of 50.
  - `P5_128_S0_1e-07`: 34 of 50.
  - `P5_128_S0_3e-08`: 35 of 50.
- The original summary phase never ran.

## Raw provenance

The raw files and source archive are kept outside the repository. The archive's original
`SHA256SUMS` verified all eight work files. The checksums below also cover the archive
and its administrative files. The `SHA256SUMS` beside this README covers the generated
summary files only.

| Source | SHA-256 |
| --- | --- |
| `t4_partial_run.tgz` | `3acbb5e70f5ad7e77489a639e229f0aafa29568742fdf21d7f4eeac7e7a0b913` |
| `README.txt` | `4a73fb23e499aedbdd415404340b42356cd12e745b5333f11b324771aa206251` |
| `SHA256SUMS` | `71baf6050f4f9637b6bed06d445a297252d4f4891b96fbdd7b3fc768b3f017fc` |
| `counts.jsonl` | `6354c1267eeaeaf1bda5a3b1cf29da8c49c38ce258c863a4355b94c11ff70e69` |
| `env.jsonl` | `c17eb44e956164406b02a83601eaa73c01c9031713841348a79013cf6a5e43ff` |
| `microbench.jsonl` | `1bd1be7fa002dc65a7ee3430a118b342c1bb6df143bdbc0a0adac76b3fc3735f` |
| `phases.jsonl` | `c09538444621f2df6c3785b5e620452984069122fc93e4dbf700b44b65eac394` |
| `plan.json` | `501998325a7234d6fb23a6356cdd2c6b41d76b9e80b88339a19d54eddceef598` |
| `predictions.json` | `83821fc9dbad6a49cf8e59bcc0b9906e4d80116f54e3ad52a84e67a835b92299` |
| `seal.json` | `720abba0ee4fa5c9be3280f8bbb9a2330a27e624e20af185a77947e0935d4df7` |
| `timing.jsonl` | `ec58c89de84bcb097db2cf32b0e53f66bb02fcc1509c1ebecc25ffac1d9287e3` |
