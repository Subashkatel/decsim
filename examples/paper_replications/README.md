# External Paper Replications

Standalone, external-user replication scripts validating `decsim` against **8 published QEC systems papers** using only `decsim`'s public plug-in APIs (zero core shortcuts).

| Script | Paper(s) | What It Replicates | Saved Output |
|---|---|---|---|
| `rep1_riscq.py` | RISC-Q (`arXiv:2603.16203`) | `d=3` stage breakdown (Fig. 8) & `d=3..21` tree scaling + router jump at `d >= 17` (Fig. 9) | `out_rep1_riscq.json` |
| `rep2_aries.py` | ARIES (`arXiv:2610.17058`) | Bidirectional 4K cryo SerDes bandwidth & power vs `1.5 W` budget across ISA Levels 1–5 (Figs. 6 & 8) | `out_rep2_aries.json` |
| `rep3_riverlane.py` | Riverlane / Rigetti (`arXiv:2410.05202`) | Multi-round block packing (`pack() -> None`), 9-round comm/control (`3.1 us`), 5–25 round decode scaling (`156.25 MHz`), Fig. 3(d) latency–LER correlation | `out_rep3_riverlane.json` |
| `rep4_promatch.py` | Promatch (`arXiv:2404.03136`) | 4-step graph pre-decoder (`HW > 10`, `250 MHz`), Step 1 dominance, `< 1 us` budget, and parallel `min_weight` race (`Promatch \|\| AG`) | `out_rep4_promatch.json` |
| `rep5_adapt_mishima.py` | Mishima (`arXiv:2605.14637`) & ADaPT (`arXiv:2605.01149`) | Small-buffer sliding window with guarded same-tier enlarged retry (`L1 -> L1, max_retries=1`), buffer reduction at equal LER, and ADaPT `[20%, 30%]` dead-zone hypertuner | `out_rep5_adapt_mishima.json` |
| `rep6_elastic_gpts.py` | Elastic (`arXiv:2406.17995`) & GP\|T\>-S (`arXiv:2610.19299`) | Multi-patch shared `DecoderPool` (MLS vs RR, fixed & Fig. 17b log-normal tails) and Eq. (1)–(2) budget-aware complementary-gap magic-state factory | `out_rep6_elastic_gpts.json` |

## Running

From `/scratch/gpfs/MARTONOSI/sk2415/decoder/decsim_v3_clean`:

```bash
PYTHONPATH=. /scratch/gpfs/MARTONOSI/sk2415/decoder/envs/venv/bin/python examples/paper_replications/rep1_riscq.py
```
