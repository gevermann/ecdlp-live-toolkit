# Building & Managing Precomputed Tables

Precomputed Bernstein–Lange tables are excluded from git due to size (`4 MB` to `64 GB`).

- **Download prebuilt tables (CPU 36/52/64-bit, `ss-68`, `ecdlp-80` 24 GB + `bn-96` 1B GPU tables):** **[huggingface.co/datasets/gevermann/ecdlp-live-tables](https://huggingface.co/datasets/gevermann/ecdlp-live-tables)** (MIT license, verified `SHA256SUMS.txt`).

  **Two `ss-68` tables are published, and they need different builds.** The default changed:

  | file | size | entries | build it with | sha256 |
  |---|---|---|---|---|
  | `pre_ss68_d12_t28.bin` | 2.0 GiB | 2^28, `DPBITS=12` | `-DSS=68` (**the default**) | `f554131d532447c5315951258e32297895964ebf49217d2fa564f618f7d2119e` |
  | `pre_ss68.bin` | 512 MiB | 2^26, `DPBITS=14` | `-DSS=68 -DDPBITS=14` | `b73068989e73e74d5026aba74a018b7c62f19e48eda821a02ef1f25de136715c` |

  The 2 GiB table is what `runner/` serves in production, and `-DSS=68` with no overrides now matches it
  (`DPBITS=12`, `SB=16`). Rename it to `pre_ss68.bin` in your tables directory -- the runner derives the
  filename from the binary name.

  **A binary and a table must agree on `DPBITS`.** They are not interchangeable. `serve` now detects a
  mismatch at startup and refuses to run, naming `DPBITS`, instead of loading the table and searching forever
  for distinguished points its walk cannot produce. `pre build`'s closing `replay check 8/8` never caught this
  -- it replays a table the same binary just built, so it only ever tests new code against itself.
  `tools/check_tables.py` remains the end-to-end gate, and is now a second line of defence rather than the
  only one.

  **`SB` is not part of this.** It is purely solve-side (walkers per thread), so any `SB` reads any table;
  only `DPBITS` and the walk lineage have to match. Retuning `SB` never requires rebuilding a table.

> **⚠️ Four published tables predate this repo's `pre.c` and cannot be served by a build from it.**
> `pre_ecdlp36.bin`, `pre_ecdlp52.bin`, `pre_ss36.bin` and `pre_ss52.bin` were produced by an earlier
> solver whose r-adding walk differs from the one in `solvers/small/pre.c`, so a binary built here
> cannot read them. This is not new — it has been true since the initial release — but it used to be
> *silent*: `serve` printed `ready` and then searched forever. With the startup self-check it now
> fails immediately and says so.
>
> Confirmed: `-DBITS=36` and `-DSS=36` builds from current source hang indefinitely on their tables
> (45 s budget, no answer) and the self-check rejects all four. `pre_ecdlp64.bin`, `pre_ss68.bin`
> and `pre_ss68_d12_t28.bin` are **unaffected** and verify 8/8.
>
> Until those four are rebuilt and republished, build their tables locally with the commands in
> section 1 — a 2^19 table (`ecdlp-36`, `ss-36`) takes minutes; 2^26 (`ecdlp-52`, `ss-52`) takes
> hours. Do **not** replace a working deployed binary for these curves with a fresh build unless you
> rebuild its table at the same time: the binary and table are one artifact.

- **Or regenerate from scratch:** this guide shows how to build and verify every table locally.

---

## 1. Small & Medium CPU Tables (`ecdlp-36`, `ss-36`, `ecdlp-52`, `ss-52`, `ecdlp-64`, `ss-68`)

Compiled from `solvers/small/pre.c` (run from repo root):
```bash
mkdir -p runner/bin runner/tables
cc -O3 -DBITS=36 solvers/small/pre.c -lpthread -o runner/bin/pre36
cc -O3 -DSS=36   solvers/small/pre.c -lpthread -o runner/bin/pre_ss36
cc -O3 -DBITS=52 solvers/small/pre.c -lpthread -o runner/bin/pre52
cc -O3 -DSS=52   solvers/small/pre.c -lpthread -o runner/bin/pre_ss52
cc -O3 -DBITS=64 solvers/small/pre.c -lpthread -o runner/bin/pre64
cc -O3 -DSS=68   solvers/small/pre.c -lpthread -o runner/bin/pre_ss68
```

> **Note:** In `pre.c`, the 32-bit entry ID packs `(thread_id << 28) | j`, so `build` uses at most 16 threads (larger values are clamped to 16). `serve` uses up to 64 threads (clamped to 64).

> **`ss-68` is the one curve here whose field is wider than 64 bits.** p = `0xc9a5eb21bf1ad0167` is 68 bits and has
> no `2^k - c` form (`2^68 mod p` is 66 bits), so Crandall reduction does not apply. `solvers/small/field68.inc`
> supplies a Montgomery field (R = 2^128) and `pre.c` switches its element type to `u128` via `FE128`. Elements are
> held in Montgomery form, so the walk, the DP predicate and the 32-bit table key all run on the Montgomery
> representative; that is self-consistent, and only the boundaries (curve setup, parsing Q) convert. Measured cost
> of the wider field: **148 M steps/s against 377 M/s for the u64 Crandall path**, on 8 threads of an Apple M6.

```bash
# 4 MB tables (2^19 entries) for ecdlp-36 / ss-36 (~20 s each on a 12-core Apple Silicon Mac)
./runner/bin/pre36    build runner/tables/pre36.bin    19 16
./runner/bin/pre_ss36 build runner/tables/pre_ss36.bin 19 16

# 512 MB tables (2^26 entries) for ecdlp-52 / ss-52 (20+ min each on the same Mac; plan for a long build)
./runner/bin/pre52    build runner/tables/pre52.bin    26 16
./runner/bin/pre_ss52 build runner/tables/pre_ss52.bin 26 16

# 2.0 GiB table (2^28 entries) for ecdlp-64 (much longer; a 16-core+ Linux box is recommended)
./runner/bin/pre64    build runner/tables/pre64.bin    28 16

# 2.0 GiB table (2^28 entries) for ss-68 at the DPBITS=12 default (~2.1 h on 16 threads)
./runner/bin/pre_ss68 build runner/tables/pre_ss68.bin 28 16
# ...or the older 512 MB table, which needs a binary built with -DSS=68 -DDPBITS=14
# ./runner/bin/pre_ss68 build runner/tables/pre_ss68.bin 26 8
```

Table size trades build work against the *search* part of the solve, because the two multiply out to the group
order: `build_steps = W * 2^DPBITS` and `search_steps = n / (W * 2^DPBITS)`, so
**`build_steps * search_steps = n`**. The 2^26-entry `ss-68` table took 7332 s (2.04 h) at 150 M steps/s and
leaves a ~1.0M-step search.

But search is **not** the whole solve, and for a small curve it is not even the larger half. With `P = threads * SB`
walks running in parallel, every walk must travel ~`2^DPBITS` steps before it can yield its first distinguished
point, so the solve also pays a DP-arrival transient. In wall-clock:

        wall  =  n / (W * 2^DPBITS * r * T)  +  SB * 2^DPBITS / (2 * r)
                 \______ search, falls with cores and table ______/      \___ transient, a FLOOR ___/

The second term has no `T` in it: **more cores cannot reduce it.** Measured on `ss-68` at `SB=64` it was 46 ms of a
75 ms mean. Two changes cut it: a binary-EEA inverse in `field68.inc` (one correction multiply instead of a
~100-multiply Fermat chain), which raises `r`, and then a smaller `SB`, which the cheaper inverse makes affordable.

Measured over 80 random targets against the 2^26 table, 8 threads on an Apple M6, all 80 recovered correctly:

| `SB` | mean | median | p90 | p95 | max |
|---|---|---|---|---|---|
| 32 | **43 ms** | 39 ms | 79 ms | 98 ms | 117 ms |
| 64 | 46 ms | 37 ms | 87 ms | 114 ms | 134 ms |

*(Note: `pre.c`'s current compile-time default is `SB=16` with `DPBITS=12` for `SS=68`; override with `-DSB=32` or `-DSB=64` to reproduce the sweep above.)*

In that sweep, `SB=32` was chosen over `SB=64` on the **tail**, not the mean: a record is one draw, so p95 and max matter more than the average.
Going to 2^27 entries would cost 4.1 h of build to shave ~5 ms off the search term alone, which is noise beside the
~164 ms drand beacon, so 2^26 is the sensible stopping point.

`build` automatically replays 8 evenly spaced entries at completion and exits `0` only if `replay check 8/8` passes.

### `replay check 8/8` is not a table validity check

It replays entries of a table the *same binary* just built, so it only tests new code
against itself. It cannot tell you that a binary's walk still matches a table shipped
earlier.

A table is only meaningful to a binary whose walk built it. Change the walk — a
different `DPBITS`, `HSHIFT`, `R`, or r-adding table — and the old table becomes
unreadable.

**`serve` now refuses to start on a table it cannot read.** Before printing `ready` it
replays `SELFCHECK` stored entries (8 by default) and checks each lands on the
distinguished point recorded beside it. A trail id in the table is a seed, so `replay()`
re-walks that trail deterministically; if this binary's `DPBITS`, walk function, field
constants or Montgomery `R` differ from whatever built the table, the replayed point will
not match. The mismatch then costs milliseconds and prints which parameter to check,
rather than being silent.

It used to be silent, and that is worth knowing because it is what the check removes:
`serve` would load the table, print `ready`, then search forever for distinguished points
its walk cannot produce — no error, no exit, no timeout. `runner/daily.py`'s `PreServer`
also waits on `readline()` with no timeout, so the only symptom was the curve producing
nothing at T0. Compiling with `-DSELFCHECK=0` restores exactly that behaviour; the knob is
compile-time on purpose, since a bypass exported in a cron file and forgotten would quietly
bring the hang back. `tests/test_table_lineage.py` asserts both halves.

The check costs `SELFCHECK × ~2^DPBITS` steps of the *reference* stepper, which does a full
modular inversion per step — so it scales with `DPBITS`, **not** with table size, and the
smaller 512 MiB table is the more expensive one to verify. Measured on a 4-vCPU box:

| build | per entry | 8 entries (the default) |
|---|---|---|
| `DPBITS=12` (2.0 GiB table) | 3.9 ms | ~31 ms, on a 1.76 s load |
| `DPBITS=14` (512 MiB table) | 15.7 ms | ~126 ms, on a 0.55 s warm load |

(Derived from the gap between `-DSELFCHECK=8` and `-DSELFCHECK=200` builds, which isolates the
check from the load. A fast laptop is far quicker — ~0.22 ms/entry at `DPBITS=12` — so treat
these as the slow end.) It costs nothing at solve time: the check runs once, before `ready`.

So treat a solver binary and its table as one versioned artifact. Never rebuild one
without the other, and after deploying or rebuilding either, run:

```bash
python3 tools/check_tables.py --root ~/ecdlp-deploy
```

That solves a real archived target against the table the box will actually use, under a
timeout, and exits non-zero if any pair is unusable — the check that does catch a
lineage mismatch. `tests/test_table_lineage.py` is the regression test for the trap
itself; it manufactures two lineages from one source via `-DDPBITS`.

Adding a new curve is therefore a two-artifact change: build and install **only** that
curve's binary, with a table built from the same source, and leave the other binaries
alone. Rebuilding all of them from current source requires rebuilding all their tables
in the same pass.

---

## 2. `ecdlp-80` GPU Table + 12-Byte Sidecar (`25.7 GB` + `38.5 GB`)

> **The published table and its sidecar are a matched pair.** A sidecar is positional: it is valid
> **only** for the exact table it was finalized from, and pairing one with a different table silently
> returns wrong scalars. Download both and keep the sidecar named after the table it belongs to,
> since `serve` looks for `<table>.sidecar` beside it.
>
> | file | size | entries | sha256 |
> |---|---|---|---|
> | `pre_ecdlp80_24gb_sc.bin` | `25,713,844,476` B | `3,205,841,947` | `84a66f31…` |
> | `pre_ecdlp80_24gb_sc.bin.sidecar` | `38,470,103,364` B | same | `db14145c…` |
>
> Verified on 8x RTX 5090: 15/15 correct scalars, every answer checked with `d*G == Q`. Without a
> sidecar, host-side serial replay is the floor (`13.0 ms` median vs `3.9 ms` with one, measured
> paired on identical targets on an idle box). Verify both against `SHA256SUMS.txt`.
>
> An earlier table, `pre_ecdlp80_24gb.bin` (`3,205,841,934` entries), was published without a sidecar
> and has been removed now that this pair supersedes it. Both revisions of `pre80.cu` could read it;
> it was dropped to avoid shipping two near-identical tables where only one has a valid sidecar.


Compiled from `solvers/pre80/pre80.cu`:
```bash
nvcc -O3 -std=c++17 -arch=sm_120 -I solvers/pre80 solvers/pre80/pre80.cu -o runner/bin/pre80 -lpthread
./runner/bin/pre80 fieldtest 0   # must print: 0 mismatches -> ok
```

### Fast Multi-GPU Build
Each session covers `262,144` walkers × `1,024` trails ≈ `267M` DPs (`~2.0 GiB` table + `~3.2 GB` sidecar). One session uses `512` blocks (`T=65536, W=4`, the default), which already covers all 170 SMs at ~3 blocks/SM and reaches `~27.9 Gs/s` per GPU on its own — so CUDA MPS and concurrent sessions per GPU are **no longer needed** to saturate an RTX 5090. Run one session per GPU (for 12 sessions on 6 GPUs, run two sequential waves of 6 sessions):

```bash
# Example: 12 sessions (~3.21B DPs = 25.65 GB table + 38.47 GB sidecar) across 6 GPUs (wave 0: s0..s5, wave 1: s6..s11)
# Write .raw files to a dedicated directory on /dev/shm (needs ~77 GB RAM) or fast NVMe
mkdir -p /dev/shm/pre80_shards
for s in 0 1 2 3 4 5; do
  nohup ./runner/bin/pre80 build /dev/shm/pre80_shards/s${s}.raw $s 1 $s </dev/null >build${s}.log 2>&1 &
done
# After wave 0 finishes, run s=6..11 on dev=$((s - 6)).
```
Every build process automatically spot-checks both `x` and the GPU-tracked scalar `a` against host CPU `replay()` on the first 16 DPs and every 16.7Mth DP, aborting immediately on any mismatch.

### Finalize & Self-Test
Once all 12 sessions exit with status `0`:
```bash
# Produces both pre80_24gb.bin (25.65 GB) and pre80_24gb.bin.sidecar (38.47 GB).
# Only remove the raw shards AFTER both finalize AND selftest succeed!
./runner/bin/pre80 finalize /dev/shm/pre80_shards/s{0..11}.raw runner/tables/pre80_24gb.bin && \
./runner/bin/pre80 selftest runner/tables/pre80_24gb.bin --devs 0,1,2,3,4,5 --T 87040 --W 4 && \
rm -rf /dev/shm/pre80_shards
```
Expected `selftest` output on 8× RTX 5090 with the sidecar present: **`mean ~67.5 ms`** over 40 random solves (`init ~0.1 ms`, `gpu ~50–250 ms`, `replay ~3–5 ms`). Without a sidecar the mean roughly doubles: host-side serial replay becomes the floor. Live solves are slower (beacon, derivation and network add to this). Point `daily.py` at the table with `PRE80_TABLE=/path/to/pre80_24gb.bin` (or `PRE80_TABLE=tables/pre80_24gb.bin` when running from `runner/`; `refresh_table80()` also honors `PRE80_TABLE`), or save it as `runner/tables/pre80.bin`.

---

## 3. `ecdlp-96`, `bn-96`, & `eccp-109` Distributed Tables + Bloom Filter

- **`ecdlp-96` (`solvers/pre96/`):**
  Build with `make -C solvers/pre96 cuda` (set `SM=120` for RTX 5090, `SM=89` for RTX 4090) and verify with `make -C solvers/pre96 test`. Build a single resumable raw file with `./solvers/pre96/pre96 build <pre96.raw> <sess.txt> [log2_entries] [dev]` (e.g. `31` for `2^31` entries; if combining multiple GPU raw files, concatenate them first with `cat s*.raw > all.raw`) and finalize the single raw input into a table with `./solvers/pre96/pre96 finalize <all.raw> <pre96.bin>`.
- **`bn-96` (`solvers/bn96/`):**
  Compile the CUDA walker with `-DW109_R96` (`nvcc -O3 -std=c++17 -arch=sm_120 -DW109_R96 -I solvers/bn96/src solvers/bn96/src/rho109.cu -o solvers/bn96/rho109 -lpthread`) and `make -C solvers/bn96 dpserver109` (the bn96 Makefile defaults to `W109_R96=1`; the server and walkers **must** use the same radix, because it changes the walk). Collect `.dp` shards with `./solvers/bn96/rho109 walk solvers/bn96/params/bn96.txt - - --node 0 --seed 0x424e3936 --dpb 20 --epoch 1 --out shard0.dp --table-mode` and compact with `./solvers/bn96/dpserver109 convert solvers/bn96/params/bn96.txt - - --d - --seed 0x424e3936 --dpb 20 --out bn96.tbl shard0.dp ...` (add `--fast` to skip the per-record EC check once a run is trusted).
- **`eccp-109` (`solvers/eccp109/`):**
  1. Build the CUDA walker (`nvcc -O3 -std=c++17 -arch=sm_120 -DW109_R116 -I solvers/eccp109/src solvers/eccp109/src/rho109.cu -o solvers/eccp109/rho109 -lpthread`) and host tools (`make -C solvers/eccp109 all`). Note: `W109_R116` (`R=2^116`) and non-default `R=2^128` builds emit distinct `w109_step_digest` values in `walk109.h` so incompatible manifests/filters are rejected rather than colliding silently.
  2. Create the shard directory and collect precompute `.dp` shards (`mkdir -p dp_dir` first, otherwise `--out dp_dir` writes a single file):
     ```bash
     mkdir -p dp_dir
     ./solvers/eccp109/rho109 walk solvers/eccp109/params/eccp109.txt - - --node 0 --seed 0x1097ab1e --dpb 25 --epoch 1 --out dp_dir --table-mode
     ```
     *(Writes 32-byte `.dp` records + `.manifest`; add `--no-a` for 16-byte `.dp16` records.)*
  3. Build and verify the 256-bit Blocked Bloom Filter (use `--log2-mb 13` for `8.0 GiB`, `0.0386%` FPR on `3.397B` keys in `pre_eccp109_114p_8g.bf`; add `--params solvers/eccp109/params/eccp109.txt --solved <QX:QY:D>` to include previously solved `table_mode=0` shards):
     ```bash
     ./solvers/eccp109/mkfilter109 build --dir dp_dir --log2-mb 13 --out table_114p_8g.bf
     ./solvers/eccp109/mkfilter109 verify --filter table_114p_8g.bf --dir dp_dir
     ```
  4. Pass `--filter table_114p_8g.bf` to `rho109 walk` during online solving to emit `FILTER_HIT` lines on stdout (with `a_lo`/`a_hi_s` on non-`--no-a` runs) alongside local `.dp`/`.dp16` output. Pipe `FILTER_HIT` into `./solvers/eccp109/hitwatch109` for non-blocking parallel verification (`< 1 ms` on `.tbl`/`.dp`, `10.4×` faster Kaliski-CTZ replay on `.dp16`), or run `dpserver109 serve` over multi-seed shards plus solved `table_mode=0` shards with `--cap 32 --allow-table-mode --allow-multi-seed --solved <QX:QY:D>`.

---

## 4. Pairing, Characteristic-3, and NFS Tables

- **`mnt4-126`:** Run `python3 solvers/mnt4_126/fetch_table.py` (downloads & SHA-256-verifies `mnt4_126_fb_logs.bin` from `raullenchai/open-research`; optionally grow with `enrich_table.py` into `.extra.bin`).
- **`mnt6-124`:** Run `python3 solvers/mnt6_124/fetch_table.py` (downloads & SHA-256-verifies `vlogs.bin`, `col_map.bin`, and `verify_rels.bin` into `data/tables/mnt6_124/`). For the mmap-descent solver in `solvers/mnt6_124/mmap_descent/`, then run `make -C solvers/mnt6_124/mmap_descent convert_table && solvers/mnt6_124/mmap_descent/convert_table --dir data/tables/mnt6_124`, which builds the local 1024 MiB mmap hash table `mnt6_raullen_fb.bin` from Raullen Chai & MachineFi Labs' Apache-2.0 `mnt6-124-vlogs-v1` release (`col_map.bin` + `vlogs.bin`); no table data is committed to this repository (see [solvers/mnt6_124/mmap_descent/README.md](../solvers/mnt6_124/mmap_descent/README.md)).
- **`char3-97` / `char3-163`:** Built locally via `precompute_fb` / `precompute_fb_163` into `fb_char3_*.bin` + `.glog` (see [solvers/char3/README.md](../solvers/char3/README.md)).
- **`cp3-240`:** Canonical `autom3.2g` relation shards (`raw_canonical_i16/sq1/q0000m/` + `sieved_q_ranges.json`, see [solvers/cp3_240/README.md](../solvers/cp3_240/README.md)).
