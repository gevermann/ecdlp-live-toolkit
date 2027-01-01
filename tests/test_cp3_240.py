"""Unit tests for CP3-240 algebra, Tate pairing, Conjugation polynomial, siever, and analyzer."""
from contextlib import redirect_stdout
import gzip
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "solvers" / "cp3_240"))

import analyze_rels as ar  # noqa: E402
import cp3_algebra as c3  # noqa: E402
import gen_conj_poly as gcp  # noqa: E402
import sieve_cp3 as sc  # noqa: E402
import solve_cp3 as s3  # noqa: E402


class TestCP3240(unittest.TestCase):
    def test_cp3_algebra_selftest(self):
        c3.selftest()

    def test_cp3_solver_selftest(self):
        s3.selftest()

    def test_cp3_poly_file_valid(self):
        poly_path = ROOT / "solvers" / "cp3_240" / "cp3_240.poly"
        lines = [ln.strip() for ln in poly_path.read_text().splitlines() if ln.strip() and not ln.startswith("#")]
        kv = dict(ln.split(": ", 1) for ln in lines)
        self.assertEqual(int(kv["n"]), c3.P)
        self.assertGreater(float(kv["skew"]), 0.0)
        f = [int(x) for x in kv["poly0"].split(",")]
        g = [int(x) for x in kv["poly1"].split(",")]
        self.assertEqual(len(f), 7)
        self.assertEqual(f[-1], 1)
        self.assertEqual(len(g), 4)
        self.assertGreater(g[-1], 0)
        # f(x) == 0 mod (g(x), P)
        rem = c3._poly_mod([c % c3.P for c in f], [c % c3.P for c in g], c3.P)
        self.assertFalse(any(rem), "poly0 not divisible by poly1 mod P")
        self.assertTrue(gcp.is_irred_mod_p([c % c3.P for c in g], c3.P), "poly1 not irreducible mod P")
        self.assertTrue(gcp.is_irred_over_q_monic(f), "poly0 failed irreducibility check over Q")

    def test_load_cado_logs_reconstructlog_text_format(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            # Real CADO-NFS reconstructlog-dl text format:
            #   {idx:x} added column {log}
            #   {idx:x} bad ideals {log}
            #   {idx:x} {p:x} {side:d} {r:x|rat} {log:d}
            #   {idx:x} SM {side:d} {j:d} {log:d}
            dlog = tmp_path / "cp3_240.dlog"
            dlog.write_text(
                "# header comment\n"
                "0 added column 12345\n"
                "1 bad ideals 67890\n"
                "2 11 0 5 111111\n"
                "3 1f 1 a 222222\n"
                "4 2 0 rat 333333\n"
                "5 SM 0 0 444444\n"
                "6 SM 1 0 555555\n",
                encoding="ascii",
            )
            tbl = s3.load_cado_logs(dlog)
            self.assertEqual(tbl["logs"][(0, 0x11, 0x5)], 111111)
            self.assertEqual(tbl["logs"][(1, 0x1F, 0xA)], 222222)
            self.assertEqual(tbl["logs"][(0, 0x2, -1)], 333333)
            self.assertEqual(tbl["sm"], [444444, 555555])
            self.assertEqual(tbl["added_column"], 12345)
            self.assertEqual(tbl["bad_ideals"], [67890])

            # Binary CP3FB03 round-trip preserves r_val == -1 ("rat"), added_column, and bad_ideals
            bin_path = tmp_path / "cp3_240.bin"
            s3.save_binary_logs(tbl, bin_path)
            tbl2 = s3.load_cado_logs(bin_path)
            self.assertEqual(tbl2, tbl)

            # parse_cado_relation_line ignores non-relation diagnostic lines with colons
            self.assertIsNone(s3.parse_cado_relation_line("Warning: bucket near full"))
            self.assertIsNone(s3.parse_cado_relation_line("Error: invalid: line"))

            # Reject out-of-range r_val in save_binary_logs
            with self.assertRaises(ValueError):
                s3.save_binary_logs({"logs": {(0, 17, 1 << 32): 1}, "sm": []}, tmp_path / "bad.bin")

            # descend_ideal_log rejects relations with mismatched root r_got != r_root
            # and respects min_descent_q (never recursing on tiny unresolved primes)
            bad_rel_called = []

            def _descent_wrong_root(side, ell, r_root):
                bad_rel_called.append((side, ell, r_root))
                return [(3, 1, [2], [17])]

            self.assertIsNone(
                s3.descend_ideal_log(1, 17, 5, {"logs": {(0, 2, 1): 7}, "sm": []}, _descent_wrong_root, None)
            )
            self.assertEqual(bad_rel_called, [(1, 17, 5)])

            # Verify descend_ideal_log raises ValueError when tbl["sm"] is non-empty and sm_eval_fn is None
            with self.assertRaises(ValueError):
                s3.descend_ideal_log(1, 17, 5, {"logs": {}, "sm": [123]}, _descent_wrong_root, sm_eval_fn=None)

            # Verify depth-aware failure memoization avoids retrying a failing sub-ideal
            fail_calls = []

            def _descent_repeat_fail(side, ell, r_root):
                fail_calls.append(ell)
                if ell == 2003:
                    # Two relations both depending on the same failing sub-ideal 1009 (a/b = 5 mod 1009)
                    return [(5, 1, [1009], [2003]), (5 + 2003 * 1009, 1, [1009], [2003])]
                return []

            self.assertIsNone(
                s3.descend_ideal_log(1, 2003, 5, {"logs": {}, "sm": []}, _descent_repeat_fail, None, max_depth=3)
            )
            self.assertEqual(fail_calls.count(1009), 1, f"expected 1009 to be tried once, got {fail_calls}")

            # Verify min_descent_q blocks recursion on small unresolved bad-ideal prime (p=3 < 1000 default)
            rec_calls = []

            def _descent_small_bad(side, ell, r_root):
                rec_calls.append(ell)
                return [(5, 1, [3, 3], [17])]

            self.assertIsNone(
                s3.descend_ideal_log(1, 17, 5, {"logs": {}, "sm": []}, _descent_small_bad, None, min_descent_q=100)
            )
            self.assertEqual(rec_calls, [17])

            # Verify bad_ideal_fn receives grouped multiplicity mult=2 once (not called twice with mult=1)
            bad_calls = []

            def _bad_fn(s_idx, p_fac, mult, a, b):
                bad_calls.append((s_idx, p_fac, mult, a, b))
                return 1234 if (s_idx, p_fac, mult) == (0, 3, 2) else None

            got_bad = s3.descend_ideal_log(
                1, 17, 5, {"logs": {}, "sm": [], "added_column": 10}, _descent_small_bad, None,
                bad_ideal_fn=_bad_fn, min_descent_q=100,
            )
            self.assertEqual(bad_calls, [(0, 3, 2, 5, 1)])
            self.assertEqual(got_bad, (-(10 + 1234)) % s3.R)

    def test_run_las_descent_one_error_and_optional_fb(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            poly = ROOT / "solvers" / "cp3_240" / "cp3_240.poly"
            ok_res = subprocess.CompletedProcess(args=[], returncode=0, stdout="Taken: 10,3:2,5:7,b\n", stderr="")
            with mock.patch.object(s3.subprocess, "run", return_value=ok_res) as m_run:
                rels = s3.run_las_descent_one(1, 1009, 5, poly, None, None, tmp_path / "las_descent")
                cmd = m_run.call_args[0][0]
                self.assertNotIn("-fb0", cmd)
                self.assertNotIn("-fb1", cmd)
                self.assertEqual(rels, [(10, 3, [2, 5], [7, 11])])

            fail_res = subprocess.CompletedProcess(args=[], returncode=1, stdout="", stderr="Error: bad flag\n")
            with mock.patch.object(s3.subprocess, "run", return_value=fail_res):
                with self.assertRaises(RuntimeError):
                    s3.run_las_descent_one(1, 1009, 5, poly, None, None, tmp_path / "las_descent")

    def test_sieve_cp3_cmd_defaults_and_options(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            las = tmp_path / "las"
            makefb = tmp_path / "makefb"
            poly = ROOT / "solvers" / "cp3_240" / "cp3_240.poly"
            out = tmp_path / "shard.rels.gz"
            fb0 = tmp_path / "fb0.gz"
            fb1 = tmp_path / "fb1.gz"
            strat = tmp_path / "strat.txt"

            mcmd = sc.build_makefb_cmd(makefb, poly, 20_000_000, 1, fb1, 16, maxbits=13)
            self.assertEqual(
                mcmd,
                [str(makefb), "-poly", str(poly), "-lim", "20000000", "-maxbits", "13", "-side", "1", "-t", "16", "-out", str(fb1)],
            )
            with self.assertRaises(ValueError):
                sc.build_makefb_cmd(makefb, poly, 20_000_000, 2, fb1, 16)
            with self.assertRaises(ValueError):
                sc.build_makefb_cmd(makefb, poly, 0, 0, fb0, 16)
            with self.assertRaises(ValueError):
                sc.build_makefb_cmd(makefb, poly, 20_000_000, 0, fb0, 16, maxbits=0)

            cmd = sc.build_las_cmd(
                las, poly, 50_000_000, 50_100_000, out,
                threads=2, fb0=fb0, fb1=fb1,
                extra_args=["-adjust-strategy", "0"],
            )
            self.assertEqual(cmd[0], str(las))
            # Tuned CP3-240 sieving defaults
            self.assertEqual(cmd[cmd.index("-sqside") + 1], "1")
            self.assertEqual(cmd[cmd.index("-I") + 1], "12")
            self.assertEqual(cmd[cmd.index("-lim0") + 1], "4000000")
            self.assertEqual(cmd[cmd.index("-lim1") + 1], "8000000")
            self.assertEqual(cmd[cmd.index("-lpb0") + 1], "31")
            self.assertEqual(cmd[cmd.index("-lpb1") + 1], "32")
            self.assertEqual(cmd[cmd.index("-mfb0") + 1], "90")
            self.assertEqual(cmd[cmd.index("-mfb1") + 1], "93")
            self.assertEqual(cmd[cmd.index("-lambda0") + 1], "2.8")
            self.assertEqual(cmd[cmd.index("-lambda1") + 1], "2.85")
            self.assertEqual(cmd[cmd.index("-ncurves0") + 1], "10")
            self.assertEqual(cmd[cmd.index("-ncurves1") + 1], "10")
            self.assertEqual(cmd[cmd.index("-bkmult") + 1], "1,1s:1.8")
            self.assertEqual(cmd[cmd.index("-fb0") + 1], str(fb0))
            self.assertEqual(cmd[cmd.index("-fb1") + 1], str(fb1))
            self.assertEqual(cmd[-2:], ["-adjust-strategy", "0"])

            # When -file-cofact is supplied, -ncurves0/1 are omitted
            cmd_strat = sc.build_las_cmd(las, poly, 50_000_000, 50_100_000, out, strategy_file=strat, bkmult="   ")
            self.assertEqual(cmd_strat[cmd_strat.index("-file-cofact") + 1], str(strat))
            self.assertNotIn("-ncurves0", cmd_strat)
            self.assertNotIn("-ncurves1", cmd_strat)
            self.assertNotIn("-bkmult", cmd_strat)

            # Adaptive q-band selection and boundary splitting
            self.assertEqual(sc.select_q_band(50_000_000), sc.BAND_LOW_Q)
            self.assertEqual(sc.select_q_band(350_000_000), sc.BAND_MID_Q)
            self.assertEqual(sc.select_q_band(1_200_000_000), sc.BAND_HIGH_Q)
            self.assertEqual(
                sc.partition_q_ranges(100_000_000, 1_100_000_000, 500_000_000, split_bands=True),
                [
                    (100_000_000, 250_000_000),
                    (250_000_000, 750_000_000),
                    (750_000_000, 1_000_000_000),
                    (1_000_000_000, 1_100_000_000),
                ],
            )

            cmd_nolam = sc.build_las_cmd(
                las, poly, 100, 200, out, lambda0=None, lambda1=None, ncurves0=None, ncurves1=None, bkmult=None
            )
            self.assertNotIn("-lambda0", cmd_nolam)
            self.assertNotIn("-lambda1", cmd_nolam)
            self.assertNotIn("-ncurves0", cmd_nolam)
            self.assertNotIn("-bkmult", cmd_nolam)
            for kwargs in (
                dict(sqside=2),
                dict(threads=0),
                dict(ncurves0=0),
                dict(lambda0=0.0),
            ):
                with self.assertRaises(ValueError):
                    sc.build_las_cmd(las, poly, 100, 200, out, **kwargs)
            with self.assertRaises(ValueError):
                sc.build_las_cmd(las, poly, 200, 200, out)

    def test_sieve_cp3_partition_dry_run_and_atomic_write(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            self.assertEqual(sc.partition_q_ranges(100, 350, 100), [(100, 200), (200, 300), (300, 350)])
            with self.assertRaises(ValueError):
                sc.partition_q_ranges(1, 100, 50)
            with self.assertRaises(ValueError):
                sc.partition_q_ranges(100, 100, 50)

            out_dir = tmp_path / "shards"
            out_dir.mkdir()
            poly = ROOT / "solvers" / "cp3_240" / "cp3_240.poly"
            # Pre-create first shard to verify resume skip
            existing = out_dir / sc.shard_filename(1, 100, 200)
            with gzip.open(existing, "wt", encoding="ascii") as fh:
                fh.write("# header\n1,2:3,5:7,b\n")
            self.assertEqual(sc.count_rels_gz(existing), 1)

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = sc.main([
                    "--cado-build", str(tmp_path / "cado_build"),
                    "--poly", str(poly),
                    "--out-dir", str(out_dir),
                    "--q-start", "100",
                    "--q-end", "300",
                    "--q-step", "100",
                    "--workers", "2",
                    "--precompute-fb",
                    "--dry-run",
                ])
            self.assertEqual(rc, 0)
            captured = buf.getvalue()
            self.assertIn("makefb", captured)
            self.assertIn("cp3_240.roots0.4000000.b12.gz", captured)
            self.assertIn("-maxbits 12", captured)
            self.assertNotIn("-q0 100", captured)
            self.assertIn("-q0 200 -q1 300", captured)

            # Error paths in main()
            self.assertEqual(sc.main(["--cado-build", str(tmp_path), "--poly", str(poly), "--out-dir", str(out_dir), "--q-start", "100", "--q-end", "200", "--workers", "0", "--dry-run"]), 1)
            self.assertEqual(sc.main(["--cado-build", str(tmp_path), "--poly", str(poly), "--out-dir", str(out_dir), "--q-start", "200", "--q-end", "100", "--dry-run"]), 1)
            self.assertEqual(sc.main(["--cado-build", str(tmp_path / "missing"), "--poly", str(poly), "--out-dir", str(out_dir), "--q-start", "100", "--q-end", "200"]), 1)
            # --auto-band rejects --sqside 0 and conflicting explicit overrides
            self.assertEqual(sc.main(["--cado-build", str(tmp_path), "--poly", str(poly), "--out-dir", str(out_dir), "--q-start", "100", "--q-end", "200", "--auto-band", "--sqside", "0", "--dry-run"]), 1)
            self.assertEqual(sc.main(["--cado-build", str(tmp_path), "--poly", str(poly), "--out-dir", str(out_dir), "--q-start", "100", "--q-end", "200", "--auto-band", "--lim0", "5000000", "--dry-run"]), 1)

            # Test --auto-band spanning low (I=14), mid (I=13), and high (I=12) q bands via boundary splitting
            auto_buf = io.StringIO()
            with redirect_stdout(auto_buf):
                rc_auto = sc.main([
                    "--cado-build", str(tmp_path / "cado_build"),
                    "--poly", str(poly),
                    "--out-dir", str(out_dir),
                    "--q-start", "100000000",
                    "--q-end", "1100000000",
                    "--q-step", "500000000",
                    "--workers", "1",
                    "--auto-band",
                    "--precompute-fb",
                    "--dry-run",
                ])
            self.assertEqual(rc_auto, 0)
            auto_out = auto_buf.getvalue()
            self.assertIn("-I 14", auto_out)
            self.assertIn("-I 13", auto_out)
            self.assertIn("-I 12", auto_out)

            # Atomic replace on success + temp cleanup on failure
            def _fake_las_ok(cmd, check=True):
                out_p = Path(cmd[cmd.index("-out") + 1])
                self.assertTrue(out_p.name.endswith(".gz") and ".tmp." in out_p.name)
                with gzip.open(out_p, "wt", encoding="ascii") as fh:
                    fh.write("1,2:3,5:7\n3,4:2,5:b\n")

            with mock.patch.object(sc.subprocess, "run", side_effect=_fake_las_ok):
                q0, q1, rels, _, skipped = sc._run_one_shard(
                    tmp_path / "las", poly, out_dir, 200, 300,
                    sqside=1, log_i=12, lim0=4_000_000, lim1=8_000_000,
                    lpb0=31, lpb1=32, mfb0=90, mfb1=93, lambda0=2.8, lambda1=2.85,
                    ncurves0=10, ncurves1=10, bkmult="1,1s:1.8",
                    threads=2, fb0=None, fb1=None, strategy_file=None, extra_args=(), dry_run=False,
                )
            self.assertEqual((q0, q1, rels, skipped), (200, 300, 2, False))
            self.assertTrue((out_dir / sc.shard_filename(1, 200, 300)).exists())
            self.assertEqual(list(out_dir.glob("*.tmp.*")), [])

            def _fake_las_fail(cmd, check=True):
                out_p = Path(cmd[cmd.index("-out") + 1])
                out_p.write_bytes(b"partial")
                raise subprocess.CalledProcessError(1, cmd)

            with mock.patch.object(sc.subprocess, "run", side_effect=_fake_las_fail):
                with self.assertRaises(subprocess.CalledProcessError):
                    sc._run_one_shard(
                        tmp_path / "las", poly, out_dir, 300, 400,
                        sqside=1, log_i=12, lim0=4_000_000, lim1=8_000_000,
                        lpb0=31, lpb1=32, mfb0=90, mfb1=93, lambda0=2.8, lambda1=2.85,
                        ncurves0=10, ncurves1=10, bkmult="1,1s:1.8",
                        threads=2, fb0=None, fb1=None, strategy_file=None, extra_args=(), dry_run=False,
                    )
            self.assertFalse((out_dir / sc.shard_filename(1, 300, 400)).exists())
            self.assertEqual(list(out_dir.glob("*.tmp.*")), [])

            metrics = sc.format_cost_metrics(1000, 10.0, 128, hourly_rate=0.52)
            self.assertIn("100.0 rel/s", metrics)
            self.assertIn("$1.44/1M", metrics)

    def test_analyze_rels_dedup_windows_and_edge_cases(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            self.assertEqual(ar.canonical_ab(-7, 0), (7, 0))
            self.assertEqual(ar.canonical_ab(7, 0), (7, 0))
            self.assertEqual(ar.canonical_ab(-10, -3), (10, 3))

            s1 = tmp_path / "a.rels.gz"
            s2 = tmp_path / "b.rels"
            # Prime 0x80000001 = 2^31 + 1 (fits lpb=32, exceeds lpb=31)
            # Prime 0x40000001 = 2^30 + 1 (fits lpb=31, exceeds lpb=30)
            with gzip.open(s1, "wt", encoding="ascii") as fh:
                fh.write("# comment line\n")
                fh.write("10,3:2,2,3,5:7,b\n")  # repeated prime 2 on side 0
                fh.write("-10,-3:2,3,5:7,b\n")  # projective duplicate of (10, 3)
                fh.write("Taken: 11,4:2,40000001:3,80000001\n")
                fh.write("-5,0::5,7\n")  # empty side 0 prime list + b=0 canonicalization
            s2.write_text(
                "10,3:2,3,5:7,b\n"  # exact duplicate across shard
                "bad_line_without_colons\n"
                "9,2:-2,3:5\n"  # negative hex prime -> malformed
                "9,4:0,3:5\n"  # prime <= 1 -> malformed
                "13,5:2,3:5,7,d\n",
                encoding="ascii",
            )

            # Passing overlapping dir + file must deduplicate paths
            files = ar.iter_shard_files([tmp_path, s1])
            self.assertEqual(files, [s1, s2])
            with self.assertRaises(FileNotFoundError):
                ar.iter_shard_files([tmp_path / "does_not_exist.rels.gz"])

            res = ar.analyze_shards(files, windows=((31, 32), (30, 31), (29, 30)))
            self.assertEqual(res.files, 2)
            self.assertEqual(res.total_rels, 6)
            self.assertEqual(res.unique_rels, 4)
            self.assertEqual(res.duplicates, 2)
            self.assertEqual(res.malformed, 3)
            self.assertAlmostEqual(res.dup_rate, 2 / 6, places=9)

            w31, w30, w29 = res.windows
            self.assertEqual(w31.rels, 4)
            self.assertEqual(w30.rels, 3)  # excludes (11,4)
            self.assertEqual(w29.rels, 3)
            self.assertEqual(w29.unique_primes, len({2, 3, 5}) + len({5, 7, 11, 13}))
            report = ar.format_report(res)
            self.assertIn("[lpb 31/32]", report)
            self.assertIn("distinct_primes=", report)

            with self.assertRaises(ValueError):
                ar.parse_windows("1/32")
            with self.assertRaises(ValueError):
                ar.parse_windows("bad")

            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(ar.main([str(tmp_path), "--windows", "31/32"]), 0)
            self.assertIn("[lpb 31/32]", buf.getvalue())
            self.assertEqual(ar.main([str(tmp_path), "--windows", "bad"]), 1)
            self.assertEqual(ar.main([str(tmp_path / "missing")]), 1)

            # Corrupt gzip shard returns rc=1 cleanly in main()
            bad_gz = tmp_path / "corrupt.rels.gz"
            bad_gz.write_bytes(b"not a valid gzip stream")
            self.assertEqual(ar.main([str(bad_gz)]), 1)

    def test_run_cado_dlp_sh_syntax(self):
        sh = ROOT / "solvers" / "cp3_240" / "run_cado_dlp.sh"
        res = subprocess.run(["bash", "-n", str(sh)], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)
        text = sh.read_text(encoding="utf-8")
        self.assertIn('LPB0="${LPB0:-31}"', text)
        self.assertIn('LPB1="${LPB1:-32}"', text)
        self.assertIn(f'ELL="{c3.R}"', text)
        self.assertIn('BWC_SOL="$WORK/bwc/K.sols0-1.0.txt"', text)
        # Dynamic NRELS reads recursively from dup1.list (not flat dup1/*.gz) and skips # comments
        self.assertNotIn('"$WORK/dup1/"*.gz', text)
        self.assertIn('grep -vc "^#"', text)
        self.assertIn('< "$WORK/dup1.list"', text)
        # freerel must pass -dl for non-monic poly1
        freerel_block = text.split('sieve/freerel"')[1].split('fi')[0]
        self.assertIn("-dl", freerel_block)
        # purge must pass -outdel and NOT nonexistent -nrels / -col-min-index / -col-max-index
        purge_block = text.split('filter/purge"')[1].split('merge-dl')[0]
        self.assertIn('-outdel "$WORK/relsdel.gz"', purge_block)
        self.assertNotIn("-nrels", purge_block)
        self.assertNotIn("-col-min-index", purge_block)
        self.assertNotIn("-col-max-index", purge_block)
        # merge-dl must use -skip 0 (not 32) and DLP target_density default 100
        self.assertIn('TARGET_DENSITY="${TARGET_DENSITY:-100}"', text)
        merge_block = text.split('filter/merge-dl"')[1].split('replay-dl')[0]
        self.assertIn("-skip 0", merge_block)
        self.assertNotIn("-skip 32", merge_block)
        self.assertIn('-target_density "$TARGET_DENSITY"', merge_block)
        # filter/sm uses OMP_NUM_THREADS and -sm-mode 2018 (NOT -t, which sm rejects)
        sm_block = text.split('filter/sm"')[1].split('NRHS=')[0]
        self.assertIn("-sm-mode 2018", sm_block)
        self.assertNotIn(" -t ", sm_block)
        self.assertIn('OMP_NUM_THREADS="$THREADS" "$BUILD_DIR/filter/sm"', text)
        # bwc.pl derives m/n from sm.txt NRHS
        self.assertIn("NRHS=", text)
        self.assertIn('m="$BWC_M" n="$BWC_N"', text)
        # reconstructlog-dl uses BWC_SOL (K.sols0-1.0.txt), -relsdel, -sm-mode 2018, -mt, and NOT -t / -his / -sm
        recon_block = text.split('reconstructlog-dl"')[1]
        self.assertIn('"$BWC_SOL"', recon_block)
        self.assertIn('-relsdel "$WORK/relsdel.gz"', recon_block)
        self.assertIn("-sm-mode 2018", recon_block)
        self.assertIn("-mt ", recon_block)
        self.assertNotIn(" -t ", recon_block)
        self.assertNotIn(" -his ", recon_block)
        self.assertNotIn(" -sm ", recon_block)

    def test_cp3_6d_lll_cpp_python_parity(self):
        poly_path = ROOT / "solvers" / "cp3_240" / "cp3_240.poly"
        _, _, g_poly = s3.load_poly(poly_path)
        g_m = s3.monic_mod_p(g_poly)
        w0 = s3.find_field_isomorphism(g_m)
        T = c3.find_fp3_point()
        z = s3.apply_iso(c3.tate_pairing((c3.GX, c3.GY), T), w0, g_m)

        # Stage-5A 6D basis
        Mz = [list(s3.gfp3_mul(e, z, g_m)) for e in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]
        b_stage5a = [
            [c3.P, 0, 0, 0, 0, 0],
            [0, c3.P, 0, 0, 0, 0],
            [0, 0, c3.P, 0, 0, 0],
            [Mz[0][0], Mz[0][1], Mz[0][2], 1, 0, 0],
            [Mz[1][0], Mz[1][1], Mz[1][2], 0, 1, 0],
            [Mz[2][0], Mz[2][1], Mz[2][2], 0, 0, 1],
        ]
        py_5a = s3._lll_reduce(b_stage5a, use_fast=False)
        auto_5a = s3._lll_reduce(b_stage5a, use_fast=True)
        self.assertEqual(auto_5a, py_5a)
        if s3._CP3_FAST_LIB is not None:
            fast_5a = s3._lll_reduce_fast(b_stage5a)
            self.assertEqual(fast_5a, py_5a)

        # Guillevic projective degree-5 6D basis
        xk = [(1, 0, 0)]
        for _ in range(5):
            xk.append(s3.gfp3_mul(xk[-1], (0, 1, 0), g_m))
        piv = next(i for i in range(3) if z[i] % c3.P != 0)
        inv_zp = pow(z[piv], -1, c3.P)
        others = [i for i in range(3) if i != piv]
        u1 = [0, 0, 0]
        u1[piv] = (-z[others[0]] * inv_zp) % c3.P
        u1[others[0]] = 1
        u2 = [0, 0, 0]
        u2[piv] = (-z[others[1]] * inv_zp) % c3.P
        u2[others[1]] = 1
        a = [sum(u1[j] * xk[k][j] for j in range(3)) % c3.P for k in range(6)]
        b = [sum(u2[j] * xk[k][j] for j in range(3)) % c3.P for k in range(6)]
        p0, p1, det = next(
            (i, j, (a[i] * b[j] - a[j] * b[i]) % c3.P)
            for i in range(6) for j in range(i + 1, 6)
            if (a[i] * b[j] - a[j] * b[i]) % c3.P != 0
        )
        inv_det = pow(det, -1, c3.P)
        b_guil = [[c3.P if c == p0 else 0 for c in range(6)], [c3.P if c == p1 else 0 for c in range(6)]]
        for k in range(6):
            if k in (p0, p1):
                continue
            rhs0, rhs1 = (-a[k]) % c3.P, (-b[k]) % c3.P
            row = [0] * 6
            row[p0] = (inv_det * (b[p1] * rhs0 - a[p1] * rhs1)) % c3.P
            row[p1] = (inv_det * (-b[p0] * rhs0 + a[p0] * rhs1)) % c3.P
            row[k] = 1
            b_guil.append(row)
        py_g = s3._lll_reduce(b_guil, use_fast=False)
        self.assertEqual(s3._lll_reduce(b_guil, use_fast=True), py_g)
        if s3._CP3_FAST_LIB is not None:
            self.assertEqual(s3._lll_reduce_fast(b_guil), py_g)

        # Rank-deficient basis safely falls back to pure-Python _lll_reduce without crashing
        deg_b = [[1, 0, 0, 0, 0, 0], [2, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0],
                 [0, 0, 1, 0, 0, 0], [0, 0, 0, 1, 0, 0], [0, 0, 0, 0, 1, 0]]
        self.assertEqual(s3._lll_reduce(deg_b, use_fast=True), s3._lll_reduce(deg_b, use_fast=False))

    def test_las_cpu_persistent_serve_protocol(self):
        las_bin = ROOT / "solvers" / "cp3_240" / "las_cpu"
        if not las_bin.exists():
            subprocess.run(["make", "-C", str(ROOT / "solvers" / "cp3_240"), "las_cpu"], check=True)
        poly_path = ROOT / "solvers" / "cp3_240" / "cp3_240.poly"
        _, f_poly, g_poly = s3.load_poly(poly_path)

        # Raw stdin/stdout protocol test
        proc = subprocess.Popen(
            [
                str(las_bin), "--poly", str(poly_path),
                "--lim0", "2000000", "--lim1", "4000000",
                "--galois", "autom3.2g", "-t", "2", "--quiet", "--serve",
            ],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        try:
            self.assertEqual(proc.stdout.readline().strip(), "ready")
            proc.stdin.write("PING\n")
            proc.stdin.flush()
            self.assertEqual(proc.stdout.readline().strip(), "PONG")

            # Invalid queries return ERROR without terminating daemon (bounds parity with main())
            for bad_cmd in (
                "SQ 9 101",
                "SQ 1 -1",
                "SQ 1 1000037 rho=-5",
                "SQ 1 1000037 exit_early=-1",
                f"SQ 1 {1 << 52}",
                "SQ 1 1000037 lambda0=nan",
                "SQ 1 1000037 lambda1=0",
                "SQ 1 1000037 lambda0=101",
                "SQ 1 1000037 ncurves0=-1",
                "SQ 1 101abc",
            ):
                proc.stdin.write(bad_cmd + "\n")
                proc.stdin.flush()
                err_ln = proc.stdout.readline().strip()
                self.assertTrue(err_ln.startswith("ERROR "), f"{bad_cmd!r} -> {err_ln!r}")

            # Valid special-q query returns relations + DONE <count>
            proc.stdin.write("SQ 1 1000037 I=12 lpb0=31 lpb1=32 mfb0=90 mfb1=93 exit_early=2 --verify\n")
            proc.stdin.flush()
            lines = []
            while True:
                ln = proc.stdout.readline().strip()
                if ln.startswith("DONE "):
                    n_done = int(ln.split()[1])
                    break
                lines.append(ln)
            self.assertEqual(len(lines), n_done)
            self.assertGreater(n_done, 0)
            for ln in lines:
                parsed = s3.parse_cado_relation_line(ln)
                self.assertIsNotNone(parsed)
                a, b, p0, p1 = parsed
                v0 = abs(s3.eval_poly_homog(f_poly, a, b))
                v1 = abs(s3.eval_poly_homog(g_poly, a, b))
                for p in p0:
                    self.assertEqual(v0 % p, 0)
                for p in p1:
                    self.assertEqual(v1 % p, 0)

            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            proc.stdin.close()
            self.assertEqual(proc.wait(timeout=5), 0)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            for st in (proc.stdin, proc.stdout, proc.stderr):
                if st is not None:
                    try:
                        st.close()
                    except OSError:
                        pass

        # PersistentLasCpu wrapper + make_adaptive_las_descent test
        with s3.PersistentLasCpu(poly_path, las_bin, lim0=2000000, lim1=4000000, threads=2) as plc:
            self.assertTrue(plc.ping())
            rels = plc.query(1, 1000037, rho=417358, log_i=12, lpb0=31, lpb1=32, mfb0=90, mfb1=93, exit_early=2)
            self.assertGreater(len(rels), 0)
            df = s3.make_adaptive_las_descent(poly_path, None, None, las_bin, persistent_las=plc)
            self.assertIsNotNone(df)


if __name__ == "__main__":
    unittest.main()
