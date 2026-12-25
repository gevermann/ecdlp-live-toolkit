#!/usr/bin/env python3
"""Unit and mock end-to-end tests for sieve_gpu_hf.py and colab_g4_supervisor.py."""
from __future__ import annotations

import gzip
import json
from pathlib import Path
import stat
import sys
import tarfile
import tempfile
import threading
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import colab_g4_supervisor as sup  # noqa: E402
import sieve_gpu_hf as worker  # noqa: E402


class TestIntervalsAndParsing(unittest.TestCase):
    def test_parse_shard_filename_and_bucketing(self) -> None:
        rp = worker.shard_repo_path("raw_canonical_i16/sq1", "cp3_sq1_I16_21000000_21400000.rels.gz", 21_000_000)
        self.assertEqual(rp, "raw_canonical_i16/sq1/q0000m/cp3_sq1_I16_21000000_21400000.rels.gz")
        rp2 = worker.shard_repo_path("raw_canonical_i16/sq1", "cp3_sq1_I16_1250000000_1250400000.rels.gz", 1_250_000_000)
        self.assertEqual(rp2, "raw_canonical_i16/sq1/q1200m/cp3_sq1_I16_1250000000_1250400000.rels.gz")

        self.assertEqual(worker.parse_shard_filename(rp), (1, 16, 21000000, 21400000))
        self.assertEqual(worker.parse_shard_filename("cp3_sq0_I15_100_200.rels.gz"), (0, 15, 100, 200))
        self.assertIsNone(worker.parse_shard_filename("cp3_sq1_I16_200_100.rels.gz"))
        self.assertIsNone(worker.parse_shard_filename("README.md"))
        self.assertEqual(
            worker.parse_shard_filename("cp3_sq1_500_600.rels.gz", default_log_i=16),
            (1, 16, 500, 600),
        )
        self.assertIsNone(worker.parse_shard_filename("cp3_sq1_500_600.rels.gz"))

    def test_merge_and_subtract_intervals(self) -> None:
        merged = worker.merge_intervals([(10, 20), (20, 30), (5, 12), (40, 50), (60, 55)])
        self.assertEqual(merged, [(5, 30), (40, 50)])

        rem = worker.subtract_intervals((0, 100), [(5, 30), (40, 50), (95, 120)])
        self.assertEqual(rem, [(0, 5), (30, 40), (50, 95)])
        self.assertEqual(worker.subtract_intervals((10, 20), [(0, 25)]), [])
        self.assertEqual(worker.subtract_intervals((10, 20), []), [(10, 20)])

    def test_extract_covered_only_skips_target_or_higher_I(self) -> None:
        sample = {
            "cp3_post_local": [
                {"sqside": 1, "I": 15, "q0": 2050000000, "q1": 2147000000},
                {"sqside": 1, "I": 16, "q0": 20000000, "q1": 20905000},
                {"sqside": 0, "I": 16, "q0": 20000000, "q1": 30000000},
            ],
            "covered_intervals": {
                "sq1_step20000": {
                    "sqside": 1,
                    "q_step": 20000,
                    "band_hint": "I=15 (lim0=10M-20M)",
                    "merged_intervals": [[80000000, 120000000]],
                },
                "sq1_step5000": {
                    "sqside": 1,
                    "q_step": 5000,
                    "band_hint": "I=16 (lim0=20M, lim1=32M, nc=18/22)",
                    "merged_intervals": [[120000000, 120695000], [140000000, 140340000]],
                },
                "sq1_step10000": {
                    "sqside": 1,
                    "q_step": 10000,
                    "band_hint": "q_step=10000",
                    "merged_intervals": [[20000000, 79900000]],
                },
            },
        }
        cov16 = worker.extract_covered_intervals_from_sieved_json(sample, sqside=1, target_log_i=16)
        self.assertEqual(
            cov16,
            [(20000000, 20905000), (120000000, 120695000), (140000000, 140340000)],
        )
        cov15 = worker.extract_covered_intervals_from_sieved_json(sample, sqside=1, target_log_i=15)
        self.assertIn((80000000, 120695000), cov15)
        self.assertIn((2050000000, 2147000000), cov15)

    def test_work_queue_concurrent_exact_partition_and_max_chunks(self) -> None:
        base = [(100, 550), (700, 1000)]
        for rev in (False, True):
            wq = worker.WorkQueue(base, reverse=rev)
            got = []
            lock = threading.Lock()

            def pull(step: int) -> None:
                while True:
                    it = wq.pop(step)
                    if it is None:
                        break
                    with lock:
                        got.append(it)

            t1 = threading.Thread(target=pull, args=(73,))
            t2 = threading.Thread(target=pull, args=(19,))
            t1.start()
            t2.start()
            t1.join()
            t2.join()

            got_sorted = sorted(got)
            for (a1, b1), (a2, b2) in zip(got_sorted, got_sorted[1:]):
                self.assertLessEqual(b1, a2, f"Overlap detected: {(a1, b1)} vs {(a2, b2)}")
            self.assertEqual(worker.merge_intervals(got_sorted), base)
            self.assertEqual(wq.remaining_q(), 0)

        # Atomic max_chunks=1 under concurrency (M2 fix)
        wq_one = worker.WorkQueue([(0, 1000)], max_chunks=1)
        results = []
        rlock = threading.Lock()

        def grab() -> None:
            it = wq_one.pop(100)
            if it is not None:
                with rlock:
                    results.append(it)

        threads = [threading.Thread(target=grab) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(len(results), 1)
        # Requeue releases the reservation
        wq_one.requeue(results[0])
        self.assertIsNotNone(wq_one.pop(100))

    def test_fetch_hf_tree_paginated(self) -> None:
        pages = {
            "https://huggingface.co/api/datasets/u/r/tree/main/sub?recursive=true": (
                json.dumps([
                    {"type": "file", "path": "sub/q0000m/cp3_sq1_I16_100_200.rels.gz"},
                    {"type": "directory", "path": "sub/q0000m"},
                ]).encode("utf-8"),
                {"link": '<https://huggingface.co/api/datasets/u/r/tree/main/sub?cursor=p2>; rel="next"'},
            ),
            "https://huggingface.co/api/datasets/u/r/tree/main/sub?cursor=p2": (
                json.dumps([
                    {"type": "file", "path": "sub/q0100m/cp3_sq1_I16_200_300.rels.gz"},
                ]).encode("utf-8"),
                {},
            ),
        }

        def fake_get(url, token=None, timeout=30, max_retries=5):
            return pages[url]

        with mock.patch.object(worker, "_http_get_with_retry", side_effect=fake_get):
            entries = worker.fetch_hf_tree_paginated("u/r", "sub")
        self.assertEqual(
            [e["path"] for e in entries],
            [
                "sub/q0000m/cp3_sq1_I16_100_200.rels.gz",
                "sub/q0100m/cp3_sq1_I16_200_300.rels.gz",
            ],
        )


class TestValidationAndStderr(unittest.TestCase):
    def test_validate_and_compress_rels_valid_empty_and_invalid(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            raw = p / "good.rels"
            gz = p / "good.rels.gz"
            raw.write_text(
                "# comment line\n"
                "-12345,678:2,3,5,1a3f:7,b,deadbeef\n"
                "987654321098765,1::2,3\n"
                "\n",
                encoding="ascii",
            )
            n, size, sha = worker.validate_and_compress_rels(raw, gz)
            self.assertEqual(n, 2)
            self.assertGreater(size, 0)
            self.assertEqual(len(sha), 64)
            with gzip.open(gz, "rt", encoding="ascii") as f:
                lines = [ln.strip() for ln in f]
            self.assertEqual(lines, ["-12345,678:2,3,5,1a3f:7,b,deadbeef", "987654321098765,1::2,3"])

            # Empty valid shard (0 rels)
            empty_raw = p / "empty.rels"
            empty_gz = p / "empty.rels.gz"
            empty_raw.write_text("", encoding="ascii")
            n0, size0, _ = worker.validate_and_compress_rels(empty_raw, empty_gz)
            self.assertEqual(n0, 0)
            self.assertGreater(size0, 0)

            bad = p / "bad.rels"
            bad.write_text("123,-5:2,3:5,7\n", encoding="ascii")
            with self.assertRaises(ValueError):
                worker.validate_and_compress_rels(bad, p / "bad.rels.gz")

            bad2 = p / "bad2.rels"
            bad2.write_text("123,5:not_hex_zz:5\n", encoding="ascii")
            with self.assertRaises(ValueError):
                worker.validate_and_compress_rels(bad2, p / "bad2.rels.gz")

    def test_parse_las_stderr_exact_formats(self) -> None:
        # Path containing "overflow" in banner must NOT false-positive (M1 fix)
        ok_err = (
            "# las_gpu v4 (RTX PRO 6000): poly=/tmp/overflow_dir/cp3_240.poly\n"
            "# Done GPU: 452 rels from 158 sqs (2.86 rel/sq, 197326.7M pts, surv=8101970) in 12.63s wall\n"
        )
        st, err = worker.parse_las_stderr(ok_err)
        self.assertIsNone(err)
        assert st is not None
        self.assertEqual(st["rels"], 452.0)

        # Exact las_gpu.cu:1992 hard overflow (fine=3) MUST fail
        ov_err = (
            "# WARNING: GPU buffer overflows detected (safe min_p fallback applied): coarse=0 fine=3 blk_surv=0 batch_surv=0 surv_fb=0 rel_out=0 horiz=0 always=0 sm_horiz=0 tasks=0\n"
            "# Done GPU: 10 rels from 5 sqs (2.00 rel/sq, 100.0M pts, surv=50) in 1.00s wall\n"
        )
        st2, err2 = worker.parse_las_stderr(ov_err)
        self.assertIsNone(st2)
        self.assertIsNotNone(err2)

        # Benign soft overflow (blk_surv=255 / surv_fb=10, all hard buffers=0) MUST pass
        soft_ov_err = (
            "# WARNING: GPU buffer overflows detected (safe min_p fallback applied): coarse=0 fine=0 blk_surv=255 batch_surv=0 surv_fb=10 rel_out=0 horiz=0 always=0 sm_horiz=0 tasks=0\n"
            "# Done GPU: 85207 rels from 3930 sqs (21.68 rel/sq, 4827507.2M pts, surv=1259005769) in 469.48s wall\n"
        )
        st2b, err2b = worker.parse_las_stderr(soft_ov_err)
        self.assertIsNone(err2b)
        assert st2b is not None
        self.assertEqual(st2b["rels"], 85207.0)

        # Missing # Done MUST fail (H2 fix)
        st3, err3 = worker.parse_las_stderr("# las_gpu v4 (RTX PRO 6000): poly=cp3_240.poly\n")
        self.assertIsNone(st3)
        self.assertIsNotNone(err3)


class TestEndToEndMockWorker(unittest.TestCase):
    def _make_stub(self, path: Path, body: str) -> None:
        path.write_text(body, encoding="utf-8")
        path.chmod(path.stat().st_mode | stat.S_IXUSR)

    def test_hybrid_worker_mock_binaries_batched_hf_and_retry(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            fake_gpu = p / "fake_las_gpu"
            fake_cpu = p / "fake_las_cpu"
            stub = (
                "#!/usr/bin/env python3\n"
                "import sys\n"
                "args = sys.argv[1:]\n"
                "if '--self-test' in args:\n"
                "    print('[PASS] mock self-test')\n"
                "    sys.exit(0)\n"
                "q0 = int(args[args.index('--q0') + 1])\n"
                "q1 = int(args[args.index('--q1') + 1])\n"
                "out = args[args.index('--out') + 1]\n"
                "with open(out, 'w') as f:\n"
                "    f.write(f'{q0},1:2,3:5,7\\n')\n"
                "    f.write(f'-{q1},3:b,d:11,13\\n')\n"
                "tag = 'Done GPU' if 'gpu' in sys.argv[0] else 'Done'\n"
                "sys.stderr.write(f'# {tag}: 2 rels from 1 sqs (2.00 rel/sq, 100.0M pts, surv=10) in 0.05s wall\\n')\n"
            )
            self._make_stub(fake_gpu, stub)
            self._make_stub(fake_cpu, stub)

            committed_batches = []
            commit_calls = [0]

            class FakeStore:
                def __init__(self, repo_id, token, enabled=True):
                    self.repo_id = repo_id
                    self.enabled = enabled

                def fetch_sieved_q_ranges(self):
                    return {
                        "cp3_post_local": [{"sqside": 1, "I": 16, "q0": 1000, "q1": 1200}],
                        "covered_intervals": {},
                    }

                def list_uploaded_shards(self, subdir):
                    return {"cp3_sq1_I16_1200_1300.rels.gz"}

                def commit_files(self, files, msg, max_retries=6, cancel_event=None):
                    commit_calls[0] += 1
                    # Simulate transient failure on first flush; final force=True must recover all shards!
                    if commit_calls[0] == 1:
                        raise RuntimeError("simulated transient HF 503")
                    committed_batches.append(([rp for _, rp in files], msg))

            out_dir = p / "work"
            tok_file = p / ".tok"
            tok_file.write_text("hf_dummy_token\n", encoding="utf-8")

            with mock.patch.object(worker, "HFDatasetStore", FakeStore):
                rc = worker.main(
                    [
                        "--poly", str(HERE / "cp3_240.poly"),
                        "--out-dir", str(out_dir),
                        "--gpu-bin", str(fake_gpu),
                        "--cpu-bin", str(fake_cpu),
                        "--q-start", "1000",
                        "--q-end", "2000",
                        "--gpu-chunk-q", "300",
                        "--cpu-chunk-q", "100",
                        "--hybrid",
                        "--cpu-threads", "2",
                        "--heartbeat-sec", "0",
                        "--upload-every-shards", "2",
                        "--hf-token-file", str(tok_file),
                        "--delete-token-file",
                        "--worker-id", "testw",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertFalse(tok_file.exists(), "Token file must be deleted immediately after reading")

            uploaded_shards = []
            for paths, _msg in committed_batches:
                for rp in paths:
                    if rp.endswith(".rels.gz"):
                        self.assertIn("/q0000m/", rp)
                        parsed = worker.parse_shard_filename(rp)
                        self.assertIsNotNone(parsed)
                        assert parsed is not None
                        uploaded_shards.append((parsed[2], parsed[3]))
            self.assertEqual(worker.merge_intervals(uploaded_shards), [(1300, 2000)])
            self.assertEqual(list((out_dir / "shards").glob("*.rels.gz")), [])
            status_paths = [
                rp
                for paths, _msg in committed_batches
                for rp in paths
                if rp.endswith(".json")
            ]
            self.assertTrue(status_paths)
            for sp in status_paths:
                self.assertEqual(sp, "raw_canonical_i16/sq1/status/testw.json")

    def test_custom_hf_subdir_status_upload_and_cpu_srcs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            fake_gpu = p / "fake_las_gpu"
            self._make_stub(
                fake_gpu,
                "#!/usr/bin/env python3\n"
                "import sys\n"
                "args = sys.argv[1:]\n"
                "q0 = int(args[args.index('--q0') + 1])\n"
                "out = args[args.index('--out') + 1]\n"
                "open(out, 'w').write(f'{q0},1:2:3\\n')\n"
                "sys.stderr.write('# Done GPU: 1 rels from 1 sqs (1.00 rel/sq, 10.0M pts, surv=5) in 0.01s wall\\n')\n",
            )
            committed_paths = []

            class FakeStore:
                def __init__(self, repo_id, token, enabled=True):
                    pass

                def fetch_sieved_q_ranges(self):
                    return None

                def list_uploaded_shards(self, subdir):
                    return set()

                def commit_files(self, files, msg, max_retries=6, cancel_event=None):
                    committed_paths.extend(rp for _, rp in files)

            with mock.patch.object(worker, "HFDatasetStore", FakeStore):
                rc = worker.main(
                    [
                        "--poly", str(HERE / "cp3_240.poly"),
                        "--out-dir", str(p / "work"),
                        "--gpu-bin", str(fake_gpu),
                        "--no-hybrid",
                        "--no-sieved-ranges",
                        "--heartbeat-sec", "0",
                        "--hf-subdir", "custom_band/sq0",
                        "--sqside", "0",
                        "--q-start", "1000",
                        "--q-end", "1100",
                        "--gpu-chunk-q", "100",
                        "--worker-id", "wcustom",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertIn("custom_band/sq0/status/wcustom.json", committed_paths)
            self.assertFalse(any("raw_canonical_i" in rp for rp in committed_paths))

            # Also verify ensure_binaries triggers las_cpu rebuild when cofac_u192.hpp is newer
            src_dir = p / "src"
            build_dir = p / "build"
            src_dir.mkdir()
            build_dir.mkdir()
            for name in ("las_gpu.cu", "las_gpu_kernels.h", "las_common.h", "las_cpu.cpp", "cofac_u192.hpp"):
                (src_dir / name).write_text("// stub\n", encoding="utf-8")
            gpu_bin = build_dir / "las_gpu"
            cpu_bin = build_dir / "las_cpu"
            gpu_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            cpu_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            gpu_bin.chmod(0o755)
            cpu_bin.chmod(0o755)
            import os
            now = 2_000_000_000.0
            for f in src_dir.iterdir():
                os.utime(f, (now - 100.0, now - 100.0))
            os.utime(gpu_bin, (now, now))
            os.utime(cpu_bin, (now, now))
            os.utime(src_dir / "cofac_u192.hpp", (now + 50.0, now + 50.0))
            hw = worker.GpuHardware("mock", 32768, 8, 9, 12, 4, 8, 32.0)
            with mock.patch.object(worker.subprocess, "run") as mrun:
                worker.ensure_binaries(src_dir, build_dir, hw, device=0, build_cpu=True, run_self_test=False)
            self.assertTrue(
                any("las_cpu.cpp" in " ".join(str(x) for x in call.args[0]) for call in mrun.call_args_list),
                "cofac_u192.hpp mtime update must trigger las_cpu rebuild",
            )

    def test_mismatched_rel_count_rejected_and_not_uploaded(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            bad_gpu = p / "bad_las_gpu"
            # Reports 5 rels in stderr but only writes 1 line -> must be rejected (H2 fix)
            self._make_stub(
                bad_gpu,
                "#!/usr/bin/env python3\n"
                "import sys\n"
                "out = sys.argv[sys.argv.index('--out') + 1]\n"
                "open(out, 'w').write('10,1:2:3\\n')\n"
                "sys.stderr.write('# Done GPU: 5 rels from 1 sqs (5.00 rel/sq, 10.0M pts, surv=5) in 0.01s wall\\n')\n",
            )
            commits = []

            class FakeStore:
                def __init__(self, repo_id, token, enabled=True):
                    pass

                def fetch_sieved_q_ranges(self):
                    return None

                def list_uploaded_shards(self, subdir):
                    return set()

                def commit_files(self, files, msg, max_retries=6, cancel_event=None):
                    commits.append(files)

            with mock.patch.object(worker, "HFDatasetStore", FakeStore):
                rc = worker.main(
                    [
                        "--poly", str(HERE / "cp3_240.poly"),
                        "--out-dir", str(p / "work"),
                        "--gpu-bin", str(bad_gpu),
                        "--no-hybrid",
                        "--no-sieved-ranges",
                        "--heartbeat-sec", "0",
                        "--q-start", "1000",
                        "--q-end", "1100",
                        "--gpu-chunk-q", "100",
                    ]
                )
            self.assertEqual(rc, 1)
            self.assertEqual(commits, [])


class TestColabSupervisor(unittest.TestCase):
    def test_parse_usage_and_real_sessions(self) -> None:
        bal, rate, active = sup.parse_colab_usage(
            "Current balance: 3089.67 compute units\nUsage rate: 12.35/hr\nActive assignments: 1\n"
        )
        self.assertAlmostEqual(bal, 3089.67)
        self.assertAlmostEqual(rate, 12.35)
        self.assertEqual(active, 1)

        # Real colab_cli format (C3 fix)
        s = sup.parse_colab_sessions(
            "[?] gpu-g4-s-use5b0-2v9wao5uknqpj | Hardware: G4 | Shape: Standard | Variant: GPU\n"
            "[cp3-g4] m-s-abc123 | Hardware: G4 | Shape: Standard | Variant: GPU\n"
        )
        self.assertEqual(
            s,
            [
                ("?", "gpu-g4-s-use5b0-2v9wao5uknqpj"),
                ("cp3-g4", "m-s-abc123"),
            ],
        )

    def test_effective_session_hours_capping(self) -> None:
        # 55 CUs with min_cus=50 -> usable=5, minus 2 buffer = 3 CUs -> 0.243h (< 0.25h min -> won't launch)
        self.assertAlmostEqual(
            sup.compute_effective_session_hours(11.5, 55.0, 50.0, 0.0, 0.0, 12.35),
            0.243,
            places=3,
        )
        # max_cus_spend=25 -> (25-2)/12.35 = 1.862h (never overshoots max_cus_spend!)
        self.assertAlmostEqual(
            sup.compute_effective_session_hours(11.5, 3000.0, 50.0, 25.0, 0.0, 12.35),
            1.862,
            places=3,
        )
        # Plenty of CUs -> capped at requested 11.5h
        self.assertAlmostEqual(
            sup.compute_effective_session_hours(11.5, 3000.0, 50.0, 0.0, 0.0, 12.35),
            11.5,
            places=3,
        )

    def test_build_source_bundle_and_bootstrap_pumping(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tar_path = Path(td) / "bundle.tar.gz"
            sup.build_source_bundle(HERE, tar_path)
            with tarfile.open(tar_path, "r:gz") as tf:
                names = set(tf.getnames())
            self.assertEqual(names, set(sup.BUNDLE_FILES))
            self.assertIn("cofac_u192.hpp", names)

        boot = sup.generate_remote_bootstrap_script(["--dry-run"])
        self.assertIn("sys.stdout.write(line)", boot)
        self.assertIn("os.unlink(TOKEN_PATH)", boot)

    def test_supervisor_stops_on_exception_and_enforces_cu_floor_and_failure_cap(self) -> None:
        # Case 1: Exception during exec_file -> must ALWAYS call stop()
        events = []

        class CrashCLI:
            def usage(self):
                return (300.0, 0.0, 0)

            def sessions(self):
                return []

            def new_session(self, name, gpu):
                events.append(("new", name, gpu))

            def upload(self, name, local_path, remote_path):
                events.append(("upload", name, remote_path))

            def exec_file(self, name, script_path, idle_timeout_sec=900.0, stop_event=None):
                events.append(("exec", name, idle_timeout_sec))
                raise RuntimeError("simulated disconnect")

            def stop(self, name):
                events.append(("stop", name))
                return True

        args = sup.parse_args(["--min-cus", "50.0", "--max-sessions", "2", "--cooldown-sec", "0", "--no-upload"])
        with mock.patch.object(sup, "query_uncovered_q_span", return_value=[(21_000_000, 22_000_000)]):
            with self.assertRaises(RuntimeError):
                sup.run_supervised_campaign(args, cli=CrashCLI())
        self.assertEqual(events[-1], ("stop", "cp3-g4"))

        # Case 2: CU floor reached after session 1 -> cleanly stops before session 2
        sessions_run = [0]

        class FloorCLI:
            def __init__(self):
                self.bals = [200.0, 200.0, 52.0, 52.0]  # 52 CUs -> eff_hours < 0.25 -> stops before session 2

            def usage(self):
                return (self.bals.pop(0) if len(self.bals) > 1 else self.bals[0], 0.0, 0)

            def sessions(self):
                return []

            def new_session(self, name, gpu):
                pass

            def upload(self, name, local_path, remote_path):
                pass

            def exec_file(self, name, script_path, idle_timeout_sec=900.0, stop_event=None):
                sessions_run[0] += 1
                return 0

            def stop(self, name):
                return True

        args2 = sup.parse_args(["--min-cus", "50.0", "--max-sessions", "5", "--cooldown-sec", "0", "--no-upload"])
        with mock.patch.object(sup, "query_uncovered_q_span", return_value=[(21_000_000, 22_000_000)]):
            rc = sup.run_supervised_campaign(args2, cli=FloorCLI())
        self.assertEqual(rc, 0)
        self.assertEqual(sessions_run[0], 1)

        # Case 3: Repeated rc=1 failures abort after --max-consecutive-failures (C4 fix)
        fail_runs = [0]

        class FailCLI(FloorCLI):
            def __init__(self):
                self.bals = [500.0]

            def exec_file(self, name, script_path, idle_timeout_sec=900.0, stop_event=None):
                fail_runs[0] += 1
                return 1

        args3 = sup.parse_args([
            "--min-cus", "50.0", "--max-sessions", "10", "--max-consecutive-failures", "2",
            "--cooldown-sec", "0", "--no-upload",
        ])
        with mock.patch.object(sup, "query_uncovered_q_span", return_value=[(21_000_000, 22_000_000)]):
            rc3 = sup.run_supervised_campaign(args3, cli=FailCLI())
        self.assertEqual(rc3, 1)
        self.assertEqual(fail_runs[0], 2)

    def test_select_attach_target_and_attach_flow(self) -> None:
        raw = (
            "[?] gpu-g4-s-use5b0-abc | Hardware: G4 | Shape: Standard | Variant: GPU\n"
            "[other] m-s-t4 | Hardware: T4 | Shape: Standard | Variant: GPU\n"
        )
        self.assertEqual(
            sup.select_attach_target(raw, "cp3-g4", "G4"),
            ("?", "gpu-g4-s-use5b0-abc", True),
        )
        self.assertEqual(
            sup.select_attach_target(raw, "other", "G4"),
            ("other", "m-s-t4", False),
        )
        self.assertEqual(
            sup.select_attach_target(raw, "cp3-g4", "G4", attach_endpoint="gpu-g4-s-use5b0-abc"),
            ("?", "gpu-g4-s-use5b0-abc", True),
        )
        with self.assertRaises(RuntimeError):
            sup.select_attach_target("[colab] No active sessions found on server.\n", "cp3-g4", "G4")

        events = []

        class AttachCLI:
            def usage(self):
                return (3000.0, 12.35, 1)

            def sessions_raw(self):
                return "[?] gpu-g4-s-use5b0-abc | Hardware: G4 | Shape: Standard | Variant: GPU\n"

            def sessions(self):
                return [("?", "gpu-g4-s-use5b0-abc")]

            def adopt_assignment(self, endpoint, name):
                events.append(("adopt", endpoint, name))

            def new_session(self, name, gpu):
                raise AssertionError("new_session must NOT be called in --attach mode!")

            def upload(self, name, local_path, remote_path):
                events.append(("upload", name, remote_path))

            def exec_file(self, name, script_path, idle_timeout_sec=900.0, stop_event=None):
                events.append(("exec", name))
                return 0

            def stop(self, name):
                events.append(("stop", name))
                return True

        args = sup.parse_args(["--attach", "--no-stop-on-exit", "--no-upload"])
        with mock.patch.object(sup, "query_uncovered_q_span", return_value=[(21_000_000, 22_000_000)]):
            rc = sup.run_supervised_campaign(args, cli=AttachCLI())
        self.assertEqual(rc, 0)
        self.assertEqual(events[0], ("adopt", "gpu-g4-s-use5b0-abc", "cp3-g4"))
        self.assertIn(("exec", "cp3-g4"), events)
        self.assertFalse(any(ev[0] == "stop" for ev in events))


if __name__ == "__main__":
    unittest.main(verbosity=2)
