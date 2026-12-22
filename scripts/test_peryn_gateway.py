#!/usr/bin/env python3
"""Unit tests for peryn-gateway.py persistence, notify parsing, and stale-job handling."""
import asyncio
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

MOD_PATH = Path(__file__).resolve().parent / "peryn-gateway.py"
SPEC = importlib.util.spec_from_file_location("peryn_gateway", MOD_PATH)
PG = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(PG)


class TestPerynGateway(unittest.TestCase):
    def test_persistent_share_counts_restore_and_save(self):
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "gw_stats.json"
            sp.write_text(
                json.dumps(
                    {
                        "wallet": "prl1abc",
                        "shares_submitted": 401,
                        "shares_accepted": 400,
                        "shares_rejected": 1,
                        "shares_stale": 2,
                        "last_share_ts": 1700000000,
                    }
                ),
                encoding="utf-8",
            )
            gw = PG.PerynGateway(
                pools=[("singapore.pool.peryn.ai", 3333), ("pool.peryn.ai", 3333)],
                wallet="prl1abc",
                worker="dgx4",
                password="x",
                unix_path=str(Path(td) / "gw.sock"),
                tcp_host="127.0.0.1",
                tcp_port=0,
                stats_path=str(sp),
            )
            self.assertEqual(gw.shares_accepted, 400)
            self.assertEqual(gw.shares_submitted, 401)
            self.assertEqual(gw.shares_rejected, 1)
            self.assertEqual(gw.shares_stale, 2)

            gw.shares_accepted += 1
            gw.active_pool = "singapore.pool.peryn.ai:3333"
            gw.write_stats()
            saved = json.loads(sp.read_text(encoding="utf-8"))
            self.assertEqual(saved["shares_accepted"], 401)
            self.assertTrue(saved["on_primary_pool"])

    def test_notify_v3_and_v4_parsing(self):
        with tempfile.TemporaryDirectory() as td:
            gw = PG.PerynGateway(
                pools=[("singapore.pool.peryn.ai", 3333)],
                wallet="prl1abc",
                worker="dgx4",
                password="x",
                unix_path=str(Path(td) / "gw.sock"),
                tcp_host="127.0.0.1",
                tcp_port=0,
                stats_path=str(Path(td) / "stats.json"),
            )
            hdr_hex = "ab" * 76
            tgt_hex = "00" * 28 + "00010000"
            anc_hex = "cd" * 108
            gw._on_notify(
                {
                    "job_id": "job_v4_1",
                    "header": hdr_hex,
                    "target": tgt_hex,
                    "height": 160500,
                    "cert_version": 4,
                    "diff": 1048576,
                    "ancestor_headers": [anc_hex, anc_hex],
                }
            )
            self.assertIsNotNone(gw.current_job)
            self.assertEqual(gw.current_job["cert_version"], 4)
            self.assertEqual(len(gw.current_job["ancestor_headers"]), 2)
            self.assertEqual(gw.current_job["height"], 160500)

    def test_stale_job_rejected_cleanly(self):
        with tempfile.TemporaryDirectory() as td:
            gw = PG.PerynGateway(
                pools=[("singapore.pool.peryn.ai", 3333)],
                wallet="prl1abc",
                worker="dgx4",
                password="x",
                unix_path=str(Path(td) / "gw.sock"),
                tcp_host="127.0.0.1",
                tcp_port=0,
                stats_path=str(Path(td) / "stats.json"),
            )
            ok, msg = asyncio.run(gw._submit_to_pool("unknown_header", "proof_b64"))
            self.assertFalse(ok)
            self.assertEqual(msg, "stale job")
            self.assertEqual(gw.shares_stale, 1)

    def test_submit_waits_briefly_for_reconnect(self):
        with tempfile.TemporaryDirectory() as td:
            gw = PG.PerynGateway(
                pools=[("singapore.pool.peryn.ai", 3333)],
                wallet="prl1abc",
                worker="dgx4",
                password="x",
                unix_path=str(Path(td) / "gw.sock"),
                tcp_host="127.0.0.1",
                tcp_port=0,
                stats_path=str(Path(td) / "stats.json"),
            )
            gw._on_notify(
                {
                    "job_id": "job1",
                    "header": "ab" * 76,
                    "target": "00" * 28 + "00010000",
                    "height": 100,
                    "cert_version": 3,
                    "diff": 1048576,
                }
            )
            hb = gw.current_job["incomplete_header_bytes"]
            # Disconnected -> times out cleanly after short reconnect_wait_s
            ok, msg = asyncio.run(gw._submit_to_pool(hb, "proof_b64", reconnect_wait_s=0.05))
            self.assertFalse(ok)
            self.assertEqual(msg, "pool disconnected")


if __name__ == "__main__":
    unittest.main()
