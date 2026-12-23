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

BRIDGE_PATH = Path(__file__).resolve().parent / "pearl-gateway-bridge.py"
BRIDGE_SPEC = importlib.util.spec_from_file_location("pearl_gateway_bridge", BRIDGE_PATH)
BRIDGE = importlib.util.module_from_spec(BRIDGE_SPEC)
assert BRIDGE_SPEC and BRIDGE_SPEC.loader
BRIDGE_SPEC.loader.exec_module(BRIDGE)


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

    def test_conn_epoch_rejects_pool_a_job_after_failover_to_pool_b(self):
        class FakeWriter:
            def __init__(self):
                self.written = []
                self.closed = False

            def is_closing(self):
                return self.closed

            def write(self, data: bytes):
                self.written.append(data)

            async def drain(self):
                pass

            def close(self):
                self.closed = True

        async def scenario():
            with tempfile.TemporaryDirectory() as td:
                gw = PG.PerynGateway(
                    pools=[("pool-a.example", 3333), ("pool-b.example", 3333)],
                    wallet="prl1abc",
                    worker="dgx4",
                    password="x",
                    unix_path=str(Path(td) / "gw.sock"),
                    tcp_host="127.0.0.1",
                    tcp_port=0,
                    stats_path=str(Path(td) / "stats.json"),
                )
                # Connected on epoch 1 (Pool A) and receive job_A
                gw.conn_epoch = 1
                gw._on_notify(
                    {
                        "job_id": "job_pool_A",
                        "header": "ab" * 76,
                        "target": "00" * 28 + "00010000",
                        "height": 160500,
                        "cert_version": 3,
                        "diff": 1048576,
                    }
                )
                hb = gw.current_job["incomplete_header_bytes"]
                self.assertEqual(gw.jobs_by_header[hb]["conn_epoch"], 1)

                # Simulate transient disconnect while share is submitted and buffered
                gw.connected = False
                gw._connected_ev.clear()
                gw._pool_writer = None
                pool_b_writer = FakeWriter()

                async def simulate_failover():
                    await asyncio.sleep(0.03)
                    gw.conn_epoch = 2
                    gw._pool_writer = pool_b_writer
                    gw.connected = True
                    gw._connected_ev.set()

                failover_task = asyncio.create_task(simulate_failover())
                ok, msg = await gw._submit_to_pool(hb, "proof_b64", reconnect_wait_s=1.0)
                await failover_task

                self.assertFalse(ok)
                self.assertEqual(msg, "stale_epoch")
                self.assertEqual(gw.shares_stale, 1)
                self.assertEqual(gw.shares_submitted, 0)
                # Pool A's job_id must NEVER be written to Pool B
                self.assertEqual(pool_b_writer.written, [])

        asyncio.run(scenario())

    def test_three_consecutive_submit_errors_abort_pool_transport(self):
        class FakeTransport:
            def __init__(self):
                self.aborted = False

            def abort(self):
                self.aborted = True

        class FailingWriter:
            def __init__(self):
                self.transport = FakeTransport()
                self.closed = False

            def is_closing(self):
                return self.closed

            def write(self, _data: bytes):
                raise TimeoutError("blackholed socket")

            async def drain(self):
                pass

            def close(self):
                self.closed = True

        async def scenario():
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
                gw.conn_epoch = 1
                gw.connected = True
                gw._connected_ev.set()
                fw = FailingWriter()
                gw._pool_writer = fw
                gw._on_notify(
                    {
                        "job_id": "job1",
                        "header": "cd" * 76,
                        "target": "00" * 28 + "00010000",
                        "height": 100,
                        "cert_version": 3,
                        "diff": 1048576,
                    }
                )
                hb = gw.current_job["incomplete_header_bytes"]
                for i in range(3):
                    ok, msg = await gw._submit_to_pool(hb, "proof_b64")
                    self.assertFalse(ok)
                    self.assertIn("submit error", msg)
                    if i < 2:
                        self.assertFalse(fw.transport.aborted)
                self.assertTrue(fw.transport.aborted)

        asyncio.run(scenario())

    def test_clean_shutdown_with_persistent_miner_socket(self):
        async def scenario():
            with tempfile.TemporaryDirectory() as td:
                gw = PG.PerynGateway(
                    pools=[("127.0.0.1", 1)],
                    wallet="prl1abc",
                    worker="dgx4",
                    password="x",
                    unix_path=str(Path(td) / "gw.sock"),
                    tcp_host="127.0.0.1",
                    tcp_port=0,
                    stats_path=str(Path(td) / "stats.json"),
                )
                # Stub _pool_loop so no external connection attempt occurs during test
                async def idle_pool_loop():
                    await gw._stop.wait()

                gw._pool_loop = idle_pool_loop
                run_task = asyncio.create_task(gw.run())
                await asyncio.wait_for(gw._ready_ev.wait(), timeout=2.0)

                port = gw._tcp_srv.sockets[0].getsockname()[1]
                # Open a persistent idle miner TCP connection (like dsgb10_rank)
                r, w = await asyncio.open_connection("127.0.0.1", port)
                try:
                    # Wait briefly until handler registers client
                    await asyncio.sleep(0.05)
                    self.assertGreaterEqual(len(gw._client_writers), 1)
                    # Trigger stop (equivalent to SIGTERM) -> must shut down cleanly without hanging!
                    gw._stop.set()
                    await asyncio.wait_for(run_task, timeout=2.0)
                    # Client should see EOF promptly
                    data = await asyncio.wait_for(r.read(64), timeout=1.0)
                    self.assertEqual(data, b"")
                finally:
                    w.close()

        asyncio.run(scenario())

    def test_bridge_clean_shutdown_with_persistent_client(self):
        async def scenario():
            with tempfile.TemporaryDirectory() as td:
                uds_path = str(Path(td) / "upstream.sock")
                upstream_writers = []

                async def handle_up(r, w):
                    upstream_writers.append(w)
                    try:
                        await r.read(1024)
                    except Exception:
                        pass

                up_srv = await asyncio.start_unix_server(handle_up, path=uds_path)
                stop_ev = asyncio.Event()
                ready_ev = asyncio.Event()
                ports: list[int] = []
                bridge_task = asyncio.create_task(
                    BRIDGE.run_bridge(
                        uds_path,
                        "127.0.0.1",
                        0,
                        stop=stop_ev,
                        ready_ev=ready_ev,
                        bound_port_out=ports,
                    )
                )
                await asyncio.wait_for(ready_ev.wait(), timeout=2.0)
                r, w = await asyncio.open_connection("127.0.0.1", ports[0])
                try:
                    await asyncio.sleep(0.05)
                    stop_ev.set()
                    await asyncio.wait_for(bridge_task, timeout=2.0)
                    data = await asyncio.wait_for(r.read(64), timeout=1.0)
                    self.assertEqual(data, b"")
                finally:
                    w.close()
                    for uw in upstream_writers:
                        uw.close()
                    up_srv.close()
                    try:
                        await asyncio.wait_for(up_srv.wait_closed(), timeout=1.0)
                    except asyncio.TimeoutError:
                        pass

        asyncio.run(scenario())


if __name__ == "__main__":
    unittest.main()
