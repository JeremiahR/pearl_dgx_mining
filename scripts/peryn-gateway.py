#!/usr/bin/env python3
"""Lightweight, zero-dependency Peryn Stratum -> Pearl Miner JSON-RPC 2.0 gateway.

Connects to Peryn's object-dialect Stratum pool (e.g. singapore.pool.peryn.ai:3333)
with automatic failover, serves getMiningInfo & submitPlainProof on BOTH a local
Unix domain socket (for rank 0) and TCP (for ranks 1-3), and tracks real pool-accepted
shares in ~/dsgb10/service/run/pearl_gateway_stats.json for sparkDash.

Supports BOTH Pearl V3 (cert_version=3, INT7) today AND Pearl V4 (cert_version=4, FP8)
automatically the instant Peryn activates FP8!
"""

import argparse
import asyncio
import base64
import json
import os
import signal
import sys
import time
from collections import OrderedDict
from pathlib import Path


class PerynGateway:
    def __init__(
        self,
        pools: list[tuple[str, int]],
        wallet: str,
        worker: str,
        password: str,
        unix_path: str,
        tcp_host: str,
        tcp_port: int,
        stats_path: str,
    ):
        self.pools = pools
        self.wallet = wallet
        self.worker = worker
        self.password = password
        self.unix_path = unix_path
        self.tcp_host = tcp_host
        self.tcp_port = tcp_port
        self.stats_path = stats_path

        self.start_ts = time.time()
        self.connected = False
        self.active_pool = ""
        self.current_job: dict | None = None
        self._cached_job_result_json: str = ""
        # Keep recent jobs keyed by header_b64 -> job dict so in-flight proofs resolve cleanly
        self.jobs_by_header: OrderedDict[str, dict] = OrderedDict()

        self.shares_submitted = 0
        self.shares_accepted = 0
        self.shares_rejected = 0
        self.shares_stale = 0
        self.last_share_ts = 0.0
        self.last_error = ""
        self.failovers = 0
        self.consecutive_submit_errors = 0
        self._load_persisted_counts()

        self._pool_writer: asyncio.StreamWriter | None = None
        self.conn_epoch: int = 0
        self._rpc_id = 10
        self._pending_submits: dict[int, asyncio.Future] = {}
        self._connected_ev = asyncio.Event()
        self._stop = asyncio.Event()
        self._ready_ev = asyncio.Event()
        self._client_writers: set[asyncio.StreamWriter] = set()
        self._client_tasks: set[asyncio.Task] = set()
        self._unix_srv: asyncio.AbstractServer | None = None
        self._tcp_srv: asyncio.AbstractServer | None = None

    def _load_persisted_counts(self) -> None:
        if not self.stats_path:
            return
        try:
            p = Path(self.stats_path)
            if not p.exists():
                return
            prev = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(prev, dict) and prev.get("wallet") == self.wallet:
                self.shares_submitted = int(prev.get("shares_submitted", 0) or 0)
                self.shares_accepted = int(prev.get("shares_accepted", 0) or 0)
                self.shares_rejected = int(prev.get("shares_rejected", 0) or 0)
                self.shares_stale = int(prev.get("shares_stale", 0) or 0)
                self.last_share_ts = float(prev.get("last_share_ts", 0) or 0)
        except Exception:
            pass

    def write_stats(self) -> None:
        if not self.stats_path:
            return
        try:
            p = Path(self.stats_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            job = self.current_job or {}
            data = {
                "ts": int(time.time()),
                "uptime_s": round(time.time() - self.start_ts, 1),
                "connected": self.connected,
                "pool": self.active_pool,
                "wallet": self.wallet,
                "worker": self.worker,
                "job_id": job.get("job_id", ""),
                "height": job.get("height", 0),
                "cert_version": job.get("cert_version", 0),
                "share_diff": job.get("diff", 0),
                "shares_submitted": self.shares_submitted,
                "shares_accepted": self.shares_accepted,
                "shares_rejected": self.shares_rejected,
                "shares_stale": self.shares_stale,
                "last_share_ts": int(self.last_share_ts),
                "last_error": self.last_error,
                "failovers": self.failovers,
                "job_age_s": round(time.time() - float(job.get("received_ts", 0)), 1) if job.get("received_ts") else None,
                "on_primary_pool": self.active_pool == f"{self.pools[0][0]}:{self.pools[0][1]}" if self.pools else True,
            }
            tmp = str(p) + ".tmp"
            with open(tmp, "w") as f:
                json.dump(data, f)
                f.write("\n")
            os.replace(tmp, p)
        except Exception:
            pass

    async def _stats_loop(self) -> None:
        while not self._stop.is_set():
            self.write_stats()
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=2.0)
            except asyncio.TimeoutError:
                pass

    async def _send_pool(self, obj: dict) -> None:
        w = self._pool_writer
        if w is None or w.is_closing():
            raise ConnectionError("pool socket closed")
        w.write((json.dumps(obj, separators=(",", ":")) + "\n").encode())
        await w.drain()

    def _on_notify(self, params: dict) -> None:
        header_hex = params.get("header")
        target_hex = params.get("target")
        job_id = params.get("job_id")
        cert_version = int(params.get("cert_version", 3))
        if not header_hex or not target_hex or not job_id:
            return
        header_bytes = bytes.fromhex(header_hex)
        if len(header_bytes) != 76:
            return
        header_b64 = base64.b64encode(header_bytes).decode("ascii")
        target_int = int(target_hex, 16)
        anc_b64 = []
        for anc in params.get("ancestor_headers") or []:
            if isinstance(anc, str):
                # Accept hex (216 chars) or base64
                if len(anc) == 216:
                    anc_b64.append(base64.b64encode(bytes.fromhex(anc)).decode("ascii"))
                else:
                    anc_b64.append(anc)

        job = {
            "job_id": str(job_id),
            "incomplete_header_bytes": header_b64,
            "target": target_int,
            "cert_version": cert_version,
            "height": int(params.get("height", 0)),
            "diff": float(params.get("diff", 0)),
            "ancestor_headers": anc_b64,
            "received_ts": time.time(),
            "conn_epoch": self.conn_epoch,
        }
        self.current_job = job
        res_obj = {
            "incomplete_header_bytes": job["incomplete_header_bytes"],
            "target": job["target"],
            "cert_version": job["cert_version"],
        }
        if job["ancestor_headers"]:
            res_obj["ancestor_headers"] = job["ancestor_headers"]
        self._cached_job_result_json = json.dumps(res_obj, separators=(",", ":"))
        self.jobs_by_header[header_b64] = job
        while len(self.jobs_by_header) > 16:
            self.jobs_by_header.popitem(last=False)

    @staticmethod
    def _configure_keepalive(writer: asyncio.StreamWriter) -> None:
        sock = writer.get_extra_info("socket")
        if sock is None:
            return
        import socket as _sock
        try:
            sock.setsockopt(_sock.SOL_SOCKET, _sock.SO_KEEPALIVE, 1)
            if hasattr(_sock, "TCP_KEEPIDLE"):
                sock.setsockopt(_sock.IPPROTO_TCP, _sock.TCP_KEEPIDLE, 30)
            if hasattr(_sock, "TCP_KEEPINTVL"):
                sock.setsockopt(_sock.IPPROTO_TCP, _sock.TCP_KEEPINTVL, 10)
            if hasattr(_sock, "TCP_KEEPCNT"):
                sock.setsockopt(_sock.IPPROTO_TCP, _sock.TCP_KEEPCNT, 3)
        except OSError:
            pass

    async def _probe_tcp(self, host: str, port: int, timeout: float = 2.5) -> bool:
        try:
            _, w = await asyncio.wait_for(asyncio.open_connection(host, port), timeout=timeout)
            w.close()
            await w.wait_closed()
            return True
        except Exception:
            return False

    async def _pool_loop(self) -> None:
        pool_idx = 0
        backoff = 1.0
        while not self._stop.is_set():
            host, port = self.pools[pool_idx % len(self.pools)]
            self.active_pool = f"{host}:{port}"
            connected_at = 0.0
            last_failback_probe = 0.0
            try:
                print(f"peryn-gateway: connecting to {host}:{port}...", flush=True)
                reader, writer = await asyncio.wait_for(
                    asyncio.open_connection(host, port), timeout=10.0
                )
                self._configure_keepalive(writer)
                self._pool_writer = writer
                self.conn_epoch += 1

                # Subscribe & authorize
                await self._send_pool(
                    {"jsonrpc": "2.0", "id": 1, "method": "mining.subscribe", "params": ["fp8dgx4/1.0"]}
                )
                user = f"{self.wallet}.{self.worker}" if self.worker else self.wallet
                await self._send_pool(
                    {"jsonrpc": "2.0", "id": 2, "method": "mining.authorize", "params": [user, self.password]}
                )

                self.connected = True
                self._connected_ev.set()
                self.last_error = ""
                self.consecutive_submit_errors = 0
                backoff = 1.0
                connected_at = time.time()
                last_failback_probe = connected_at
                self.write_stats()
                print(f"peryn-gateway: connected to {host}:{port} as {user}", flush=True)

                while not self._stop.is_set():
                    # Pearl target block time is 194s (3m14s), and during LLM inference
                    # idle mining is paused so no shares are sent; use a 420s read timeout
                    # (>2x block time) while TCP keepalive (30s + 3x10s = 60s) detects dead sockets.
                    line = await asyncio.wait_for(reader.readline(), timeout=420.0)
                    if not line:
                        raise ConnectionError("EOF from pool")
                    try:
                        msg = json.loads(line.decode("utf-8", errors="replace"))
                    except json.JSONDecodeError:
                        continue

                    method = msg.get("method")
                    msg_id = msg.get("id")
                    if method == "mining.notify":
                        p = msg.get("params")
                        if isinstance(p, dict):
                            self._on_notify(p)
                            j = self.current_job
                            if j:
                                print(
                                    f"peryn-gateway: job={j['job_id']} height={j['height']} "
                                    f"cv={j['cert_version']} diff={j['diff']:.0f}",
                                    flush=True,
                                )
                    elif msg_id is not None:
                        if msg_id == 2:
                            if msg.get("result") is not True:
                                raise RuntimeError(f"authorize failed: {msg}")
                        elif msg_id in self._pending_submits:
                            fut = self._pending_submits.pop(msg_id)
                            if not fut.done():
                                fut.set_result(msg)

                    # Self-heal: if stuck on a backup pool >15m, probe primary (lowest-latency Singapore) and fail back
                    now = time.time()
                    if (
                        pool_idx % len(self.pools) != 0
                        and len(self.pools) > 1
                        and (now - last_failback_probe) >= 900.0
                    ):
                        last_failback_probe = now
                        p_host, p_port = self.pools[0]
                        if await self._probe_tcp(p_host, p_port):
                            print(
                                f"peryn-gateway: primary pool {p_host}:{p_port} healthy again -> failing back",
                                flush=True,
                            )
                            pool_idx = len(self.pools) - 1  # incremented to 0 in except/finally path
                            raise ConnectionResetError("failback to primary pool")

            except Exception as e:
                self.connected = False
                self._connected_ev.clear()
                err_text = f"{type(e).__name__}: {e}" if str(e) else type(e).__name__
                if "failback to primary" not in err_text:
                    self.last_error = err_text
                    self.failovers += 1
                    print(f"peryn-gateway: pool {host}:{port} error: {err_text}", file=sys.stderr, flush=True)
                self.write_stats()
                for fut in self._pending_submits.values():
                    if not fut.done():
                        fut.set_result({"result": None, "error": {"code": -1, "message": "pool disconnected"}})
                self._pending_submits.clear()
                if self._pool_writer is not None:
                    try:
                        self._pool_writer.close()
                        await asyncio.wait_for(self._pool_writer.wait_closed(), timeout=2.0)
                    except Exception:
                        try:
                            if self._pool_writer.transport is not None:
                                self._pool_writer.transport.abort()
                        except Exception:
                            pass
                    self._pool_writer = None
                pool_idx += 1
                wait_s = 0.5 if "failback to primary" in str(e) else backoff
                try:
                    await asyncio.wait_for(self._stop.wait(), timeout=wait_s)
                except asyncio.TimeoutError:
                    pass
                if "failback to primary" not in str(e):
                    backoff = min(backoff * 1.5, 15.0)

    async def _submit_to_pool(
        self, header_b64: str, plain_proof_b64: str, reconnect_wait_s: float = 4.0
    ) -> tuple[bool, str]:
        job = self.jobs_by_header.get(header_b64)
        if job is None:
            self.shares_stale += 1
            return False, "stale job"
        if (not self.connected or self._pool_writer is None) and reconnect_wait_s > 0.0:
            # Buffer valid share briefly across transient pool EOF failover/reconnect
            try:
                await asyncio.wait_for(self._connected_ev.wait(), timeout=reconnect_wait_s)
            except asyncio.TimeoutError:
                pass
        if not self.connected or self._pool_writer is None:
            return False, "pool disconnected"
        if job.get("conn_epoch") != self.conn_epoch:
            self.shares_stale += 1
            self.write_stats()
            return False, "stale_epoch"
        cur = self.current_job
        if cur is not None and job.get("height", 0) and cur.get("height", 0) > job.get("height", 0):
            self.shares_stale += 1
            self.write_stats()
            return False, "stale job (new block during reconnect)"

        self._rpc_id += 1
        rid = self._rpc_id
        loop = asyncio.get_running_loop()
        fut: asyncio.Future = loop.create_future()
        self._pending_submits[rid] = fut
        self.shares_submitted += 1
        try:
            await self._send_pool(
                {
                    "jsonrpc": "2.0",
                    "id": rid,
                    "method": "mining.submit",
                    "params": {
                        "job_id": job["job_id"],
                        "plain_proof": plain_proof_b64,
                    },
                }
            )
            resp = await asyncio.wait_for(fut, timeout=15.0)
        except Exception as e:
            self._pending_submits.pop(rid, None)
            self.shares_rejected += 1
            self.consecutive_submit_errors += 1
            self.write_stats()
            if self.consecutive_submit_errors >= 3 and self._pool_writer is not None:
                print(
                    "peryn-gateway: 3 consecutive submit timeouts/errors -> aborting pool transport",
                    file=sys.stderr,
                    flush=True,
                )
                try:
                    if self._pool_writer.transport is not None:
                        self._pool_writer.transport.abort()
                    else:
                        self._pool_writer.close()
                except Exception:
                    try:
                        self._pool_writer.close()
                    except Exception:
                        pass
            return False, f"submit error: {e}"

        if resp.get("result") is True:
            self.shares_accepted += 1
            self.consecutive_submit_errors = 0
            self.last_share_ts = time.time()
            self.write_stats()
            print(
                f"peryn-gateway: SHARE ACCEPTED by Peryn! job={job['job_id']} "
                f"diff={job['diff']:.0f} total_accepted={self.shares_accepted}",
                flush=True,
            )
            return True, "accepted"

        err = resp.get("error")
        msg = err.get("message", str(err)) if isinstance(err, dict) else str(resp)
        if "stale" in msg.lower():
            self.shares_stale += 1
        else:
            self.shares_rejected += 1
            print(f"peryn-gateway: share rejected by Peryn: {msg}", file=sys.stderr, flush=True)
        self.write_stats()
        return False, msg

    async def _handle_miner(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        if task is not None:
            self._client_tasks.add(task)
        self._client_writers.add(writer)
        try:
            while not self._stop.is_set():
                line = await reader.readline()
                if not line:
                    break
                try:
                    req = json.loads(line.decode("utf-8", errors="replace"))
                except json.JSONDecodeError:
                    continue
                rid = req.get("id", 1)
                method = req.get("method", "")
                params = req.get("params") or {}

                if method == "getMiningInfo":
                    if not self.connected or self.current_job is None:
                        resp = {
                            "jsonrpc": "2.0",
                            "id": rid,
                            "error": {"code": -32001, "message": "mining_paused: waiting for Peryn job"},
                        }
                    else:
                        writer.write(
                            (f'{{"jsonrpc":"2.0","id":{json.dumps(rid)},"result":{self._cached_job_result_json}}}\n').encode()
                        )
                        await writer.drain()
                        continue
                elif method == "submitPlainProof":
                    pp = params.get("plain_proof", "")
                    mj = params.get("mining_job") or {}
                    hb = mj.get("incomplete_header_bytes", "")
                    ok, msg = await self._submit_to_pool(hb, pp)
                    if ok:
                        resp = {"jsonrpc": "2.0", "id": rid, "result": msg}
                    else:
                        resp = {"jsonrpc": "2.0", "id": rid, "error": {"code": -32000, "message": msg}}
                else:
                    resp = {
                        "jsonrpc": "2.0",
                        "id": rid,
                        "error": {"code": -32601, "message": f"Method {method} not found"},
                    }

                writer.write((json.dumps(resp, separators=(",", ":")) + "\n").encode())
                await writer.drain()
        except (Exception, asyncio.CancelledError):
            pass
        finally:
            self._client_writers.discard(writer)
            if task is not None:
                self._client_tasks.discard(task)
            try:
                writer.close()
                await asyncio.wait_for(writer.wait_closed(), timeout=1.0)
            except Exception:
                try:
                    if writer.transport is not None:
                        writer.transport.abort()
                except Exception:
                    pass

    async def run(self) -> None:
        if self.unix_path:
            try:
                os.unlink(self.unix_path)
            except FileNotFoundError:
                pass
        unix_srv = await asyncio.start_unix_server(self._handle_miner, path=self.unix_path, limit=16 * 1024 * 1024)
        os.chmod(self.unix_path, 0o660)
        tcp_srv = await asyncio.start_server(
            self._handle_miner, host=self.tcp_host, port=self.tcp_port, limit=16 * 1024 * 1024
        )
        self._unix_srv = unix_srv
        self._tcp_srv = tcp_srv
        self._ready_ev.set()
        print(
            f"peryn-gateway: listening on unix://{self.unix_path} and tcp://{self.tcp_host}:{self.tcp_port}",
            flush=True,
        )

        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, self._stop.set)
            except (NotImplementedError, RuntimeError):
                pass

        pool_task = asyncio.create_task(self._pool_loop())
        stats_task = asyncio.create_task(self._stats_loop())
        await self._stop.wait()
        pool_task.cancel()
        stats_task.cancel()
        if self._pool_writer is not None:
            try:
                if self._pool_writer.transport is not None:
                    self._pool_writer.transport.abort()
                else:
                    self._pool_writer.close()
            except Exception:
                pass
        # Actively close/cancel persistent miner client sockets so Python 3.12+ wait_closed() never hangs
        for w in list(self._client_writers):
            try:
                w.close()
                if w.transport is not None:
                    w.transport.abort()
            except Exception:
                pass
        for t in list(self._client_tasks):
            if not t.done():
                t.cancel()
        if self._client_tasks:
            try:
                await asyncio.wait_for(
                    asyncio.gather(*list(self._client_tasks), return_exceptions=True),
                    timeout=2.0,
                )
            except asyncio.TimeoutError:
                pass
        unix_srv.close()
        tcp_srv.close()
        await asyncio.gather(
            asyncio.wait_for(unix_srv.wait_closed(), timeout=2.0),
            asyncio.wait_for(tcp_srv.wait_closed(), timeout=2.0),
            return_exceptions=True,
        )
        await asyncio.gather(pool_task, stats_task, return_exceptions=True)


def parse_pools(url_list: str) -> list[tuple[str, int]]:
    out = []
    for raw in url_list.split(","):
        s = raw.strip()
        if not s:
            continue
        for prefix in ("stratum+tcp://", "stratum+ssl://", "tcp://"):
            if s.startswith(prefix):
                s = s[len(prefix):]
        if ":" in s:
            h, p = s.rsplit(":", 1)
            out.append((h, int(p)))
        else:
            out.append((s, 3333))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Peryn Stratum -> Pearl Miner Gateway")
    ap.add_argument(
        "--pools",
        default=os.getenv(
            "POOL_STRATUM_URL",
            "stratum+tcp://singapore.pool.peryn.ai:3333,stratum+tcp://pool.peryn.ai:3333,stratum+tcp://sao-paulo.pool.peryn.ai:3333",
        ),
    )
    ap.add_argument("--wallet", default=os.getenv("PEARL_MINING_ADDRESS", os.getenv("POOL_ADDRESS", "")))
    ap.add_argument("--worker", default=os.getenv("POOL_WORKER", "dgx4"))
    ap.add_argument("--password", default=os.getenv("POOL_PASSWORD", "x"))
    ap.add_argument("--unix", default=os.getenv("MINER_RPC_SOCKET_PATH", "/tmp/pearlgw-mainnet.sock"))
    ap.add_argument("--tcp-host", default="0.0.0.0")
    ap.add_argument("--tcp-port", type=int, default=int(os.getenv("PEARL_GATEWAY_BRIDGE_PORT", "8337")))
    ap.add_argument(
        "--stats",
        default=os.path.expanduser("~/dsgb10/service/run/pearl_gateway_stats.json"),
    )
    args = ap.parse_args()
    if not args.wallet:
        print("ERROR: --wallet / PEARL_MINING_ADDRESS is required", file=sys.stderr)
        sys.exit(1)

    pools = parse_pools(args.pools)
    # Append automatic Peryn regional fallbacks if user only specified one Peryn endpoint
    if len(pools) == 1 and "pool.peryn.ai" in pools[0][0]:
        for fb in (("pool.peryn.ai", 3333), ("sao-paulo.pool.peryn.ai", 3333), ("tokyo.pool.peryn.ai", 3333)):
            if fb not in pools:
                pools.append(fb)

    gw = PerynGateway(
        pools=pools,
        wallet=args.wallet,
        worker=args.worker,
        password=args.password,
        unix_path=args.unix,
        tcp_host=args.tcp_host,
        tcp_port=args.tcp_port,
        stats_path=args.stats,
    )
    asyncio.run(gw.run())


if __name__ == "__main__":
    main()
