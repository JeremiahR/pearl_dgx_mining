#!/usr/bin/env python3
"""Hardened TCP-to-UDS bridge so all 4 DGX Sparks share spark-1's pearl-gateway.

Usage:
  pearl-gateway-bridge.py --unix /tmp/pearlgw-testnet.sock --listen 0.0.0.0:8338
"""
import argparse
import asyncio
import signal
import socket
import sys


def _enable_keepalive(writer: asyncio.StreamWriter) -> None:
    sock = writer.get_extra_info("socket")
    if sock is None:
        return
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        if hasattr(socket, "TCP_KEEPIDLE"):
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, 30)
        if hasattr(socket, "TCP_KEEPINTVL"):
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 10)
        if hasattr(socket, "TCP_KEEPCNT"):
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 3)
    except OSError:
        pass


async def pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        while True:
            data = await reader.read(65536)
            if not data:
                break
            writer.write(data)
            await writer.drain()
    except (ConnectionError, asyncio.CancelledError, OSError):
        pass
    finally:
        try:
            writer.close()
        except Exception:
            pass


async def handle_client(
    client_r: asyncio.StreamReader,
    client_w: asyncio.StreamWriter,
    unix_path: str,
    active_writers: set[asyncio.StreamWriter] | None = None,
    active_tasks: set[asyncio.Task] | None = None,
) -> None:
    task = asyncio.current_task()
    if active_tasks is not None and task is not None:
        active_tasks.add(task)
    if active_writers is not None:
        active_writers.add(client_w)
    _enable_keepalive(client_w)
    up_w: asyncio.StreamWriter | None = None
    t1: asyncio.Task | None = None
    t2: asyncio.Task | None = None
    try:
        try:
            up_r, up_w = await asyncio.wait_for(
                asyncio.open_unix_connection(unix_path, limit=16 * 1024 * 1024),
                timeout=5.0,
            )
        except Exception as exc:
            print(f"bridge: failed to connect to {unix_path}: {exc}", file=sys.stderr, flush=True)
            return
        if active_writers is not None and up_w is not None:
            active_writers.add(up_w)
        t1 = asyncio.create_task(pipe(client_r, up_w))
        t2 = asyncio.create_task(pipe(up_r, client_w))
        await asyncio.wait({t1, t2}, return_when=asyncio.FIRST_COMPLETED)
    except asyncio.CancelledError:
        pass
    finally:
        if active_writers is not None:
            active_writers.discard(client_w)
            if up_w is not None:
                active_writers.discard(up_w)
        if active_tasks is not None and task is not None:
            active_tasks.discard(task)
        for t in (t1, t2):
            if t is not None and not t.done():
                t.cancel()
        tasks_to_gather = [t for t in (t1, t2) if t is not None]
        if tasks_to_gather:
            await asyncio.gather(*tasks_to_gather, return_exceptions=True)
        for w in (client_w, up_w):
            if w is None:
                continue
            try:
                w.close()
                await asyncio.wait_for(w.wait_closed(), timeout=1.0)
            except Exception:
                try:
                    if w.transport is not None:
                        w.transport.abort()
                except Exception:
                    pass


async def run_bridge(
    unix_path: str,
    host: str,
    port: int,
    stop: asyncio.Event | None = None,
    ready_ev: asyncio.Event | None = None,
    bound_port_out: list[int] | None = None,
) -> None:
    active_writers: set[asyncio.StreamWriter] = set()
    active_tasks: set[asyncio.Task] = set()
    server = await asyncio.start_server(
        lambda r, w: handle_client(r, w, unix_path, active_writers, active_tasks),
        host,
        port,
        limit=16 * 1024 * 1024,
        reuse_address=True,
    )
    if bound_port_out is not None and server.sockets:
        bound_port_out.append(server.sockets[0].getsockname()[1])
    if ready_ev is not None:
        ready_ev.set()
    print(f"pearl-gateway-bridge: listening on {host}:{port} -> {unix_path}", flush=True)

    stop_ev = stop if stop is not None else asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_ev.set)
        except (NotImplementedError, RuntimeError):
            pass

    await stop_ev.wait()
    # Close/cancel all active client/upstream sockets so wait_closed() never hangs in Python 3.12+
    for w in list(active_writers):
        try:
            w.close()
            if w.transport is not None:
                w.transport.abort()
        except Exception:
            pass
    for t in list(active_tasks):
        if not t.done():
            t.cancel()
    if active_tasks:
        try:
            await asyncio.wait_for(
                asyncio.gather(*list(active_tasks), return_exceptions=True),
                timeout=2.0,
            )
        except asyncio.TimeoutError:
            pass
    server.close()
    try:
        await asyncio.wait_for(server.wait_closed(), timeout=2.0)
    except asyncio.TimeoutError:
        pass


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--unix", default="/tmp/pearlgw-testnet.sock")
    ap.add_argument("--listen", default="0.0.0.0:8338")
    args = ap.parse_args()
    host, port_s = args.listen.rsplit(":", 1)
    port = int(port_s)
    await run_bridge(args.unix, host, port)


if __name__ == "__main__":
    asyncio.run(main())
