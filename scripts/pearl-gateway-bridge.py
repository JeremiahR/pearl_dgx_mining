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
) -> None:
    _enable_keepalive(client_w)
    up_w: asyncio.StreamWriter | None = None
    try:
        up_r, up_w = await asyncio.wait_for(
            asyncio.open_unix_connection(unix_path, limit=16 * 1024 * 1024),
            timeout=5.0,
        )
    except Exception as exc:
        print(f"bridge: failed to connect to {unix_path}: {exc}", file=sys.stderr, flush=True)
        try:
            client_w.close()
            await client_w.wait_closed()
        except Exception:
            pass
        return
    t1 = asyncio.create_task(pipe(client_r, up_w))
    t2 = asyncio.create_task(pipe(up_r, client_w))
    try:
        await asyncio.wait({t1, t2}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for t in (t1, t2):
            if not t.done():
                t.cancel()
        await asyncio.gather(t1, t2, return_exceptions=True)
        for w in (client_w, up_w):
            try:
                w.close()
                await w.wait_closed()
            except Exception:
                pass


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--unix", default="/tmp/pearlgw-testnet.sock")
    ap.add_argument("--listen", default="0.0.0.0:8338")
    args = ap.parse_args()
    host, port_s = args.listen.rsplit(":", 1)
    port = int(port_s)

    server = await asyncio.start_server(
        lambda r, w: handle_client(r, w, args.unix),
        host,
        port,
        limit=16 * 1024 * 1024,
        reuse_address=True,
    )
    print(f"pearl-gateway-bridge: listening on {host}:{port} -> {args.unix}", flush=True)

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)
    async with server:
        await stop.wait()


if __name__ == "__main__":
    asyncio.run(main())
