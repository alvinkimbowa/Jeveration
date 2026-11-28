"""Collective operations through one hub machine over plain TCP, for networks where not every machine can open a
connection to every other (gloo needs a full mesh).

The hub holds one socket per other rank. Each leaf either dials the hub (LEAF_CONNECT=host:port) or waits for the hub
to dial it (LEAF_LISTEN=port); the hub listens on HUB_LISTEN=port and dials HUB_DIAL=rank@host:port,... . Every
operation is collective: all ranks call the same operations in the same order.

all_reduce streams the buffer in chunks: the leaves send while the hub sums the chunks that have arrived and sends each
summed chunk straight back, so every link carries the buffer once in each direction, at the same time.
"""
import os
import pickle
import queue
import socket
import struct
import threading
import time

import torch

CHUNK = 1 << 23            # float32 elements per chunk (32 MiB)


def _tune(s):
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 1 << 22)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 22)
    return s


def _send(s, data):
    s.sendall(memoryview(data).cast("B"))


def _recv_into(s, buf):
    view = memoryview(buf).cast("B")
    while view.nbytes:
        n = s.recv_into(view)
        if n == 0:
            raise ConnectionError("peer closed the connection")
        view = view[n:]


def _send_obj(s, obj):
    data = pickle.dumps(obj)
    _send(s, struct.pack("!Q", len(data)) + data)


def _recv_obj(s):
    head = bytearray(8)
    _recv_into(s, head)
    body = bytearray(struct.unpack("!Q", head)[0])
    _recv_into(s, body)
    return pickle.loads(bytes(body))


def _listen(port):
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", port))
    srv.listen()
    return srv


def _dial(host, port, timeout_s=600):
    t0 = time.time()
    while True:
        try:
            return _tune(socket.create_connection((host, port), timeout=10))
        except OSError:
            if time.time() - t0 > timeout_s:
                raise
            time.sleep(2)


def _bytes(t):
    return t.numpy().view("uint8") if t.dtype != torch.bfloat16 else t.view(torch.int16).numpy().view("uint8")


class HubComm:
    def __init__(self, rank, world, hub_rank):
        self.rank, self.world, self.hub = rank, world, hub_rank
        self.peers = {}
        if rank == hub_rank:
            dial = [x for x in os.environ.get("HUB_DIAL", "").split(",") if x]
            for item in dial:
                r, addr = item.split("@")
                host, port = addr.rsplit(":", 1)
                s = _dial(host, int(port))
                _send_obj(s, rank)
                assert _recv_obj(s) == int(r), f"dialled {addr} expecting rank {r}"
                self.peers[int(r)] = s
            if len(self.peers) < world - 1:
                srv = _listen(int(os.environ["HUB_LISTEN"]))
                while len(self.peers) < world - 1:
                    s, _ = srv.accept()
                    _tune(s)
                    self.peers[_recv_obj(s)] = s
                srv.close()
        elif "LEAF_LISTEN" in os.environ:
            srv = _listen(int(os.environ["LEAF_LISTEN"]))
            s, _ = srv.accept()
            srv.close()
            _tune(s)
            assert _recv_obj(s) == hub_rank
            _send_obj(s, rank)
            self.peers[hub_rank] = s
        else:
            host, port = os.environ["LEAF_CONNECT"].rsplit(":", 1)
            s = _dial(host, int(port))
            _send_obj(s, rank)
            self.peers[hub_rank] = s
        for s in self.peers.values():
            s.settimeout(None)
        self._scratch = {}
        print(f"[rank {rank}] hub links up: {sorted(self.peers)}", flush=True)

    def all_reduce(self, t):
        """sum of a contiguous float32 CPU tensor over all ranks, in place"""
        assert t.dtype == torch.float32 and t.device.type == "cpu" and t.is_contiguous()
        n = t.numel()
        chunks = [(i, min(i + CHUNK, n)) for i in range(0, n, CHUNK)]
        if self.rank != self.hub:
            s = self.peers[self.hub]
            err = []

            def sender():
                try:
                    for a, b in chunks:
                        _send(s, _bytes(t[a:b]))
                except Exception as e:      # noqa: BLE001
                    err.append(e)

            th = threading.Thread(target=sender, daemon=True)
            th.start()
            for a, b in chunks:
                _recv_into(s, _bytes(t[a:b]))
            th.join()
            if err:
                raise err[0]
            return t
        leaves = sorted(self.peers)
        bufs = {r: self._scratch.setdefault((r, n), torch.empty(n, dtype=torch.float32)) for r in leaves}
        arrived = {r: queue.Queue() for r in leaves}
        to_send = {r: queue.Queue() for r in leaves}
        err = []

        def receiver(r):
            try:
                for k, (a, b) in enumerate(chunks):
                    _recv_into(self.peers[r], _bytes(bufs[r][a:b]))
                    arrived[r].put(k)
            except Exception as e:          # noqa: BLE001
                err.append(e)
                arrived[r].put(None)

        def sender(r):
            try:
                while (k := to_send[r].get()) is not None:
                    a, b = chunks[k]
                    _send(self.peers[r], _bytes(t[a:b]))
            except Exception as e:          # noqa: BLE001
                err.append(e)

        threads = [threading.Thread(target=f, args=(r,), daemon=True) for r in leaves for f in (receiver, sender)]
        for th in threads:
            th.start()
        for k, (a, b) in enumerate(chunks):
            for r in leaves:
                if arrived[r].get() is None:
                    raise err[0]
                t[a:b].add_(bufs[r][a:b])
            for r in leaves:
                to_send[r].put(k)
        for r in leaves:
            to_send[r].put(None)
        for th in threads:
            th.join()
        if err:
            raise err[0]
        return t

    def broadcast(self, t, src=0):
        """rank src's contiguous CPU tensor into every rank's t, in place"""
        raw = _bytes(t)
        if self.rank == self.hub:
            if src != self.hub:
                _recv_into(self.peers[src], raw)
            for r, s in self.peers.items():
                if r != src:
                    _send(s, raw)
        elif self.rank == src:
            _send(self.peers[self.hub], raw)
        else:
            _recv_into(self.peers[self.hub], raw)
        return t

    def gather(self, obj):
        """every rank's object -> the list of all, by rank, on every rank"""
        if self.rank == self.hub:
            out = [None] * self.world
            out[self.rank] = obj
            for r, s in self.peers.items():
                out[r] = _recv_obj(s)
            for s in self.peers.values():
                _send_obj(s, out)
            return out
        s = self.peers[self.hub]
        _send_obj(s, obj)
        return _recv_obj(s)

    def barrier(self):
        self.gather(None)

    def close(self):
        for s in self.peers.values():
            s.close()
