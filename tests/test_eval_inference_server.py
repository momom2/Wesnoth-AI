"""Shared batched inference for the eval workers
(tools/eval_inference_server.py, plan 1.5): the coalescing window,
the end-to-end path through the batch driver, and the refusal to mix
shared-inference games with per-process games."""
from __future__ import annotations

import json
import struct
import sys
import threading
import time
from multiprocessing.connection import Client, Listener
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "tools"))

from wesnoth_ai.constants import OBSERVATION_EPOCH  # noqa: E402


def _service(window_s: float, max_batch: int, poison=None, health=None, pipelined: bool = False,
             device_s: float = 0.0, poison_at: str = "launch", log=None, retried=None, release=None,
             on_forward=None, error=ValueError):
    """An in-process service over a fake model: each request carries one
    int64, its reply the value doubled; the batch sizes it saw are the
    coalescer's record. A request holding `poison` makes the forward
    raise `error`; `health` is the device probe. `on_forward` is called with each
    forward's requests (`infer_fn`, which the pipelined loop also calls
    for its retries, and the pipelined launch).

    `pipelined`: the pipelined loop over a fake device that runs each
    launched batch for `device_s` seconds after the one before it (a
    queue); the poison raises at the launch or, with
    `poison_at="complete"`, at the completion; with `poison_at="deliver"`
    the completion gives the poisoned request a reply no connection can
    send (the serve thread's finishing of the batch raises). `log` gets
    ("launch" | "complete", batch number, the batch's connection numbers)
    in the serve thread's order. `retried` gets the values of each
    `infer_fn` call (the retries one at a time); `release` is the
    service's release_fn."""
    from tools.serve_loop import REQUEST_HEAD_BYTES, InferenceService, ok_message
    from tools.serve_pipelined import PipelinedInferenceService
    seen = []

    def values_of(requests):
        return [struct.unpack_from("<q", r.message, REQUEST_HEAD_BYTES)[0] for r in requests]

    def answer(requests, values):
        if poison is not None and poison in values:
            raise error(f"poisoned position {poison}")
        return [ok_message(r.rid, struct.pack("<q", 2 * v)) for r, v in zip(requests, values)]

    def infer(requests, stats=None):
        seen.append(sum(r.leaves for r in requests))
        if on_forward is not None:
            on_forward(requests)
        if retried is not None:
            retried.append(values_of(requests))
        return answer(requests, values_of(requests))

    listener = Listener()
    kw = dict(window_s=window_s, max_batch=max_batch, health_fn=health, release_fn=release)
    if not pipelined:
        svc = InferenceService(listener, infer, {"hello": True}, **kw)
        svc.start()
        return svc, listener.address, seen
    device = {"free_at": 0.0, "n": 0}

    class Launched:
        def __init__(self, requests):
            self.requests, self.values = requests, values_of(requests)
            self.n = device["n"]
            device["n"] += 1
            self.done_at = device["free_at"] = max(time.monotonic(), device["free_at"]) + device_s

        def wait(self):
            time.sleep(max(0.0, self.done_at - time.monotonic()))

        def complete(self):
            self.wait()
            if log is not None:
                log.append(("complete", self.n, sorted(r.cid for r in self.requests)))
            if poison_at == "complete":
                return answer(self.requests, self.values)
            if poison_at == "deliver":
                return [None if v == poison else ok_message(r.rid, struct.pack("<q", 2 * v))
                        for r, v in zip(self.requests, self.values)]
            return [ok_message(r.rid, struct.pack("<q", 2 * v)) for r, v in zip(self.requests, self.values)]

    def launch(requests, stats=None):
        seen.append(sum(r.leaves for r in requests))
        if on_forward is not None:
            on_forward(requests)
        launched = Launched(requests)
        if log is not None:
            log.append(("launch", launched.n, sorted(r.cid for r in requests)))
        if poison_at == "launch":
            answer(requests, launched.values)
        return launched

    svc = PipelinedInferenceService(listener, infer, launch, {"hello": True}, **kw)
    svc.start()
    return svc, listener.address, seen


# The loop tests marked so run on the serial loop and on the pipelined one.
BOTH_LOOPS = pytest.mark.parametrize("pipelined", [False, True], ids=["serial", "pipelined"])


def _request(v: int) -> bytes:
    """A one-leaf request of id `v` carrying `v`."""
    from tools.serve_loop import KIND_INFER
    return struct.pack("<qqqq", KIND_INFER, v, 1, v)


def _reply(message):
    """(rid, [value]) for an answer, (rid, None, error text) for a failure."""
    from tools.serve_loop import REPLY_HEAD_BYTES, STATUS_OK, error_text, reply_head
    rid, status = reply_head(message)
    if status == STATUS_OK:
        return rid, [struct.unpack_from("<q", message, REPLY_HEAD_BYTES)[0]]
    return rid, None, error_text(message)


def _send_together(address: str, values):
    """One connection per value, all requests sent on a barrier;
    returns the replies by value."""
    conns = [Client(address) for _ in values]
    barrier = threading.Barrier(len(values))
    replies = {}

    def go(conn, v):
        barrier.wait()
        conn.send_bytes(_request(v))
        replies[v] = _reply(conn.recv_bytes())

    threads = [threading.Thread(target=go, args=(c, v)) for c, v in zip(conns, values)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    for c in conns:
        c.close()
    return replies


@BOTH_LOOPS
def test_a_reply_is_counted_before_it_is_sent(monkeypatch, pipelined):
    """A client holding its reply reads counters that include it: the
    service counts each batch before answering it. The counter is read
    at every reply the serve thread sends, one request per batch."""
    from multiprocessing.connection import _ConnectionBase
    counted_at_send = []
    real_send = _ConnectionBase.send_bytes
    box = {}

    def send_bytes(self, buf, *a, **k):
        if threading.current_thread().name == "infer-serve":
            counted_at_send.append(box["svc"].stats.requests)
        return real_send(self, buf, *a, **k)

    monkeypatch.setattr(_ConnectionBase, "send_bytes", send_bytes)
    svc, address, _seen = _service(window_s=0.0, max_batch=1, pipelined=pipelined)
    box["svc"] = svc
    try:
        replies = _send_together(address, [1, 2, 3])
        assert replies == {1: (1, [2]), 2: (2, [4]), 3: (3, [6])}
        assert counted_at_send == [1, 2, 3]
    finally:
        svc.stop()


@BOTH_LOOPS
def test_coalescer_window_and_max_batch(pipelined):
    from tools.serve_loop import HELLO_MESSAGE
    svc, address, seen = _service(window_s=0.25, max_batch=3, pipelined=pipelined)
    try:
        c = Client(address)
        c.send_bytes(HELLO_MESSAGE)
        assert c.recv() == {"hello": True}
        c.send_bytes(_request(7))
        assert _reply(c.recv_bytes()) == (7, [14])
        c.close()
        assert seen == [1]
        # Three at once inside the window: one batch of three.
        replies = _send_together(address, [1, 2, 3])
        assert replies == {1: (1, [2]), 2: (2, [4]), 3: (3, [6])}
        assert seen[1:] == [3]
        # Five at once against max_batch 3: no batch above the cap,
        # every request answered.
        replies = _send_together(address, [11, 12, 13, 14, 15])
        assert replies == {v: (v, [2 * v]) for v in (11, 12, 13, 14, 15)}
        assert max(seen[2:]) <= 3 and sum(seen[2:]) == 5
        st = svc.stats.as_dict()
        assert st["requests"] == 9 and st["leaves"] == 9
        assert st["batches"] == len(seen) and st["mean_batch"] == pytest.approx(9 / len(seen))
        assert st["connections"] == 9
    finally:
        svc.stop()


@BOTH_LOOPS
def test_a_closed_connection_leaves_the_others_served(pipelined):
    """A client that goes away (a worker killed mid-game) is dropped; the
    games on the other connections keep being answered."""
    svc, address, _seen = _service(window_s=0.0, max_batch=8, pipelined=pipelined)
    try:
        gone = Client(address)
        gone.send_bytes(_request(4))
        gone.close()
        assert _send_together(address, [5, 6]) == {5: (5, [10]), 6: (6, [12])}
    finally:
        svc.stop()


@BOTH_LOOPS
def test_hellos_releases_and_new_connections_leave_no_connection_behind(pipelined):
    """Inside a window: a client says hello, asks, releases its memory,
    asks again and goes; another comes and goes; three ask at once; one
    is still there when the service stops. Every request is answered,
    each release and each close gives up the connection's states, and the
    stopped service keeps no record of a connection: a stale one in the
    reading order would end the serve thread at its next read."""
    from tools.serve_loop import HELLO_MESSAGE, RELEASE_MESSAGE
    released = []
    svc, address, _seen = _service(window_s=0.05, max_batch=4, pipelined=pipelined, release=released.append)
    try:
        c = Client(address)
        c.send_bytes(HELLO_MESSAGE)
        assert c.recv() == {"hello": True}
        for v, then in ((1, RELEASE_MESSAGE), (2, None)):
            c.send_bytes(_request(v))
            assert _reply(c.recv_bytes()) == (v, [2 * v])
            if then is not None:
                c.send_bytes(then)
        c.close()
        again = Client(address)
        again.send_bytes(_request(3))
        assert _reply(again.recv_bytes()) == (3, [6])
        again.close()
        assert _send_together(address, [4, 5, 6]) == {v: (v, [2 * v]) for v in (4, 5, 6)}
        left = Client(address)
        left.send_bytes(_request(7))
        assert _reply(left.recv_bytes()) == (7, [14])
        _wait_for(lambda: len(released) == 6)
    finally:
        svc.stop()
    assert sorted(released) == [1, 1, 2, 3, 4, 5, 6] and svc._last_read == {}
    left.close()


@BOTH_LOOPS
def test_more_ready_requests_than_a_batch_takes_are_served_in_turn(monkeypatch, pipelined):
    """Twelve clients whose next request is always waiting, at max_batch 4:
    each is served within 3 batches of the last time, and a batch keeps its
    requests in the order the wait gave them. Read in the wait's order
    instead, the first four connections took every batch while the other
    eight waited: on Windows the wait gives the ready connections in the
    order they came in, and the legs' matches at cap 8 lost 15 games each
    to the 20-minute kill. The wait here is the stdlib's, in that order, on
    every platform (CI's Linux waits through epoll, which gives them in
    another order)."""
    from multiprocessing.connection import wait as wait_any
    from tools import serve_loop

    def in_admission_order(self, timeout):
        ready = set(wait_any(self.conns, timeout))
        return [c for c in self.conns if c in ready]

    monkeypatch.setattr(serve_loop._Ready, "wait", in_admission_order)
    clients, cap, each = 12, 4, 6
    forwards, first_held, all_sent = [], threading.Event(), threading.Event()

    def on_forward(requests):
        if not forwards:                 # the first batch holds until every other request is in
            first_held.set()
            all_sent.wait(10)
        forwards.append([r.cid for r in requests])

    svc, address, _seen = _service(window_s=0.0, max_batch=cap, pipelined=pipelined, on_forward=on_forward)
    conns = []
    try:
        for _ in range(clients):
            conns.append(Client(address))
        _wait_for(lambda: svc.stats.connections == clients)
        # The first client's first request is a batch of its own, so the
        # turns wrap inside a batch: the fourth is (10, 11, 12, 1).
        conns[0].send_bytes(_request(0))
        assert first_held.wait(10)
        for i in range(each):
            for k, conn in enumerate(conns):
                if k or i:
                    conn.send_bytes(_request(100 * k + i))
        all_sent.set()
        for k, conn in enumerate(conns):
            for i in range(each):
                v = 100 * k + i
                assert conn.poll(10), (k, i, forwards)
                assert _reply(conn.recv_bytes()) == (v, [2 * v])
    finally:
        all_sent.set()
        for conn in conns:
            conn.close()
        svc.stop()
    assert all(len(f) <= cap and f == sorted(f) for f in forwards), forwards
    for cid in range(1, clients + 1):        # connection numbers, in admission order
        served = [n for n, f in enumerate(forwards) if cid in f]
        assert len(served) == each, (cid, forwards)
        assert served[0] <= 3 and all(b - a <= 3 for a, b in zip(served, served[1:])), (cid, forwards)


@pytest.mark.skipif(sys.platform != "win32", reason="the buffer is a Windows named pipe's")
def test_a_reply_larger_than_the_old_pipe_buffer_is_written_without_its_client():
    """The server's pipes hold a whole reply: a 64 kB write (an 8 kB pipe
    makes the writer wait for its reader) returns while the client is not
    reading, which it does only seconds later."""
    from tools.eval_inference_server import pipe_listener
    listener = pipe_listener()
    read, got = threading.Event(), []

    def client():
        c = Client(listener.address)
        read.wait(10)
        got.append(len(c.recv_bytes()))
        c.close()
    t = threading.Thread(target=client)
    t.start()
    conn = listener.accept()
    try:
        t0 = time.monotonic()
        conn.send_bytes(b"x" * 65536)
        took = time.monotonic() - t0
    finally:
        read.set()
        t.join(10)
        conn.close()
        listener.close()
    assert took < 1.0, took
    assert got == [65536]


FAILING_AT = pytest.mark.parametrize("pipelined,poison_at", [(False, "launch"), (True, "launch"),
                                                             (True, "complete")],
                                     ids=["serial", "pipelined-launch", "pipelined-complete"])


@FAILING_AT
def test_a_failing_request_does_not_fail_its_batch_mates(pipelined, poison_at):
    """A batch holds one decision from each of several games: when
    the forward raises, the requests are retried one at a time and
    only the offender's game sees the error. Pipelined, the same when the
    batch's launch raises and when its completion does."""
    svc, address, seen = _service(window_s=0.25, max_batch=8, poison=13, pipelined=pipelined,
                                  poison_at=poison_at, device_s=0.02)
    try:
        replies = _send_together(address, [11, 13, 14])
        assert replies[11] == (11, [22]) and replies[14] == (14, [28])
        assert replies[13][:2] == (13, None) and "poisoned position 13" in replies[13][2]
        assert 3 in seen and seen.count(1) >= 3, seen
        st = svc.stats.as_dict()
        assert st["failed_batches"] == 1 and st["failed_requests"] == 1
        assert st["requests"] == 3
    finally:
        svc.stop()


@FAILING_AT
def test_a_device_that_fails_its_probe_stops_the_service(pipelined, poison_at):
    """A sticky device fault (an illegal address, a device-side assert)
    fails every later call on the device: the 2026-09-14 server answered
    every request after one with the same CUDA error and looked alive
    while 40 of 40 games failed. After a failed batch the service probes
    the device; when the probe fails too, it answers the batch with the
    fault and stops, and serve_until_closed returns the fault so the
    server process exits. Control: a passing probe keeps it serving."""
    def broken():
        raise RuntimeError("CUDA error: an illegal memory access was encountered")

    def service(health):
        return _service(window_s=0.0, max_batch=8, poison=13, health=health, pipelined=pipelined,
                        poison_at=poison_at, device_s=0.02)

    svc, address, _seen = service(broken)
    stdin_closed = threading.Event()             # the driver keeps our stdin open
    try:
        replies = _send_together(address, [13])
        assert replies[13][:2] == (13, None)
        assert "illegal memory access" in replies[13][2]
        fault = svc.serve_until_closed(stdin_closed.wait, poll_s=0.01)
        assert fault is not None and "illegal memory access" in fault
    finally:
        stdin_closed.set()
        svc.stop()

    svc, address, _seen = service(lambda: None)
    try:
        replies = _send_together(address, [13])
        assert replies[13][:2] == (13, None) and "poisoned position 13" in replies[13][2]
        assert _send_together(address, [5]) == {5: (5, [10])}
        assert svc.fatal is None
        assert svc.serve_until_closed(lambda: None, poll_s=0.01) is None   # stdin closed
    finally:
        svc.stop()


@pytest.mark.parametrize("pipelined, poison_at", [(False, "launch"), (True, "launch"), (True, "complete")],
                         ids=["serial", "pipelined-launch", "pipelined-complete"])
def test_a_failure_among_the_kept_states_stops_the_service(pipelined, poison_at):
    """The device passes its probe, but the infer_fn says that what it keeps
    between requests is lost: no request is asked again, and the server ends."""
    from tools.serve_loop import StateLost
    asked = []
    svc, address, _ = _service(window_s=0.25, max_batch=8, poison=13, health=lambda: None, retried=asked,
                               error=StateLost, pipelined=pipelined, poison_at=poison_at)
    try:
        replies = _send_together(address, [11, 13])
        assert all(r[1] is None and "StateLost" in r[2] for r in replies.values()) and len(asked) == (not pipelined)
        assert "StateLost" in svc.serve_until_closed(threading.Event().wait, poll_s=0.01)
    finally:
        svc.stop()


def test_the_pipelined_loop_answers_every_client_its_own_reply():
    """Sixteen games of fifteen decisions each through the pipelined loop
    over a fake device of 10 ms a batch: every reply is its own request's,
    the loop launched a batch while the one before it ran, and two batches
    on the device together never held one connection (a game's next
    request follows its reply).

    Every other game thinks for half a batch's time before each request,
    so a request arrives while a batch runs. Without that the overlap was
    left to where the games' first requests landed: once all sixteen were
    in one batch, every reply went out together, every next request came
    back together, and no batch was launched while another ran (a CI run
    of 2026-12-16, and 20 takes of 20 when the games start together)."""
    log = []
    device_s = 0.01
    svc, address, _seen = _service(window_s=0.001, max_batch=64, pipelined=True, device_s=device_s, log=log)
    games, decisions = 16, 15
    bad = []

    def game(k):
        conn = Client(address)
        try:
            for i in range(decisions):
                if k % 2:
                    time.sleep(device_s / 2)
                v = 1000 * k + i
                conn.send_bytes(_request(v))
                got = _reply(conn.recv_bytes())
                if got != (v, [2 * v]):
                    bad.append((v, got))
        finally:
            conn.close()

    threads = [threading.Thread(target=game, args=(k,)) for k in range(games)]
    try:
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60)
        assert not bad, bad[:5]
        st = svc.stats.as_dict()
        assert st["requests"] == games * decisions
    finally:
        svc.stop()
    running, overlapped = {}, 0
    for event, n, cids in log:
        if event == "launch":
            for other in running.values():
                assert not set(other) & set(cids), (n, cids, running)
            overlapped += bool(running)
            running[n] = cids
        else:
            running.pop(n)
    assert overlapped > 0, log[:10]
    assert not running


def _read_reply(conn, got: dict, name: str) -> threading.Thread:
    """A thread putting the connection's next reply, or "closed", in got[name]."""
    def read():
        try:
            got[name] = _reply(conn.recv_bytes())
        except (EOFError, OSError):
            got[name] = "closed"
    t = threading.Thread(target=read)
    t.start()
    return t


def _wait_for(predicate, timeout_s: float = 10.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not predicate() and time.monotonic() < deadline:
        time.sleep(0.005)
    assert predicate()


# The serve thread ends on the exception it is made to raise.
@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_a_batch_that_cannot_be_finished_leaves_the_next_answered():
    """Finishing batch N raises (its reply cannot be sent) after batch N+1
    was launched: N+1 is still answered, and completed once, before the
    connections close."""
    log, got = [], {}
    svc, address, _seen = _service(window_s=0.0, max_batch=8, poison=13, pipelined=True, device_s=0.3,
                                   poison_at="deliver", log=log)
    a, b = Client(address), Client(address)
    try:
        a.send_bytes(_request(13))
        _wait_for(lambda: len(log) >= 1)
        b.send_bytes(_request(5))
        readers = [_read_reply(a, got, "a"), _read_reply(b, got, "b")]
        for t in readers:
            t.join(10)
        assert got == {"a": "closed", "b": (5, [10])}
        assert [(e, n) for e, n, _c in log] == [("launch", 0), ("launch", 1), ("complete", 0), ("complete", 1)]
    finally:
        a.close()
        b.close()
        svc.stop()


def test_states_lost_on_a_retry_stop_the_service():
    """A batch is refused as a whole; asked again alone, one of its requests
    loses what the server keeps: that is no fault of the one request."""
    from tools.serve_loop import StateLost

    def fails(requests):
        raise (ValueError("one of the two") if len(requests) > 1 else StateLost("half read"))
    svc, address, _ = _service(window_s=0.25, max_batch=8, health=lambda: None, on_forward=fails)
    try:
        replies = _send_together(address, [11, 13])
        assert all(r[1] is None and "half read" in r[2] for r in replies.values())
        assert "half read" in svc.fatal
    finally:
        svc.stop()


def test_a_connection_that_closed_before_its_batch_is_not_answered():
    """A worker dies while its requests wait: the server has let go of what it
    kept for them, and answering them would hold new states for nobody."""
    asked, released = [], []
    svc, address, _ = _service(window_s=0.6, max_batch=8, retried=asked, release=released.append)
    gone, stays, got = Client(address), Client(address), {}
    try:
        gone.send_bytes(_request(13))
        time.sleep(0.2)                                 # read, and its batch still open
        gone.close()
        _wait_for(lambda: released)
        stays.send_bytes(_request(5))
        _read_reply(stays, got, "stays").join(10)
        assert got == {"stays": (5, [10])} and asked == [[5]]
    finally:
        stays.close()
        svc.stop()


def test_a_retry_skips_a_connection_that_closed_while_its_batch_ran():
    """A batch fails at its completion after one of its clients has gone,
    its memory states released: the retries one at a time serve only the
    clients still there. A retry of the gone one would hold new states for
    a connection nothing will release again."""
    log, retried, released, got = [], [], [], {}
    svc, address, _seen = _service(window_s=0.25, max_batch=8, poison=13, pipelined=True, device_s=0.4,
                                   poison_at="complete", log=log, retried=retried, release=released.append)
    gone, stays = Client(address), Client(address)
    try:
        gone.send_bytes(_request(13))
        stays.send_bytes(_request(5))
        _wait_for(lambda: log and len(log[0][2]) == 2)
        gone.close()
        _read_reply(stays, got, "stays").join(10)
        assert got == {"stays": (5, [10])}
        assert retried == [[5]], retried
        assert len(released) == 1
        st = svc.stats.as_dict()
        assert st["failed_batches"] == 1 and st["failed_requests"] == 1
    finally:
        stays.close()
        svc.stop()


def test_stop_answers_the_batch_in_flight():
    """stop() while a batch runs on the device: the serve thread answers it
    before it closes the connections."""
    log = []
    svc, address, _seen = _service(window_s=0.0, max_batch=8, pipelined=True, device_s=0.5, log=log)
    conn = Client(address)
    got = []
    try:
        conn.send_bytes(_request(21))
        reader = threading.Thread(target=lambda: got.append(_reply(conn.recv_bytes())))
        reader.start()
        deadline = time.monotonic() + 10
        while not log and time.monotonic() < deadline:
            time.sleep(0.005)
        assert log and log[0][0] == "launch"
        svc.stop()
        reader.join(10)
        assert got == [(21, [42])]
        assert [e for e, _n, _c in log] == ["launch", "complete"]
    finally:
        conn.close()
        svc.stop()


def test_startup_failure_reports_the_servers_stderr(tmp_path):
    """A server that dies before serving (here: a --spec that does not
    exist) surfaces its own stderr in the exception and names the log
    it was written to."""
    from tools.eval_inference_server import launch_inference_server
    with pytest.raises(RuntimeError) as excinfo:
        launch_inference_server(str(tmp_path / "missing.pt"), tmp_path, "t", device="cpu",
                                infer_bf16=None, window_ms=1.0, max_batch=2,
                                startup_timeout_s=120.0)
    msg = str(excinfo.value)
    assert "does not exist" in msg, msg
    assert ".inference_server_t.log" in msg


def test_a_server_starts_with_the_runtimes_own_cache_limited(tmp_path, monkeypatch):
    """AMD's runtime would keep what loading frees, an eighth of the card
    (training/metrics/serve_memory_20261225). A limit already in the
    environment stays. A turn-form network's copies go in the kernels' queue
    where its batches overlap."""
    from tools import eval_inference_server as eis
    limits, queues = [], []

    def popen(cmd, env, **kw):
        limits.append(env["GPU_RESOURCE_CACHE_SIZE"])
        queues.append(env.get("PAL_DISABLE_SDMA"))
        raise OSError("not started")

    monkeypatch.setattr(eis.subprocess, "Popen", popen)
    for name in ("GPU_RESOURCE_CACHE_SIZE", "PAL_DISABLE_SDMA"):
        monkeypatch.delenv(name, raising=False)
    for already in (None, "128"):
        if already:
            monkeypatch.setenv("GPU_RESOURCE_CACHE_SIZE", already)
        with pytest.raises(OSError, match="not started"):
            eis.launch_inference_server("x.pt", tmp_path, "t", device="cuda", infer_bf16=None, window_ms=1.0,
                                        max_batch=2, copies_in_queue=already is not None)
    assert limits == ["64", "128"] and queues == [None, "1"]


def _tiny_checkpoint(path: Path, **form) -> str:
    """A random tiny net whose vocab holds the ladder unit types (a
    checkpoint's vocab is what the server hands the workers)."""
    import torch
    from sim_test_helpers import fresh_scenario_sim
    from wesnoth_ai.transformer_policy import TransformerPolicy
    torch.manual_seed(1)
    pol = TransformerPolicy(device=torch.device("cpu"), d_model=32, num_layers=1,
                            num_heads=2, d_ff=64, **form)
    for seed in range(3):
        pol._inference_encoder.register_names(fresh_scenario_sim(seed=seed).gs)
    pol.save_checkpoint(path)
    return str(path)


# The pipelined end-to-end game is in the slow tier: the serial one already
# takes about 20 s on the desktop, and CI runs both.
@pytest.mark.parametrize("pipelined, form", [
    (False, {}), pytest.param(True, {}, marks=pytest.mark.slow),
    pytest.param(True, {"turn_form": 5, "memory_slots": 4, "relevant_set_hexes": True, "relevant_set_version": 2},
                 marks=pytest.mark.slow)], ids=["serial", "pipelined", "pipelined-turns"])
def test_shared_inference_end_to_end(tmp_path, pipelined, form):
    """Two 2-turn games, both sides the same tiny checkpoint at argmax
    through ONE server, two workers: result files carry the shared
    provenance, including the checkpoint the server loaded, and the
    server's stats account for every forward the workers counted.
    Pipelined too (--inference-pipelined), which the server records."""
    import hashlib
    from tools.run_elo_batch import EXIT_GUARD_SPENT, main
    spec = _tiny_checkpoint(tmp_path / "tiny.pt", **form)
    out = tmp_path / "games"
    rc = main(["x", "--label-a", "A", "--spec-a", spec, "--label-b", "B",
               "--spec-b", spec, "--outdir", str(out), "--games", "2",
               "--mcts-sims", "0", "--raw-temperature-a", "0",
               "--raw-temperature-b", "0", "--max-turns", "2", "--device", "cpu",
               "--jobs", "2", "--persistent-workers", "--shared-inference",
               "--max-extra-games", "0", "--time-budget-min", "5",
               "--min-free-mb", "0"] + (["--inference-pipelined"] if pipelined else []))
    # 2 turns decide nothing and no replacement is allowed.
    assert rc == EXIT_GUARD_SPENT
    sha = hashlib.sha256(Path(spec).read_bytes()).hexdigest()
    files = sorted(out.glob("game_*.json"))
    assert len(files) == 2
    forwards = 0
    for f in files:
        r = json.loads(f.read_text(encoding="utf-8"))
        assert r["outcome_a"] in ("win", "loss", "draw", "timeout")
        assert r["procedure_a"] == "raw:t0" and r["procedure_b"] == "raw:t0"
        assert r["checkpoint_sha256_a"] == r["checkpoint_sha256_b"] == sha
        assert r["shared_inference"] is True
        assert r["infer_bf16"] is False and r["infer_compile"] is False
        assert r["infer_packed_trunk"] is False
        assert r["forwards_a"] > 0 and r["forwards_b"] > 0
        forwards += r["forwards_a"] + r["forwards_b"]
    stats = json.loads((out / ".inference_server_0.json").read_text(encoding="utf-8"))
    assert stats["pipelined"] is pipelined
    assert stats["requests"] == stats["leaves"] == forwards
    assert stats["batches"] >= 1 and stats["connections"] == 2
    # Every decision's stages, from both workers, summed per decision.
    stages = json.loads((out / ".worker_stages.json").read_text(encoding="utf-8"))
    assert stages["workers"] == 2 and stages["decisions"] == forwards
    per = stages["stage_ms_per_decision"]
    for name in ("snapshot", "decide", "encode_raw", "masks", "pack", "round_trip", "step"):
        assert per[name] > 0, name
    assert per["round_trip"] < per["decide"] < stages["decision_wall_ms"]
    assert not list(out.glob(".inference_server_1.*")), "one server for one spec"


def _prev(shared: bool, procedure_b: str = "raw:t0") -> dict:
    return {"label_a": "A", "label_b": "B", "procedure_a": "raw:t0",
            "procedure_b": procedure_b, "max_turns": 2, "mcts_batch": 1,
            "infer_bf16": False, "infer_compile": False,
            "shared_inference": shared, "infer_packed_trunk": False,
            "outcome_a": "win", "side_a": 1, "seed": 10000,
            "combat_stream": "per_game", "observation_epoch": OBSERVATION_EPOCH}


def test_refuses_to_mix_shared_and_per_process(tmp_path):
    """Batched forwards are different numerics: the batch pre-scan
    refuses an outdir in either direction before loading anything, and
    the per-game guard refuses a shared file on a per-process replay."""
    from tools.run_elo_batch import main as batch_main
    from tools.elo_eval_game import main as game_main
    spec = tmp_path / "unused.pt"
    spec.write_bytes(b"")                       # existence check only
    common = ["x", "--label-a", "A", "--spec-a", str(spec), "--label-b", "B",
              "--spec-b", "dummy", "--games", "1", "--mcts-sims", "0",
              "--raw-temperature-a", "0", "--max-turns", "2", "--device", "cpu",
              "--jobs", "1", "--min-free-mb", "0", "--max-extra-games", "0"]
    out = tmp_path / "shared"
    out.mkdir()
    (out / "game_A_B_s1_10000.json").write_text(json.dumps(_prev(True, "raw")),
                                                 encoding="utf-8")
    with pytest.raises(SystemExit, match="shared_inference"):
        batch_main(common + ["--outdir", str(out)])
    with pytest.raises(SystemExit, match="shared_inference"):
        game_main(["x", "A", str(spec), "B", "dummy", "1", "10000", str(out),
                   "--mcts-sims", "0", "--raw-temperature-a", "0",
                   "--max-turns", "2", "--device", "cpu"])
    out2 = tmp_path / "per_process"
    out2.mkdir()
    (out2 / "game_A_B_s1_10000.json").write_text(json.dumps(_prev(False, "raw")),
                                                  encoding="utf-8")
    with pytest.raises(SystemExit, match="shared_inference"):
        batch_main(common + ["--outdir", str(out2), "--persistent-workers",
                             "--shared-inference"])


def test_the_resume_guard_reads_the_servers_compile_setting(tmp_path):
    """A shared server's games record its compile_packed as infer_compile;
    the driver expected False whatever the flag, so it could not tell a
    compiled run from an eager one (2026-09-29 audit)."""
    from tools.run_elo_batch import main as batch_main
    spec = tmp_path / "unused.pt"
    spec.write_bytes(b"")                       # existence check only
    common = ["x", "--label-a", "A", "--spec-a", str(spec), "--label-b", "B",
              "--spec-b", "dummy", "--games", "1", "--mcts-sims", "0",
              "--raw-temperature-a", "0", "--max-turns", "2", "--device", "cpu",
              "--jobs", "1", "--min-free-mb", "0", "--max-extra-games", "0",
              "--persistent-workers", "--shared-inference"]
    eager = tmp_path / "eager"
    eager.mkdir()
    (eager / "game_A_B_s1_10000.json").write_text(json.dumps(_prev(True, "raw")), encoding="utf-8")
    with pytest.raises(SystemExit, match="infer_compile"):
        batch_main(common + ["--outdir", str(eager), "--compile-packed"])
    compiled = tmp_path / "compiled"
    compiled.mkdir()
    (compiled / "game_A_B_s1_10000.json").write_text(
        json.dumps({**_prev(True, "raw"), "infer_compile": True}), encoding="utf-8")
    with pytest.raises(SystemExit, match="infer_compile"):
        batch_main(common + ["--outdir", str(compiled)])


def test_shared_inference_flag_needs_its_surface(tmp_path):
    """The driver refuses the combinations the server does not serve."""
    from tools.run_elo_batch import main
    spec = tmp_path / "unused.pt"
    spec.write_bytes(b"")
    base = ["x", "--label-a", "A", "--spec-a", str(spec), "--label-b", "B",
            "--spec-b", "dummy", "--outdir", str(tmp_path / "o"), "--device", "cpu"]
    for extra in (["--shared-inference", "--mcts-sims", "0", "--raw-temperature-a", "0"],
                  ["--shared-inference", "--persistent-workers", "--mcts-sims", "0"],
                  ["--shared-inference", "--persistent-workers", "--mcts-sims", "8"]):
        with pytest.raises(SystemExit):
            main(base + extra)
