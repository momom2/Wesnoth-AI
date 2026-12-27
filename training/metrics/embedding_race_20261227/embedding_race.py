"""embedding_race.py: does the backward of PyTorch's embedding lose rows on the card? README.md beside this file.

    set HIP_VISIBLE_DEVICES=1
    <the ROCm venv's python> embedding_race.py <out.json> [--seconds 60] [--only alone,beside,...]

embedding_dense_backward adds up to 3,072 rows a call, 512 at a time (torch 2.14.0, aten/src/ATen/native/cuda/
Embedding.cu, embedding_backward_feature_kernel). Its threads load the 512 row numbers of the next batch while others
may still compare with those of the last one. Every gradient here is a whole number, so the sums are exact in any
order: a wrong number is a piece lost or added twice, never a rounding.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch

ROOT = Path(sys.argv[sys.argv.index("--root") + 1]) if "--root" in sys.argv else Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
D = 1024                    # the larger network's width
READS = 2400                # about a time step of four decisions
BATCH = 512                 # what the kernel loads at a time on this card (32 threads by 16)
ENOUGH = 20                 # wrong calls: a part ends there
BROWSER = "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"
DEV = torch.device("cuda:0")

# The kernel as PyTorch has it (Embedding.cu, lines 38 to 131 at v2.14.0), for float32 and this card's 32 threads a
# group, with two additions: one group of threads waits `hold` x 64 clocks before it compares the last chunk of each
# batch, and `mended` puts the missing barrier before the next batch is loaded.
SOURCE = r'''
extern "C" __global__ void feature_kernel(const long long* indices, const float* __restrict__ grad,
                                          float* __restrict__ grad_weight, int n, int s, int holder, int hold,
                                          int mended)
{
    __shared__ float smem[512];
    __shared__ int batch[512];
    const int x = threadIdx.x % 32, y = threadIdx.x / 32, f = x + blockIdx.x * 32;
    float* my_s = smem + 32 * y;
    for (int start = 0; start < n; start += 512) {
        if (mended) __syncthreads();
        const int tid = threadIdx.x;
        if (start + tid < n) batch[tid] = (int)indices[start + tid];
        const int end = start + 512 < n ? start + 512 : n;
        for (int chunk = start; chunk < end; chunk += 16) {
            __syncthreads();
            const int here = (end - chunk) < 16 ? (end - chunk) : 16;
            const int src = chunk + y, dst = batch[src - start];
            if (src < n && f < s) my_s[x] = grad[(long long)src * s + f];
            __syncthreads();
            if (hold && y == holder && chunk + 16 >= end)
                for (int i = 0; i < hold; ++i) __builtin_amdgcn_s_sleep(1);
            if (src < n) {
                int found = 0;
                if (x < here) found = (dst == batch[chunk - start + x]);
                unsigned long long mask = __ballot(found);
                int peer = __ffsll(mask) - 1;
                if (y == peer) {
                    mask ^= (1ull << peer);
                    while (mask) {
                        peer = __ffsll(mask) - 1;
                        my_s[x] += smem[x + 32 * peer];
                        mask ^= (1ull << peer);
                    }
                    if (f < s) grad_weight[(long long)dst * s + f] += my_s[x];
                }
            }
        }
    }
}
'''


def pattern(name: str):
    """(rows of the table, the row numbers read) of one call."""
    g = torch.Generator().manual_seed(7)
    if name == "tokens":                                    # every row read once: look_up(tokens, src)
        return READS + 100, torch.randperm(READS + 100, generator=g)[:READS]
    if name == "columns":                                   # the hexes' x in scan order: pos_x_embed
        return 128, torch.arange(READS) % 26
    if name == "kinds":                                     # four decisions of about 600 tokens: token_kind_embed
        one = [0] + [6] * 64 + [1] * 20 + [2] * 10 + [3] + [4] * 504
        return 7, torch.tensor(one * 4)[:READS]
    raise ValueError(name)


def torch_way(grad, index, rows):
    return torch.ops.aten.embedding_dense_backward(grad, index, rows, -1, False)


def in_parts(way):
    """`way` called on one batch at a time, as the mend calls it (wesnoth_ai/tables.py)."""
    def split(grad, index, rows):
        first, *others = [way(g, i, rows) for g, i in zip(grad.split(BATCH), index.split(BATCH))]
        for part in others:
            first += part
        return first
    return split


def loop(way, name: str, seconds: float, launches: int = 0) -> dict:
    """`way(grad, index, rows)` over and over on one pattern, every result against the exact one."""
    rows, index = pattern(name)
    index = index.to(DEV)
    grad = torch.randint(-999, 1000, (len(index), D), device=DEV).float()
    right = torch.zeros(rows, D, device=DEV, dtype=torch.float64).index_add_(0, index, grad.double()).float()
    calls_wrong = torch.zeros((), dtype=torch.int64, device=DEV)
    wrong_n, zero_n = calls_wrong.clone(), calls_wrong.clone()
    by_row = torch.zeros(rows, dtype=torch.int64, device=DEV)
    by_block = torch.zeros(D // 32, dtype=torch.int64, device=DEV)
    done, t0 = 0, time.perf_counter()
    while (time.perf_counter() - t0 < seconds and int(calls_wrong) < ENOUGH) if not launches else done < launches:
        for _ in range(250):
            out = way(grad, index, rows)
            wrong = out != right
            by = wrong.any(1)
            calls_wrong += by.any()
            by_row += by
            by_block += wrong.view(rows, D // 32, 32).any(2).any(0)
            wrong_n += wrong.sum()
            zero_n += (wrong & (out == 0)).sum()
        done += 250
        calls_wrong.item()
    r = {"pattern": name, "calls": done, "calls_wrong": int(calls_wrong), "seconds": round(time.perf_counter() - t0, 1),
         "numbers_wrong": int(wrong_n), "of_them_zero": int(zero_n), "blocks_of_32_features_wrong": int(by_block.sum())}
    if r["calls_wrong"] and name == "tokens":
        at = by_row[index].cpu()
        r["read_at"] = {int(i): int(at[i]) for i in at.nonzero().flatten()}
        r["read_at_mod_512"] = sorted({i % BATCH for i in r["read_at"]})
    return r


def load_forever() -> None:
    """The other program on the card: products and copies, until it is ended."""
    a = torch.randn(2048, 2048, device=DEV)
    big = torch.zeros(64 << 20, device=DEV)
    print("at work", flush=True)
    while True:
        for _ in range(20):
            b = a @ a
            big.copy_(big.roll(1))
        float(b[0, 0])


# A page of heavy pixel shaders, one frame after the other: what a game asks of the card.
PAGE = b'''<canvas id=c width=1920 height=1080></canvas><script>
const gl = c.getContext('webgl2', {powerPreference: 'high-performance', antialias: false});
const named = gl.getExtension('WEBGL_debug_renderer_info');
const who = gl.getParameter(named ? named.UNMASKED_RENDERER_WEBGL : gl.RENDERER), p = gl.createProgram();
function add(kind, text) {
  const s = gl.createShader(kind); gl.shaderSource(s, text); gl.compileShader(s); gl.attachShader(p, s);
}
add(gl.VERTEX_SHADER, `#version 300 es
void main() { gl_Position = vec4(gl_VertexID == 1 ? 3. : -1., gl_VertexID == 2 ? 3. : -1., 0., 1.); }`);
add(gl.FRAGMENT_SHADER, `#version 300 es
precision highp float; uniform float t; out vec4 o;
void main() {
  vec2 z = gl_FragCoord.xy / 500.; float s = t; int n = 300 * (1 + int(mod(gl_FragCoord.x / 64., 4.)));
  for (int i = 0; i < n; ++i) { z = vec2(sin(z.y + s), cos(z.x - s)) * 1.7; s += dot(z, z) * .01; }
  o = vec4(z, s, 1.);
}`);
gl.linkProgram(p); gl.useProgram(p);
const at = gl.getUniformLocation(p, 't'), px = new Uint8Array(4), next = new MessageChannel();
let frames = 0, since = performance.now();
next.port1.onmessage = () => {
  gl.uniform1f(at, performance.now() / 1000 % 100); gl.drawArrays(gl.TRIANGLES, 0, 3);
  gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
  if (++frames % 50 == 0) {
    fetch('/frames?' + encodeURIComponent(JSON.stringify([who, gl.getError(), (performance.now() - since) / 50])));
    since = performance.now();
  }
  next.port2.postMessage(0);
};
next.port2.postMessage(0);
</script>'''


class Graphics:
    """A browser of its own, without a window, on PAGE, ended and started again every 12 s, as programs start."""

    def __init__(self):
        self.said, self.over, self.starts = [], threading.Event(), 0
        outer = self

        class Answer(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path.startswith("/frames?"):
                    outer.said.append(json.loads(urllib.parse.unquote(self.path[8:])))
                body = PAGE if self.path == "/" else b""
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Answer)

    def browse(self, folder):
        while not self.over.is_set():
            p = subprocess.Popen([BROWSER, "--headless=new", f"--user-data-dir={folder}", "--no-first-run", "--enable-gpu",
                                  "--ignore-gpu-blocklist", "--use-angle=d3d11", "--disable-background-timer-throttling",
                                  f"http://127.0.0.1:{self.server.server_port}/"],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self.starts += 1
            self.over.wait(12.0)
            subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)
            p.wait()

    def __enter__(self):
        self.folder = tempfile.TemporaryDirectory(prefix="race_browser_", ignore_cleanup_errors=True)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.browser = threading.Thread(target=self.browse, args=(self.folder.name,))
        self.browser.start()
        t0 = time.time()
        while not self.said and time.time() - t0 < 30:
            time.sleep(0.2)
        return self

    def __exit__(self, *exc):
        self.over.set()
        self.browser.join()
        self.server.shutdown()
        self.folder.cleanup()

    def account(self):
        ms = sorted(m for _, _, m in self.said)
        return {"starts": self.starts, "drawn_by": sorted({w for w, _, _ in self.said}), "errors": sorted({e for _, e, _ in self.said}),
                "ms_a_frame": [round(ms[int(q * (len(ms) - 1))], 1) for q in (0.1, 0.5, 0.9)] if ms else None}


def own_kernel(holder: int, hold: int, mended: bool):
    from wesnoth_ai.hip_kernels import compile_source, device_arch, hip_runtime, launch, load_module, module_function
    if not hasattr(own_kernel, "fn"):
        own_kernel.hip = hip_runtime()
        own_kernel.module = load_module(own_kernel.hip, compile_source(device_arch(DEV), SOURCE), DEV)
        own_kernel.fn = module_function(own_kernel.hip, own_kernel.module, "feature_kernel")

    def way(grad, index, rows):
        out = torch.zeros(rows, D, device=DEV)
        launch(own_kernel.hip, own_kernel.fn, (D // 32, 1, 1), 512,
               [index, grad, out, len(index), D, holder, hold, int(mended)], DEV)
        return out
    return way


def times(name: str, most: int, n: int = 400) -> float:
    """Milliseconds of one read and its gradient, in parts of `most` reads."""
    rows, index = pattern(name)
    index = index.to(DEV)
    table = torch.randn(rows, D, device=DEV, requires_grad=True)
    grad = torch.randn(len(index), D, device=DEV)
    for k in range(n + 50):
        if k == 50:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
        parts = [torch.nn.functional.embedding(i, table) for i in index.split(most)]
        out = parts[0] if len(parts) == 1 else torch.cat(parts)
        torch.autograd.grad(out, table, grad)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n * 1e3


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out", type=Path, nargs="?")
    ap.add_argument("--root", type=Path, help="the checkout whose wesnoth_ai compiles the copy of the kernel")
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--only", default="held,graphics,beside,alone,times")
    ap.add_argument("--copies-in-queue", action="store_true", help="the runner's word for the run's own environment")
    ap.add_argument("--load", action="store_true")
    a = ap.parse_args()
    if a.load:
        load_forever()
    result = {"torch": torch.__version__, "card": torch.cuda.get_device_name(0), "only": a.only}

    def say(key, r):
        result[key] = r
        print(time.strftime("%H:%M:%S"), key, json.dumps(r), flush=True)
        a.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")

    only = a.only.split(",")
    if "held" in only:
        for hold in (0, 1, 2, 4, 8, 16, 32, 64, 128):
            say(f"held {hold * 64} clocks", loop(own_kernel(3, hold, False), "tokens", 0, 500))
        say("held 8192 clocks, with the barrier", loop(own_kernel(3, 128, True), "tokens", 0, 500))
        say("held 8192 clocks, 512 reads a call", loop(in_parts(own_kernel(3, 128, False)), "tokens", 0, 500))
    if "graphics" in only:
        with Graphics() as load:
            for name in ("tokens", "columns", "kinds"):
                say(f"beside pixel shaders, {name}", loop(torch_way, name, a.seconds))
            for name in ("tokens", "columns"):
                say(f"beside pixel shaders, {name}, 512 reads a call", loop(in_parts(torch_way), name, a.seconds))
        say("the pixel shaders", load.account())
    if "beside" in only:
        p = subprocess.Popen([sys.executable, __file__, "--load", "--root", str(ROOT)], stdout=subprocess.PIPE, text=True)
        try:
            p.stdout.readline()
            for name in ("tokens", "columns"):
                say(f"beside another process's products and copies, {name}", loop(torch_way, name, a.seconds))
                say(f"beside another process's products and copies, {name}, 512 reads a call",
                    loop(in_parts(torch_way), name, a.seconds))
        finally:
            p.kill()
    if "alone" in only:
        say("alone, tokens", loop(torch_way, "tokens", a.seconds))
    if "times" in only:
        say("milliseconds of a read and its gradient",
            {f"{name}, {most} reads a call": round(times(name, most), 3)
             for name in ("tokens", "columns", "kinds") for most in (3072, BATCH)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
