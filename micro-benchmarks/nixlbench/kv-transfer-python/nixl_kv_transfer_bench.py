# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
"""NIXL benchmark matched to what vLLM's NixlConnector does for one request with tensor-parallel 4.

Per pod: RANKS processes, one GPU and one NIXL agent each (agent config as in vLLM: progress
thread on, num_threads=NIXL_THREADS, telemetry on). Rank r on the initiator reads from rank r
on the target, all ranks starting together. Each read is a prepared transfer (prep_xfer_dlist
once, make_prepped_xfer per request, notification attached), polled with check_xfer_state, and
timed both by wall clock and by NIXL's own telemetry (the source of vLLM's nixl_xfer_time).
Pieces are separated by gaps so that NIXL cannot merge them: the piece count is what is posted.
"""
import json, multiprocessing as mp, os, statistics, sys, time

ROLE = sys.argv[1]
PORT = int(os.environ.get("NIXL_PORT", "5555"))
RANKS = int(os.environ.get("RANKS", "4"))
THREADS = int(os.environ.get("NIXL_THREADS", "8"))
POLL_MS = float(os.environ.get("POLL_MS", "0"))      # 0 = spin on check_xfer_state
REPS = int(os.environ.get("REPS", "12"))
SERIAL = os.environ.get("SERIAL", "0") == "1"       # 1 = ranks take turns instead of starting together
MIB = 1 << 20
GAP = 64 * 1024
SLOTS, SLOT = 128, 2 * MIB + GAP                     # 128 slots, each holds one piece of up to 2 MiB
BUF = SLOTS * SLOT
# (label, total bytes, pieces)
CASES = [("72MiB/128", 72 * MIB, 128), ("72MiB/80", 72 * MIB, 80),
         ("128MiB/128", 128 * MIB, 128), ("128MiB/80", 128 * MIB, 80),
         ("64MiB/64", 64 * MIB, 64), ("64MiB/128", 64 * MIB, 128), ("128MiB/64", 128 * MIB, 64)]

def wait(cond, what, timeout=600):
    t0 = time.time()
    while not cond():
        if time.time() - t0 > timeout:
            raise SystemExit(f"timeout waiting for {what}")
        time.sleep(0.005)

def rank_main(r, barrier, out, turn):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(r)
    import torch
    from nixl_cu13._api import nixl_agent, nixl_agent_config
    me, peer = f"{ROLE}{r}", f"{'initiator' if ROLE == 'target' else 'target'}{r}"
    agent = nixl_agent(me, nixl_agent_config(True, True, PORT + r, num_threads=THREADS,
                                             capture_telemetry=True, backends=["UCX"]))
    buf = torch.zeros(BUF, dtype=torch.uint8, device="cuda:0")
    agent.register_memory(buf)
    base = buf.data_ptr()

    if ROLE == "target":
        buf.fill_(7)
        wait(lambda: agent.check_remote_metadata(peer), "initiator metadata", 1800)
        agent.send_notif(peer, json.dumps({"base": base}).encode())
        seen = 0
        while True:
            for m in agent.get_new_notifs().get(peer, []):
                if m == b"DONE":
                    print(f"target{r}: done, {seen} transfer notifications received", flush=True)
                    return
                seen += 1
            time.sleep(0.002)

    ip = os.environ["TARGET_IP"]
    agent.fetch_remote_metadata(peer, ip, PORT + r)
    agent.send_local_metadata(ip, PORT + r)
    notifs = {}
    def got():
        notifs.update(agent.get_new_notifs()); return peer in notifs
    wait(got, "target descriptor")
    rbase = json.loads(notifs[peer][0])["base"]
    wait(lambda: agent.check_remote_metadata(peer), "target metadata")

    for label, total, n in CASES:
        piece = total // n
        loc = agent.prep_xfer_dlist("NIXL_INIT_AGENT", [(base + i * SLOT, piece, 0) for i in range(SLOTS)], "VRAM")
        rem = agent.prep_xfer_dlist(peer, [(rbase + i * SLOT, piece, 0) for i in range(SLOTS)], "VRAM")
        idx = list(range(n))
        post, wall, tele_x, tele_p, polls, backend = [], [], [], [], [], ""
        for rep in range(REPS):
            barrier.wait()
            if SERIAL:
                turn.acquire()
            t0 = time.perf_counter()
            h = agent.make_prepped_xfer("READ", loc, idx, rem, idx, notif_msg=f"r{rep}".encode())
            st = agent.transfer(h)
            t1 = time.perf_counter()
            k = 0
            while st == "PROC":
                if POLL_MS:
                    time.sleep(POLL_MS / 1e3)
                st = agent.check_xfer_state(h); k += 1
            t2 = time.perf_counter()
            if SERIAL:
                turn.release()
            if st != "DONE":
                raise SystemExit(f"transfer failed: {st}")
            t = agent.get_xfer_telemetry(h)
            backend = agent.query_xfer_backend(h)
            agent.release_xfer_handle(h)
            post.append((t1 - t0) * 1e3); wall.append((t2 - t1) * 1e3); polls.append(k)
            tele_x.append(t.xferDuration / 1e3); tele_p.append(t.postDuration / 1e3)
            assert t.totalBytes == piece * n, (t.totalBytes, piece * n)
            descs = t.descCount
        med = statistics.median
        out.put((label, r, piece, n, descs, med(post[1:]), med(wall[1:]), wall[0], med(tele_x[1:]), med(tele_p[1:]),
                 med(polls[1:]), str(backend)))
    ok = bool((buf[:1024] == 7).all().item())
    out.put(("check", r, ok))
    agent.send_notif(peer, b"DONE")

def nvlink(when):
    """Prints the GPUs' NVLink data counters (KiB), to show directly whether the data used NVLink."""
    import subprocess
    r = subprocess.run(["nvidia-smi", "nvlink", "-gt", "d"], capture_output=True, text=True)
    lines = [l.strip() for l in (r.stdout + r.stderr).splitlines() if l.strip()]
    tot = {"Tx": 0, "Rx": 0}
    for l in lines:
        for k in tot:
            if f"Data {k}:" in l:
                tot[k] += int(l.split(f"Data {k}:")[1].split()[0])
    print(f"nvlink {ROLE} {when}: tx_kib={tot['Tx']} rx_kib={tot['Rx']} ({len(lines)} lines; first: {lines[:3]})", flush=True)

if __name__ == "__main__":
    nvlink("before")
    ctx = mp.get_context("spawn")
    barrier, out, turn = ctx.Barrier(RANKS), ctx.Queue(), ctx.Lock()
    ps = [ctx.Process(target=rank_main, args=(r, barrier, out, turn)) for r in range(RANKS)]
    [p.start() for p in ps]
    if ROLE == "initiator":
        print(f"ranks={RANKS} serial={SERIAL} threads={THREADS} poll_ms={POLL_MS} reps={REPS} UCX_TLS={os.environ.get('UCX_TLS')} "
              f"PROTO_INFO={os.environ.get('UCX_PROTO_INFO')}", flush=True)
        print("case         piece bytes  posted  nixl descs | post ms | wall ms (first) | nixl xfer ms | nixl post ms | "
              "ms/piece | polls | backend   [median over reps 2.., mean over ranks]", flush=True)
        rows = {}
        for _ in range(RANKS * (len(CASES) + 1)):
            m = out.get(timeout=1800)
            if m[0] == "check":
                print(f"data check rank {m[1]}: {m[2]}", flush=True); continue
            rows.setdefault(m[0], []).append(m)
            if len(rows[m[0]]) == RANKS:
                v = rows[m[0]]; mean = lambda i: sum(x[i] for x in v) / len(v)
                print(f"{m[0]:11s} {m[2]:12,d} {m[3]:7d} {m[4]:11d} | {mean(5):7.2f} | {mean(6):7.2f} ({mean(7):7.2f}) | "
                      f"{mean(8):12.2f} | {mean(9):12.2f} | {mean(8) / m[3]:8.3f} | {mean(10):5.0f} | {m[11]}", flush=True)
    [p.join() for p in ps]
    nvlink("after")
    sys.exit(max(p.exitcode or 0 for p in ps))
