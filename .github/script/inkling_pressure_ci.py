#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""inkling-2-dflash2:mini pressure on one NPU runner (branch pressure/inkling-2-dflash2-win only, never merged).

usage: inkling_pressure_ci.py --new DIR --out DIR [--stock DIR]

DIR is an unpacked package: flm (Linux) or flm.exe (Windows) at its top; new is the one this run built from the
branch's CI-built engine and kernels, stock (optional) main's package. One server at a time; the steps stop at the
first failure, so nothing piles up on an NPU that stopped answering:
  1. the new package carries the verify and drafter kernels
  2. flm pull inkling-2:mini and inkling-2-dflash2:mini (the drafter package has to be published, or be under
     FLM_MODEL_PATH already)
  3. new inkling-2:mini reference (twice, plain + stream); stock's must be identical to it when --stock is given
  4. the kill switches: inkling-2-dflash2:mini with FLM_DISABLE_SPECULATION=1, then with FLM_DFLASH=0, reference
     identical to inkling-2:mini
  5. inkling-2-dflash2:mini, prefix cache off: reference, 120 s hammer (4 threads, mid-prefill and mid-decode cancels),
     after-pass
  6. inkling-2-dflash2:mini, prefix cache on: reference, 300 s hammer, after-pass, 3 load/unload cycles via
     inkling-2:mini
  7. flm bench inkling-2-dflash2:mini then inkling-2:mini, 3 iterations
"""
import argparse, glob, json, os, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
EXE = "flm.exe" if os.name == "nt" else "flm"
FOLDER = "Inkling-2-Mini-NPU2"
TAG, BASE = "inkling-2-dflash2:mini", "inkling-2:mini"
LONG = "text1692,text1759,text3414,text3433,text3425,think_long,img+text"


def flm(d):
    return os.path.join(os.path.abspath(d), EXE)


def step(name, cmd, timeout, cwd=None):
    print(f"\n===== {name}\n$ {' '.join(cmd)}", flush=True)
    t = time.time()
    try:
        rc = subprocess.run(cmd, timeout=timeout, cwd=cwd).returncode
    except subprocess.TimeoutExpired:
        print(f"===== {name}: TIMEOUT after {timeout} s", flush=True)
        return False
    print(f"===== {name}: rc {rc}, {time.time() - t:.0f} s", flush=True)
    return rc == 0


def press(pkg, out, tag, model, *extra, timeout=3600):
    return step(tag, [sys.executable, os.path.join(HERE, "inkling_pressure.py"), "--flm-bin", flm(pkg), "--out", out,
                      "--tag", tag, "--model", model] + list(extra), timeout)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", required=True)
    ap.add_argument("--stock")
    ap.add_argument("--out", required=True)
    ap.add_argument("--diag", type=int, default=0, help="kill-switch determinism study with this many passes")
    ap.add_argument("--diag2", type=int, default=0, help="long-prompt empty-answer study with this many passes")
    ap.add_argument("--diag4", type=int, default=0, help="build-lock A/B (INKLING2_BUILD_LOCK=0 vs the default) with this many passes")
    ap.add_argument("--diag3", type=int, default=0, help="NaN-locating study (INKLING2_NAN_CHECK=1) with this many passes")
    ap.add_argument("--diag5", type=int, default=0,
                    help="diag2's prompts on inkling-2:mini only, this many passes; --arm stock (a released package) or probe "
                         "(the decode NaN probe, INKLING2_DEC_CHECK=1)")
    ap.add_argument("--arm", default="probe")
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    j = lambda n: os.path.join(out, n)  # noqa: E731
    off = "--serve-args=--prefix-slots 0"

    if a.diag5:
        # one arm, empty answers counted; the probe's DECCHK lines and the recovery lines (server log) printed. Arms:
        # stock / probe / fix on inkling-2:mini, fixspec on inkling-2-dflash2:mini (the NPU verify)
        model = TAG if a.arm == "fixspec" else BASE
        for m in ((BASE, TAG) if model == TAG else (BASE,)):
            if not step(f"pull {m}", [flm(a.new), "pull", m], 3600):
                print("RESULT FAIL")
                return 1
        ev = ["--server-env", "FLM_LOG_RAW_OUTPUT=1"] + (["--server-env", "INKLING2_DEC_CHECK=1"] if a.arm == "probe" else [])
        ok = press(a.new, out, a.arm, model, "--seconds", "0", "--passes", str(a.diag5), "--only", LONG, *ev,
                   "--dump", j(f"dump_{a.arm}.json"))
        d = json.load(open(j(f"dump_{a.arm}.json"))) if os.path.exists(j(f"dump_{a.arm}.json")) else {}
        ans = [r for p in d.values() for pr in p.values() for r in pr]
        empty = sum(1 for r in ans if not any(json.loads(r)[:3]))
        for f in glob.glob(os.path.join(out, "server-*.log")):
            hits = [l for l in open(f, errors="replace")
                    if l.startswith("DECCHK") or "did not complete" in l or "ERT_CMD_STATE" in l or "continues on the host" in l
                    or "non-finite" in l]
            print(f"\n===== {os.path.basename(f)}: {len(hits)} probe / fallback lines", flush=True)
            for l in hits[:300]:
                print(l.rstrip(), flush=True)
        print(f"\n===== diag5 {a.arm}: {empty} empty of {len(ans)} requests, passes identical: {ok}", flush=True)
        good = empty == 0 and len(ans) > 0
        print("RESULT", "PASS" if good else "FAIL", flush=True)
        return 0 if good else 1

    miss = [f for f in ("verify.xclbin", "inkling2_verify.switches", "dflash2.xclbin")
            if not glob.glob(os.path.join(a.new, "**", FOLDER, f), recursive=True)]
    for p in sorted(glob.glob(os.path.join(a.new, "**", FOLDER, "*"), recursive=True)):
        print(f"  new {p} {os.path.getsize(p)}")
    if miss:
        print("new package lacks", miss, "\nRESULT FAIL")
        return 1
    for m in (BASE, TAG):
        if not step(f"pull {m}", [flm(a.new), "pull", m], 3600):
            print("RESULT FAIL")
            return 1
    if a.diag4:
        # diag2's prompts and answer length (where the empty answers showed), on one runner: the old unlocked aiebu kernel
        # builds, then the fix
        n = ["--seconds", "0", "--passes", str(a.diag4), "--only", LONG, "--server-env", "FLM_LOG_RAW_OUTPUT=1"]
        res, cnt = {}, {}
        for tag, env in (("unlocked", ["INKLING2_BUILD_LOCK=0", "INKLING2_AIEBU=1"]), ("locked", []),):
            ev = [x for e in env for x in ("--server-env", e)]
            res[tag] = press(a.new, out, tag, BASE, *n, *ev, "--dump", j(f"dump_{tag}.json"))
            d = json.load(open(j(f"dump_{tag}.json"))) if os.path.exists(j(f"dump_{tag}.json")) else {}
            ans = [r for p in d.values() for pr in p.values() for r in pr]
            cnt[tag] = (sum(1 for r in ans if not any(json.loads(r)[:3])), len(ans))
        print("\n===== diag4 (empty, requests):", cnt, "passes identical:", res, flush=True)
        ok = res.get("locked", False) and cnt.get("locked", (1, 0))[0] == 0 and cnt.get("locked", (0, 0))[1] > 0
        print("RESULT", "PASS" if ok else "FAIL", flush=True)
        return 0 if ok else 1
    if a.diag3:
        # the diag engine logs the first non-finite value of each prefill stage (NANCHK lines in the server log)
        ok = press(a.new, out, "nan", BASE, "--seconds", "0", "--passes", str(a.diag3), "--only", "text3414,text3433,text3425",
                   "--server-env", "INKLING2_NAN_CHECK=1", "--server-env", "FLM_LOG_RAW_OUTPUT=1", "--dump", j("dump_nan.json"))
        for f in glob.glob(os.path.join(out, "server-*.log")):
            hits = [l for l in open(f, errors="replace") if l.startswith("NANCHK") and "detections so far 0" not in l]
            print(f"\n===== {os.path.basename(f)}: {len(hits)} NANCHK lines", flush=True)
            for l in hits[:200]:
                print(l.rstrip(), flush=True)
        print("RESULT", "PASS" if ok else "FAIL", flush=True)
        return 0 if ok else 1
    if a.diag2:
        # empty-answer study on inkling-2:mini, prompts past the 2048-row SWA ring only: every phase runs, raw output logged
        n = ["--seconds", "0", "--passes", str(a.diag2), "--only", LONG, "--server-env", "FLM_LOG_RAW_OUTPUT=1"]
        res = {}
        for tag, env in (("ctrl", []), ("split0", ["INKLING2_SPLIT=0"]), ("npuattn0", ["INKLING2_NPU_ATTN=0"])):
            ev = [x for e in env for x in ("--server-env", e)]
            res[tag] = press(a.new, out, tag, BASE, *n, *ev, "--dump", j(f"dump_{tag}.json"))
        print("\n===== diag2:", res, flush=True)
        print("RESULT", "PASS" if all(res.values()) else "FAIL", flush=True)
        return 0 if all(res.values()) else 1
    if a.diag:
        # the kill-switch determinism study: every phase runs (no stop at a failure), a.diag passes each, answers dumped
        n = ["--seconds", "0", "--passes", str(a.diag)]
        res = {}
        res["base"] = press(a.new, out, "base", BASE, *n, "--ref-out", j("base.json"), "--dump", j("dump_base.json"))
        for tag, env in (("nospec", ["FLM_DISABLE_SPECULATION=1"]), ("dflash0", ["FLM_DFLASH=0"]),
                         ("nospec-noverify", ["FLM_DISABLE_SPECULATION=1", "INKLING2_NPU_VERIFY=0"])):
            ev = [x for e in env for x in ("--server-env", e)]
            res[tag] = press(a.new, out, tag, TAG, *n, *ev, "--ref-in", j("base.json"), "--expect-identical",
                             "--dump", j(f"dump_{tag}.json"))
        print("\n===== diag:", res, flush=True)
        ok = all(res.values())
        print("RESULT", "PASS" if ok else "FAIL", flush=True)
        return 0 if ok else 1
    ok = press(a.new, out, "base", BASE, "--seconds", "0", "--ref-out", j("base.json"))
    if ok and a.stock:
        ok = press(a.stock, out, "stock-base", BASE, "--seconds", "0", "--ref-in", j("base.json"), "--expect-identical")
    ok = ok and press(a.new, out, "nospec", TAG, "--seconds", "0", "--server-env", "FLM_DISABLE_SPECULATION=1",
                      "--ref-in", j("base.json"), "--expect-identical")
    ok = ok and press(a.new, out, "dflash0", TAG, "--seconds", "0", "--server-env", "FLM_DFLASH=0",
                      "--ref-in", j("base.json"), "--expect-identical")
    ok = ok and press(a.new, out, "spec-cache-off", TAG, off, "--seconds", "120", "--threads", "4",
                      "--ref-in", j("base.json"), "--ref-out", j("spec_off.json"))
    ok = ok and press(a.new, out, "spec-cache-on", TAG, "--seconds", "300", "--threads", "4", "--ref-in", j("base.json"),
                      "--ref-out", j("spec_on.json"), "--switch-model", BASE, "--switch-cycles", "3")
    if ok:
        same = open(j("spec_off.json")).read() == open(j("spec_on.json")).read()
        print(f"\n===== spec cache off vs cache on references: {'identical' if same else 'differ (near-ties; reported)'}",
              flush=True)
        for label, m in (("tag", TAG), ("base", BASE)):
            d = j(f"bench-{label}")
            shutil.rmtree(d, ignore_errors=True)
            os.makedirs(d)
            ok = ok and step(f"bench {m}", [flm(a.new), "bench", m, "-c", "2048", "--bench-iterations", "3"], 2400, cwd=d)
            for f in glob.glob(os.path.join(d, "*.csv")):
                print(open(f).read(), flush=True)
    print("RESULT", "PASS" if ok else "FAIL", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
