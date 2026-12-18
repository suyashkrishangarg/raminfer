#!/usr/bin/env python3
"""Alternating A/B benchmark: raminfer against a reference engine, same model, same settings.

The model may be a `.packed` file (unpacked to a temporary GGUF for llama.cpp, then deleted) or a `.gguf`
file (used directly by both engines). Runs alternate ABBA so thermal drift and background load cancel; the
report shows median and spread, never a cherry-picked best run.

Thermal guard: on Windows the script reads the CPU performance counter (PDH, no subprocess) before every
run and waits until the cores are back at their cool frequency. Each run records the frequency before and
after, so a throttled number is visible in the JSON instead of silently becoming the result. Nothing is ever
run in parallel - a second process streaming DRAM invalidates both numbers.

Examples:
    python scripts/bench_ab.py --model models/Qwen3.5-0.8B-Q8_0.packed --pp 512 --tg 128 --runs 3 --threads 4
    python scripts/bench_ab.py --model models/Qwen3.5-4B-Q4_K_M.packed --runs 3 --gpu cuda --append-md
    python scripts/bench_ab.py --ollama-model qwen2.5:0.5b --ollama-model-tokens 128
    python scripts/bench_ab.py --model model.gguf --engine "strata=strata bench -m {gguf} -p 512 -n 128"

Exit code is 0 only when every requested engine produced every requested measurement.
"""
import argparse
import ctypes
import json
import os
import platform
import re
import shlex
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone

# --------------------------------------------------------------------------------------------------------------------
# Console + host
# --------------------------------------------------------------------------------------------------------------------


def utf8_stdio():
    """Windows consoles default to cp1252 and explode on the report's arrows and +- signs."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def run(cmd, timeout):
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          encoding="utf-8", errors="replace", timeout=timeout)
    return proc.returncode, proc.stdout


def cpu_name():
    try:
        import winreg
        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                             r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        value, _ = winreg.QueryValueEx(key, "ProcessorNameString")
        return " ".join(str(value).split())
    except (ImportError, OSError):
        return platform.processor() or platform.machine() or "unknown"


def power_plan():
    if platform.system() != "Windows":
        return None
    try:
        rc, out = run(["powercfg", "/getactivescheme"], 10)
        if rc == 0 and "(" in out and ")" in out:
            return out[out.rindex("(") + 1:out.rindex(")")].strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def git_commit(root):
    try:
        rc, out = run(["git", "-C", root, "rev-parse", "--short", "HEAD"], 10)
        return out.strip() if rc == 0 else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


# --------------------------------------------------------------------------------------------------------------------
# Thermal guard: PDH "\Processor Information(_Total)\% Processor Performance"
# --------------------------------------------------------------------------------------------------------------------

PDH_FMT_DOUBLE = 0x00000200
PDH_MORE_DATA = 0x800007D2


class _PdhValue(ctypes.Structure):
    _fields_ = [("status", ctypes.c_ulong), ("value", ctypes.c_double)]


class _FileTime(ctypes.Structure):
    _fields_ = [("low", ctypes.c_uint32), ("high", ctypes.c_uint32)]


def _system_times():
    """Return (idle, kernel, user) 100ns ticks via kernel32!GetSystemTimes (Windows only)."""
    idle, kernel, user = _FileTime(), _FileTime(), _FileTime()
    if not ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
        return None
    return ((idle.high << 32) | idle.low,
            (kernel.high << 32) | kernel.low,
            (user.high << 32) | user.low)


class ThermalMonitor:
    """Clock (percent of nominal base via PDH) and exact total CPU busy (via GetSystemTimes).

    A hybrid part can report single-shot clock spikes far above any real clock, so clock is the median of
    three reads and anything above `CLOCK_CEILING` is discarded. Total busy uses `GetSystemTimes`, which
    agrees with Task Manager on hybrid Windows 11 builds where legacy PDH `% Processor Time` can over-report.
    """

    CLOCK_CEILING = 350.0

    def __init__(self):
        self.query = ctypes.c_void_p()
        self.clock = ctypes.c_void_p()
        self.pdh = None
        self.has_sys_times = (platform.system() == "Windows")
        if platform.system() != "Windows":
            return
        try:
            self.pdh = ctypes.WinDLL("pdh.dll")
            if self.pdh.PdhOpenQueryW(None, ctypes.c_size_t(0), ctypes.byref(self.query)) != 0:
                self.pdh = None
                return
            handle = ctypes.c_void_p()
            path = r"\Processor Information(_Total)\% Processor Performance"
            if self.pdh.PdhAddEnglishCounterW(self.query, path, ctypes.c_size_t(0),
                                              ctypes.byref(handle)) != 0:
                self.pdh = None
                return
            self.clock = handle
            self._read_clock(prime=True)  # rate counters need a baseline sample
        except (OSError, AttributeError):
            self.pdh = None

    def _read_clock(self, prime=False):
        if self.pdh is None:
            return None
        if self.pdh.PdhCollectQueryData(self.query) != 0:
            return None
        if prime:
            time.sleep(0.2)
            return None
        value = _PdhValue()
        if self.pdh.PdhGetFormattedCounterValue(self.clock, PDH_FMT_DOUBLE, None,
                                                ctypes.byref(value)) != 0:
            return None
        return float(value.value)

    def sample(self):
        """Clock percent (median of three, spikes dropped) and CPU busy percent over ~0.35s."""
        t0 = _system_times() if self.has_sys_times else None
        clock_reads = []
        for _ in range(3):
            clock = self._read_clock()
            if clock is not None and clock <= self.CLOCK_CEILING:
                clock_reads.append(clock)
            time.sleep(0.12)
        busy = None
        if t0 is not None:
            t1 = _system_times()
            if t1 is not None:
                di = t1[0] - t0[0]
                total = (t1[1] - t0[1]) + (t1[2] - t0[2])
                if total > 0:
                    busy = max(0.0, min(100.0, 100.0 * (1.0 - di / total)))
        return (statistics.median(clock_reads) if clock_reads else None), busy

    def close(self):
        if self.pdh is not None:
            try:
                self.pdh.PdhCloseQuery(self.query)
            except (OSError, AttributeError):
                pass
            self.pdh = None


class ThermalGuard:
    """Hold every run until the cores are back near the best clock seen, and nothing else is using the CPU.

    An absolute clock threshold cannot work: the counter reads ~216% of nominal while boosting, and a
    thermally constrained laptop sits near 135-165% under load. So the guard calibrates against the session
    peak. The busy gate matters just as much - a background `cargo build` halves every number and turns the
    spread into noise.
    """

    def __init__(self, monitor, cool_fraction, max_wait, max_busy, quiet_samples):
        self.monitor = monitor
        self.cool_fraction = cool_fraction
        self.max_wait = max_wait
        self.max_busy = max_busy
        self.quiet_samples = quiet_samples
        self.peak = 0.0
        self.waits = 0
        self.max_wait_hit = 0
        self.busy_at_start = []

    def wait(self):
        """Block until the cores are cool and the machine is quiet. Returns (samples, waited_s)."""
        if self.monitor.pdh is None:
            return [], 0.0
        started = time.time()
        samples = []
        quiet = 0
        while time.time() - started < self.max_wait:
            clock, busy = self.monitor.sample()
            if clock is None:
                return samples, round(time.time() - started, 2)
            # Calibrate peak strictly from quiet samples: on hybrid CPUs SpeedShift boosts higher under
            # load than at idle, so a busy spike would poison the idle target and wait until max_wait.
            busy_ok = (busy is None) or (busy <= self.max_busy)
            if busy_ok:
                self.peak = max(self.peak, clock)
            samples.append((round(clock, 1), round(busy, 1) if busy is not None else None))
            clock_ok = (self.cool_fraction <= 0.0) or (self.peak == 0.0) or (clock >= self.peak * self.cool_fraction)
            quiet = quiet + 1 if (clock_ok and busy_ok) else 0
            if quiet >= self.quiet_samples:
                if samples:
                    self.waits += 1
                self.busy_at_start.append(samples[-1])
                return samples, round(time.time() - started, 2)
            time.sleep(1.0)
        self.max_wait_hit += 1
        return samples, round(time.time() - started, 2)


# --------------------------------------------------------------------------------------------------------------------
# Engines
# --------------------------------------------------------------------------------------------------------------------


def parse_raminfer(text):
    out = {}
    for line in text.splitlines():
        m = re.match(r"\s*(pp|tg)(\d+)(?:\s*@\s*d\d+)?\s*:\s*([0-9.]+)", line)
        if m:
            out[m.group(1)] = float(m.group(3))
    return out


def parse_generic(text):
    """Any engine that prints 'pp512: 123.4' / 'tg128 45.6 t/s' / 'eval rate: 12.3 tokens/s'."""
    out = parse_raminfer(text)
    if out:
        return out
    for line in text.splitlines():
        m = re.search(r"\b(pp|tg)\s*=?\s*(\d+)\s*[:=]\s*([0-9.]+)", line, re.I)
        if m:
            out[m.group(1).lower()] = float(m.group(3))
            continue
        m = re.search(r"([0-9.]+)\s*(?:tokens?|tok)\s*/\s*s", line, re.I)
        if m and "tg" not in out:
            out["tg"] = float(m.group(1))
    return out


def llama_rows(text):
    try:
        return json.loads(text[text.index("["):])
    except (ValueError, KeyError):
        return []


def ollama_measure(host, model, prompt_tokens, gen_tokens, ctx, timeout):
    """Measure through the daemon's own counters: no parsing of console output, exact ns timings."""
    import urllib.error
    import urllib.request

    payload = {
        "model": model,
        "prompt": "The quick brown fox " * max(1, prompt_tokens // 4),
        "stream": False,
        "options": {"num_predict": gen_tokens, "num_ctx": ctx, "temperature": 0.0},
    }
    request = urllib.request.Request(f"{host.rstrip('/')}/api/generate",
                                     data=json.dumps(payload).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = json.loads(response.read().decode("utf-8"))
    out = {}
    for metric, count_key, time_key in (("pp", "prompt_eval_count", "prompt_eval_duration"),
                                        ("tg", "eval_count", "eval_duration")):
        count = body.get(count_key) or 0
        duration = body.get(time_key) or 0
        if count and duration:
            out[metric] = count / (duration / 1e9)
    return out, body


def summarize(values):
    if not values:
        return None
    return {"median": statistics.median(values), "mean": statistics.fmean(values),
            "stddev": statistics.stdev(values) if len(values) > 1 else 0.0, "runs": values}


# --------------------------------------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------------------------------------


def markdown(report):
    cfg = report["config"]
    lines = [f"### {report['timestamp'][:10]} - {os.path.basename(cfg['model'])} on {report['host']['cpu']}",
             "",
             "| Workload | " + " | ".join(report["order"]) + " | Best delta |",
             "|---|" + "---:|" * (len(report["order"]) + 1)]
    for metric, n in (("pp", cfg["pp"]), ("tg", cfg["tg"])):
        if n <= 0:
            continue
        cells, medians = [], {}
        for name in report["order"]:
            result = report["results"][name][metric]
            if not result:
                cells.append("not measured")
                continue
            medians[name] = result["median"]
            cells.append(f"{result['median']:.2f} ± {result['stddev']:.2f} t/s")
        delta = "-"
        if "raminfer" in medians:
            rivals = {k: v for k, v in medians.items() if k != "raminfer" and v}
            if rivals:
                ref = max(rivals.values())
                delta = f"{(medians['raminfer'] - ref) / ref * 100:+.1f}%"
        lines.append(f"| {metric}{n} | " + " | ".join(cells) + f" | {delta} |")
    guard = report["thermal"]
    if guard.get("enabled"):
        if guard["cool_fraction"] > 0:
            guard_note = (f"each run starts within {int(guard['cool_fraction'] * 100)}% of the "
                          f"{guard['peak_clock_percent']:.0f}% peak clock and under {guard['max_busy']:.0f}% "
                          f"foreign CPU load")
        else:
            guard_note = f"clock guard disabled; busy limit {guard['max_busy']:.0f}%"
    else:
        guard_note = "unavailable"
    lines += ["",
              f"Threads: {cfg['threads']} · GPU: {cfg['raminfer_gpu']} · runs: {cfg['runs']} · "
              f"cooldown: {cfg['cooldown']}s · thermal guard: {guard_note}",
              f"Commit `{report['repo']['git']}` · power plan: {report['host'].get('power_plan') or 'unknown'}"]
    if report["skipped"]:
        lines.append("Skipped engines: " + ", ".join(f"{k} ({v})" for k, v in report["skipped"].items()))
    if report["errors"]:
        lines.append("Errors: " + "; ".join(report["errors"]))
    return "\n".join(lines) + "\n"


def append_markdown(path, section):
    existing = ""
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            existing = f.read().rstrip() + "\n\n"
    else:
        existing = ("# Benchmarks\n\n"
                    "Every table below is produced by `scripts/bench_ab.py`: alternating ABBA runs on one model file,\n"
                    "median and spread, thermal guard active. Vendor numbers are labelled as vendor numbers.\n\n")
    with open(path, "w", encoding="utf-8") as f:
        f.write(existing + section)


# --------------------------------------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------------------------------------


def main():
    utf8_stdio()
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    exe = "raminfer.exe" if os.name == "nt" else "raminfer"
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="", help=".packed or .gguf model (needed by raminfer and llama.cpp)")
    ap.add_argument("--raminfer", default=os.path.join(here, "build", exe))
    ap.add_argument("--llama", default=os.path.join(here, "tools", "prism_cpu",
                                                    "llama-bench.exe" if os.name == "nt" else "llama-bench"))
    ap.add_argument("--engine", action="append", default=[],
                    help='extra engine as name=command, placeholders {gguf} {model}; repeatable')
    ap.add_argument("--ollama-host", default="http://127.0.0.1:11434")
    ap.add_argument("--ollama-model", default="", help="Ollama tag to measure (must already be pulled)")
    ap.add_argument("--pp", type=int, default=512, help="prompt tokens (0 = skip)")
    ap.add_argument("--tg", type=int, default=128, help="generated tokens (0 = skip)")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--threads", type=int, default=0, help="0 = each engine's default")
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--gpu", default="off", choices=["off", "auto", "cuda", "vk"], help="raminfer backend")
    ap.add_argument("--ngl", type=int, default=0, help="llama.cpp layers on GPU (0 = CPU)")
    ap.add_argument("--cooldown", type=float, default=5.0, help="seconds between runs")
    ap.add_argument("--cool-fraction", type=float, default=0.90,
                    help="wait until the cores are within this fraction of the session peak clock (0 = disable)")
    ap.add_argument("--cool-max", type=float, default=60.0, help="max seconds to wait for a cool core")
    ap.add_argument("--max-busy", type=float, default=12.0,
                    help="refuse to measure while other processes use more than this %% of the CPU")
    ap.add_argument("--force", action="store_true", help="measure even if the machine is busy")
    ap.add_argument("--timeout", type=int, default=3600, help="seconds per engine run")
    ap.add_argument("--out", default="", help="JSON path (default: benchmarks/ab-<timestamp>.json)")
    ap.add_argument("--md", default="", help="Markdown path (default: alongside the JSON)")
    ap.add_argument("--append-md", action="store_true", help="append the section to BENCHMARKS.md")
    args = ap.parse_args()

    if args.runs < 1:
        ap.error("--runs must be at least 1")
    if args.pp <= 0 and args.tg <= 0:
        ap.error("set --pp or --tg")
    if not os.path.isfile(args.raminfer):
        ap.error(f"raminfer not found: {args.raminfer}")
    if args.model and not os.path.isfile(args.model):
        ap.error(f"model not found: {args.model}")
    if not args.model and not args.ollama_model and not args.engine:
        ap.error("nothing to measure")

    # --- preflight: refuse to measure on a busy machine ---------------------------------------------------------
    probe = ThermalMonitor()
    busy = probe.sample()[1]
    probe.close()
    busy_note = f"{busy:.0f}%" if busy is not None else "unavailable"
    print(f"host: {cpu_name()} | power plan: {power_plan() or 'unknown'} | other CPU load: {busy_note}",
          flush=True)
    if busy is not None and busy > args.max_busy and not args.force:
        print(f"\nrefusing to measure: other processes are using {busy:.0f}% of the CPU "
              f"(limit {args.max_busy:.0f}%).\nWait for the build/test to finish, or pass --force to "
              f"record a contaminated run.", file=sys.stderr)
        return 2

    # --- model prep ---------------------------------------------------------------------------------------------
    tmpdir = None
    gguf = os.path.abspath(args.model) if args.model else ""
    if gguf.lower().endswith(".packed"):
        tmpdir = tempfile.mkdtemp(prefix="raminfer-ab-")
        gguf = os.path.join(tmpdir, "model.gguf")
        print(f"unpacking {args.model} -> {gguf}", flush=True)
        rc, out = run([args.raminfer, "unpack", os.path.abspath(args.model), gguf], args.timeout)
        if rc != 0 or not os.path.isfile(gguf):
            print(out, file=sys.stderr)
            sys.exit("unpack failed")

    # --- engine commands ----------------------------------------------------------------------------------------
    commands = {}   # name -> list[str]
    skipped = {}
    if args.model:
        ram = [args.raminfer, "bench", "-m", os.path.abspath(args.model), "-p", str(args.pp), "-n", str(args.tg),
               "-r", "1", "--gpu", args.gpu, "--ctx", str(args.ctx)]
        if args.threads:
            ram += ["-t", str(args.threads)]
        commands["raminfer"] = ram
    if args.model:
        if os.path.isfile(args.llama):
            llama = [args.llama, "-m", gguf, "-p", str(args.pp), "-n", str(args.tg), "-r", "1",
                     "-ngl", str(args.ngl), "-o", "json"]
            if args.threads:
                llama += ["-t", str(args.threads)]
            commands["llama.cpp"] = llama
        else:
            skipped["llama.cpp"] = f"binary not found at {args.llama}"
    if args.ollama_model:
        try:
            import urllib.request
            with urllib.request.urlopen(f"{args.ollama_host.rstrip('/')}/api/tags", timeout=5) as response:
                response.read()
            commands["ollama"] = ["ollama-api", args.ollama_model]
        except Exception as exc:  # daemon absent or port closed
            skipped["ollama"] = f"daemon unreachable at {args.ollama_host} ({type(exc).__name__})"
    for spec in args.engine:
        if "=" not in spec:
            ap.error(f"--engine needs name=command, got {spec!r}")
        name, template = spec.split("=", 1)
        formatted = template.format(gguf=gguf, model=os.path.abspath(args.model) if args.model else "")
        argv = [part.strip('"') for part in shlex.split(formatted, posix=(os.name != "nt"))]
        commands[name] = argv

    if not commands:
        print("nothing runnable; skipped: " + json.dumps(skipped, indent=2), file=sys.stderr)
        if tmpdir:
            try:
                os.remove(gguf)
                os.rmdir(tmpdir)
            except OSError:
                pass
        return 1
    order = list(commands)
    for name, cmd in commands.items():
        print(f"{name:<10} {' '.join(cmd)}", flush=True)

    # --- measurement --------------------------------------------------------------------------------------------
    monitor = ThermalMonitor()
    guard = ThermalGuard(monitor, args.cool_fraction, args.cool_max, args.max_busy, quiet_samples=2)
    results = {name: {"pp": [], "tg": []} for name in order}
    thermal_runs = []
    errors = []
    aborted = ""

    try:
        for i in range(args.runs):
            pair = list(commands.items())
            if i % 2:
                pair.reverse()  # ABBA
            for name, cmd in pair:
                waited, waited_s = guard.wait()
                before, busy_before = waited[-1] if waited else monitor.sample()
                if busy_before is not None and busy_before > args.max_busy and not args.force:
                    aborted = (f"run {i + 1}/{args.runs} ({name}) aborted: other processes at "
                               f"{busy_before:.0f}% CPU after waiting {waited_s:.1f}s")
                    print("\n" + aborted, file=sys.stderr)
                    raise SystemExit(2)
                print(f"run {i + 1}/{args.runs}: {name} (clock {before:.0f}%)..." if before is not None
                      else f"run {i + 1}/{args.runs}: {name}...", flush=True)
                started = time.time()
                try:
                    if cmd[0] == "ollama-api":
                        got, body = ollama_measure(args.ollama_host, cmd[1], args.pp, args.tg, args.ctx,
                                                   args.timeout)
                    else:
                        rc, out = run(cmd, args.timeout)
                        if rc != 0:
                            errors.append(f"{name} run {i + 1} exited {rc}")
                            print(out, file=sys.stderr)
                            continue
                        if name == "llama.cpp":
                            got = {}
                            for row in llama_rows(out):
                                if row.get("n_prompt", 0) > 0:
                                    got["pp"] = float(row.get("avg_ts", 0.0))
                                if row.get("n_gen", 0) > 0:
                                    got["tg"] = float(row.get("avg_ts", 0.0))
                        elif name == "raminfer":
                            got = parse_raminfer(out)
                        else:
                            got = parse_generic(out)
                except subprocess.TimeoutExpired:
                    errors.append(f"{name} run {i + 1} timed out after {args.timeout}s")
                    continue
                except Exception as exc:  # network/HTTP/JSON
                    errors.append(f"{name} run {i + 1} failed: {type(exc).__name__}: {exc}")
                    continue
                after, _ = monitor.sample()
                thermal_runs.append({"run": i + 1, "engine": name, "clock_before": before,
                                     "clock_after": after, "busy_before": busy_before,
                                     "waited_s": waited_s, "elapsed_s": round(time.time() - started, 2)})
                for metric, n in (("pp", args.pp), ("tg", args.tg)):
                    if n <= 0:
                        continue
                    if got.get(metric, 0) > 0:
                        results[name][metric].append(got[metric])
                    else:
                        errors.append(f"{name} run {i + 1}: no {metric} measurement")
                measured = " ".join(f"{k}={v:.2f}" for k, v in sorted(got.items()))
                print(f"    {measured}" + (f"  (clock after {after:.0f}%)" if after is not None else ""))
                time.sleep(args.cooldown)
    finally:
        monitor.close()
        if tmpdir:
            try:
                if os.path.exists(gguf):
                    os.remove(gguf)
                os.rmdir(tmpdir)
            except OSError:
                pass

    thermal_enabled = any(s.get("clock_before") is not None for s in thermal_runs)
    report = {
        "format": "raminfer-ab-v1",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "host": {"system": platform.system(), "release": platform.release(), "machine": platform.machine(),
                 "cpu": cpu_name(), "logical_cpus": os.cpu_count(), "python": platform.python_version(),
                 "power_plan": power_plan()},
        "repo": {"git": git_commit(here)},
        "config": {"model": os.path.abspath(args.model) if args.model else "", "pp": args.pp, "tg": args.tg,
                   "runs": args.runs, "threads": args.threads or "engine default", "ctx": args.ctx,
                   "raminfer_gpu": args.gpu, "llama_ngl": args.ngl, "cooldown": args.cooldown},
        "order": order,
        "thermal": {"enabled": thermal_enabled, "cool_fraction": args.cool_fraction,
                    "cool_max": args.cool_max, "max_busy": args.max_busy,
                    "peak_clock_percent": round(guard.peak, 1),
                    "guard_waits": guard.waits, "guard_max_wait_hit": guard.max_wait_hit,
                    "samples": thermal_runs},
        "results": {name: {m: summarize(v) for m, v in metrics.items()} for name, metrics in results.items()},
        "skipped": skipped,
        "errors": errors,
    }

    out_path = args.out or os.path.join(here, "benchmarks", f"ab-{datetime.now().strftime('%Y%m%d-%H%M%S')}.json")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")

    section = markdown(report)
    print("\n" + section)
    md_path = args.md or os.path.splitext(out_path)[0] + ".md"
    if os.path.abspath(md_path) != os.path.abspath(out_path):
        os.makedirs(os.path.dirname(os.path.abspath(md_path)), exist_ok=True)
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(section)
    if args.append_md:
        append_markdown(os.path.join(here, "BENCHMARKS.md"), section)
    print(f"JSON: {out_path}")

    if errors:
        print("\nErrors:", file=sys.stderr)
        for error in errors:
            print("  " + error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
