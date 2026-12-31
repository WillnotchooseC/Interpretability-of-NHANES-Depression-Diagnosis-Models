"""The paper's decomposition prompts, greedy generation and local SGLang lifecycle."""
from __future__ import annotations

import concurrent.futures
import os
import re
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import List
from data import RUNS

MAX_RETRIES = 3
SYSTEM_PROMPT = (
    "You are a question decomposition assistant. Given a complex question, "
    "break it down into a sequence of simpler sub-questions that can be answered independently. "
    "For each step, provide a clear sub-question and label its type as either 'searching' "
    "(retrieving specific information) or 'aggregation' (combining results from previous steps)."
)

@dataclass
class SubQuestion:
    step_num: int
    description: str
    sub_question: str
    sq_type: str

def parse_output(text: str) -> List[SubQuestion]:
    subs = []
    lines = text.strip().split("\n")
    step_num, desc = 0, ""
    for line in lines:
        line = line.strip()
        if not line:
            continue
        m = re.match(r"Step\s+(\d+):\s*(.+)", line)
        if m:
            step_num, desc = int(m.group(1)), m.group(2).strip()
            continue
        # Matches the literal type keyword only (not `\w+` to end-of-line): under
        # sampling (temperature > 0) the model sometimes glues a stray token
        # directly onto this line with no separator (e.g. "aggregationكُمْ"), and
        # since Python's \w is Unicode-aware, a `(\w+)$` capture would swallow
        # that garbage into the type value and silently fail to match "aggregation".
        m = re.match(r"Sub-question:\s*(.+?)\s*#\s*Type:\s*(searching|aggregation)", line)
        if m:
            subs.append(SubQuestion(step_num, desc, m.group(1).strip(), m.group(2).strip().lower()))
            continue
        m = re.match(r"Sub-question:\s*(.+)", line)
        if m:
            subs.append(SubQuestion(step_num, desc, m.group(1).strip(), "unknown"))
    return subs

def truncate_output(text: str) -> str:
    """
    Truncate generated output to keep only the first valid response.
    Stops at:
      - Replacement character (�) indicating decode garbage
      - A new user/assistant/system turn (model looping)
      - Any non-UTF8 or control characters
    Then finds the last valid '# Type:' line before that point.
    """
    # Step 1: Cut at first garbage marker
    garbage_patterns = ['�', '<|im_start|>', '\x00']
    cut_pos = len(text)
    for pat in garbage_patterns:
        idx = text.find(pat)
        if idx >= 0 and idx < cut_pos:
            cut_pos = idx

    # Also cut at lines starting with "user\n" or "assistant\n" (sglang artifact)
    user_turn = re.search(r'\nuser\n|\n�user\n|\nassistant\n', text)
    if user_turn and user_turn.start() < cut_pos:
        cut_pos = user_turn.start()

    clean_text = text[:cut_pos]
    lines = clean_text.split("\n")

    # Step 2: under sampling (temperature > 0) the model sometimes doesn't
    # stop after a complete decomposition and loops into a second,
    # near-duplicate (or outright different) attempt starting again from
    # "Step 1:". Cut at the first such restart so the selected text is
    # always the model's *first* complete answer, never a looped re-attempt.
    loop_cut_idx = len(lines)
    last_step_num = 0
    for i, line in enumerate(lines):
        m = re.match(r"\s*Step\s+(\d+):", line)
        if m:
            step_num = int(m.group(1))
            if step_num <= last_step_num:
                loop_cut_idx = i
                break
            last_step_num = step_num
    lines = lines[:loop_cut_idx]

    # Step 3: find last valid # Type: line in the (now loop-free) portion
    last_valid_idx = -1
    for i, line in enumerate(lines):
        if re.search(r"#\s*Type:\s*(searching|aggregation)", line.strip()):
            last_valid_idx = i

    if last_valid_idx >= 0:
        return "\n".join(lines[:last_valid_idx + 1]).strip()

    # Fallback
    return "\n".join(lines).strip()
SGLANG_TIMEOUT = 300
SGLANG_PORT = 30000

def launch_sglang_server(model_path, lora_paths=None, port=SGLANG_PORT, dtype="bfloat16"):
    """
    Launch sglang server as a subprocess.
    Returns the process handle (call .terminate() to stop).
    """
    import subprocess
    import sys
    import requests

    # Refuse to silently "reuse" a server that is already up on this port: the
    # health poll below would return in ~1s and, if it serves a different model,
    # every request of this run would go to the wrong model. (Happened
    # 2026-09-12 when a previous server survived terminate() -- see
    # shutdown_sglang_server.) Callers that want to reuse a server pass its URL
    # explicitly instead of calling this.
    try:
        info = requests.get(f"http://localhost:{port}/get_model_info", timeout=3).json()
        raise RuntimeError(
            f"port {port} already has an SGLang server up (serving "
            f"{info.get('model_path')}); kill it first "
            f"before launching {model_path}")
    except requests.RequestException:
        pass  # nothing listening -> launch

    # sys.executable, NOT "python": on Lightning Studios "python" can resolve to
    # the /commands/python bash wrapper, which runs the interpreter as a child
    # (not exec), so terminate() would only kill the wrapper and orphan the server.
    cmd = [
        sys.executable, "-m", "sglang.launch_server",
        "--model-path", model_path,
        "--port", str(port),
        "--dtype", dtype,
        "--host", "127.0.0.1",
    ]
    if lora_paths:
        cmd.append("--lora-paths")
        for name, path in lora_paths.items():
            cmd.append(f"{name}={path}")

    print(f"  Launching sglang server...")
    print(f"  Command: {' '.join(cmd)}")

    # Redirect to a real file, NOT subprocess.PIPE: nothing drains the pipe once
    # the server is up, so after ~64KB of SGLang logging the server blocks on its
    # own writes and freezes (0% GPU, every request times out). Same fix as
    # few_shot_cypher.launch_sglang_server.
    RUNS.mkdir(exist_ok=True)
    log_path = RUNS / f"sglang_{port}.log"
    log_file = open(log_path, "w")
    process = subprocess.Popen(
        cmd,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,  # own process group -> shutdown can kill scheduler/detokenizer too
    )

    # Wait for server to be ready
    url = f"http://localhost:{port}/health"
    max_wait = 900  # cold model load on an L4 can exceed 300s
    start = time.time()

    print(f"  Waiting for server to start (max {max_wait}s)... (log: {log_path})")
    while time.time() - start < max_wait:
        try:
            resp = requests.get(url, timeout=3)
            if resp.status_code == 200:
                print(f"  Server ready! (took {time.time()-start:.0f}s)")
                return process
        except Exception:
            pass

        # Check if process died
        if process.poll() is not None:
            with open(log_path) as f:
                output = f.read()
            print(f"  ERROR: sglang server exited with code {process.returncode}")
            print(f"  Output:\n{output[-2000:]}")
            return None

        time.sleep(3)

    print(f"  ERROR: Server did not start within {max_wait}s")
    shutdown_sglang_server(process)
    return None

def shutdown_sglang_server(process):
    """Gracefully shutdown sglang server."""
    if process and process.poll() is None:
        import signal
        print(f"  Shutting down sglang server...")
        # Signal the whole process group: SGLang forks sglang::scheduler /
        # sglang::detokenizer children, and a wrapper shell may sit above python.
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            process.terminate()
        try:
            process.wait(timeout=15)
        except Exception:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                process.kill()
            process.wait(timeout=10)
        print(f"  Server stopped.")

def run_inference_sglang_batch(sglang_url, test_data, max_workers=16):
    import requests
    print(f"  Test samples: {len(test_data)}")

    def infer_one(idx_sample):
        idx, sample = idx_sample
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": sample["input"]},
        ]
        payload = {
            "model": "default",
            "messages": messages,
            "max_tokens": 512,
            "temperature": 0,
            "top_p": 1.0,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        for attempt in range(MAX_RETRIES):
            try:
                resp = requests.post(
                    f"{sglang_url}/v1/chat/completions",
                    json=payload,
                    timeout=SGLANG_TIMEOUT,
                )
                resp.raise_for_status()
                pred_raw = resp.json()["choices"][0]["message"]["content"]
                return idx, pred_raw
            except Exception as e:
                if attempt < MAX_RETRIES - 1:
                    time.sleep(1)
                else:
                    print(f"    [{idx}] failed: {e}")
        return idx, ""

    t_start = time.time()
    results = [None] * len(test_data)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = executor.map(infer_one, enumerate(test_data))
        for idx, pred_raw in futures:
            results[idx] = {
                "input": test_data[idx]["input"],

                "prediction_raw": pred_raw,
            }
    elapsed = time.time() - t_start
    print(f"  Done! {len(results)} samples in {elapsed:.1f}s ({len(results)/elapsed:.1f} samples/s)")
    return results


@contextmanager
def server(model):
    proc = launch_sglang_server(model_path=str(model))
    if proc is None:
        raise RuntimeError("Local SGLang server did not start.")
    try:
        yield f"http://127.0.0.1:{SGLANG_PORT}"
    finally:
        shutdown_sglang_server(proc)
