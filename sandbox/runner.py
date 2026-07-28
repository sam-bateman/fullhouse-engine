"""
Fullhouse Bot Runner — executes inside the Docker sandbox (or directly under
Python locally for dev). Loads /bot/bot.py, reads game states from stdin,
writes actions to stdout. All communication is newline-delimited JSON.

Cross-platform note
-------------------
We used to enforce the 2 s/decision timeout with signal.SIGALRM, which is
Unix-only. On Windows that crashed at module load. Now we run decide() on
a worker thread and wait on an Event with timeout. Same per-call deadline
behaviour, works identically on Linux / macOS / Windows. The only caveat
is that Python can't actually kill a thread mid-execution — so a bot stuck
in a tight C-extension loop will continue computing in the background
until it finishes or the container is OOM-killed. We handle that case by
emitting fold immediately on timeout and moving on; the stuck thread is
daemon-flagged so it dies with the process. We never run two decide()
calls concurrently, though: if the timed-out call is still running when
the next request arrives, we fold that request too ("busy") instead of
racing two calls against the bot's module globals.
"""

import sys
import json
import importlib.util
import traceback
import threading
import os

BOT_PATH        = os.environ.get("BOT_PATH", "/bot/bot.py")
TIMEOUT         = int(os.environ.get("ACTION_TIMEOUT", "2"))
WARMUP_TIMEOUT  = int(os.environ.get("WARMUP_TIMEOUT", "30"))


def load_bot(path: str):
    spec   = importlib.util.spec_from_file_location("bot", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "decide"):
        raise AttributeError("bot.py must define a decide() function")
    return module


def emit(obj: dict):
    print(json.dumps(obj), flush=True)


class _BotTimeout(Exception):
    """Raised when decide() misses its deadline. Carries the still-running
    worker thread so the caller can make sure it has finished before the
    next decide() call — two concurrent calls would race on the bot's
    module globals (opponent models, caches, etc.)."""

    def __init__(self, thread=None):
        super().__init__()
        self.thread = thread


class _BotBusy(Exception):
    """Raised when a previous timed-out decide() is *still* running when the
    next request arrives. We fold without invoking decide() again rather
    than run two calls concurrently."""


def _call_with_timeout(fn, arg, timeout_s):
    """Run fn(arg) on a worker thread and wait up to timeout_s for it to
    finish. Returns the result, or raises _BotTimeout. Re-raises any
    exception fn raised. Cross-platform — no signals."""
    box = {"value": None, "error": None}
    done = threading.Event()

    def _worker():
        try:
            box["value"] = fn(arg)
        except BaseException as e:   # bots can raise anything
            box["error"] = e
        finally:
            done.set()

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    if not done.wait(timeout_s):
        # Thread may keep running (Python can't preempt) but we move on.
        # daemon=True ensures it dies with the process. The caller must
        # not start another decide() until this thread has finished.
        raise _BotTimeout(thread=t)
    if box["error"] is not None:
        raise box["error"]
    return box["value"]


def main():
    try:
        bot = load_bot(BOT_PATH)
    except Exception as e:
        sys.stderr.write(f"[runner] LOAD ERROR: {e}\n")
        # Drain stdin so the parent doesn't deadlock on a write.
        for _ in sys.stdin:
            emit({"action": "fold", "error": "load_failed"})
        return

    # Worker thread from the most recent timed-out decide(), if it hasn't
    # finished yet. We refuse to overlap decide() calls: bots keep state in
    # module globals, and two concurrent calls silently corrupt it.
    stale_thread = None

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            state = json.loads(line)
        except json.JSONDecodeError as e:
            sys.stderr.write(f"[runner] BAD JSON: {e}\n")
            emit({"action": "fold", "error": "bad_json"})
            continue

        # Warm-up: one-shot call before hand 1 with a longer budget so bots
        # loading CFR blueprints / NN weights don't get killed at 2 s.
        # We don't penalise warmup errors — failure here just means hand 1
        # will run with whatever's loaded.
        is_warmup = state.get("type") == "warmup"
        budget = WARMUP_TIMEOUT if is_warmup else TIMEOUT

        try:
            if stale_thread is not None:
                # Give the stale call a short grace period to wrap up, then
                # fold this action rather than start a concurrent decide().
                stale_thread.join(0.1)
                if stale_thread.is_alive():
                    raise _BotBusy()
                stale_thread = None

            action = _call_with_timeout(bot.decide, state, budget)
            if is_warmup:
                emit({"ok": True})
                continue
            if not isinstance(action, dict) or "action" not in action:
                raise ValueError("decide() must return dict with 'action' key")
            emit(action)
        except _BotBusy:
            if is_warmup:
                sys.stderr.write("[runner] WARMUP SKIPPED (previous call still running)\n")
                emit({"ok": False, "error": "busy"})
                continue
            sys.stderr.write("[runner] BUSY (previous timed-out call still running)\n")
            emit({"action": "fold", "error": "busy"})
        except _BotTimeout as e:
            stale_thread = e.thread
            if is_warmup:
                sys.stderr.write("[runner] WARMUP TIMEOUT\n")
                emit({"ok": False, "error": "warmup_timeout"})
                continue
            sys.stderr.write("[runner] TIMEOUT\n")
            emit({"action": "fold", "error": "timeout"})
        except Exception:
            if is_warmup:
                sys.stderr.write(f"[runner] WARMUP EXCEPTION:\n{traceback.format_exc()}\n")
                emit({"ok": False, "error": "warmup_exception"})
                continue
            sys.stderr.write(f"[runner] BOT EXCEPTION:\n{traceback.format_exc()}\n")
            emit({"action": "fold", "error": "exception"})


if __name__ == "__main__":
    main()
