"""Vesper model worker: one process, one model, line-delimited JSON over stdio.

Protocol (stdin, one JSON object per line):
  {"id": 7, "messages": [...], "max_tokens": 256, "temperature": 0.2, "top_p": 0.9, "tools": [...]}
  {"cancel": 7}                      # stop generation 7 early (client went away)

Protocol (stdout, one JSON object per line; every frame of a request echoes its "id"):
  {"ready": true}                    # once, after the model is loaded
  {"id": 7, "start": true, "input_tokens": 123}
  {"id": 7, "delta": "text"}         # zero or more
  {"id": 7, "done": true, "completion_tokens": 42, "cancelled": false}
  {"id": 7, "error": "...", "done": true}

stdout carries protocol frames only; logs go to stderr.
"""

import json
import os
import queue
import sys
import threading
import traceback
from pathlib import Path

# The Rust parent reads stdout as UTF-8; on Windows the default pipe encoding is
# the ANSI code page (e.g. cp936), which would corrupt non-ASCII text.
for _stream in (sys.stdin, sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

from chat_format import (  # noqa: E402  (must run after stdio reconfiguration)
    default_model_dir,
    normalize_messages,
    normalize_tools,
    setup_hf_home,
)

setup_hf_home()
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
# Transformers 5.x downloads optional CUDA "hub kernels" (e.g. liger-kernels) at load
# time; a flaky/blocked hub turns that into a hard startup failure. The cached weights
# are enough, so default to the built-in kernels. Set USE_HUB_KERNELS=YES to opt back in.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import torch  # noqa: E402
from peft import PeftModel  # noqa: E402
from transformers import (  # noqa: E402
    AutoModelForCausalLM,
    AutoTokenizer,
    StoppingCriteria,
    StoppingCriteriaList,
    TextIteratorStreamer,
)

# Re-exported for test_inference_worker.py and older callers.
__all__ = ["normalize_messages", "normalize_tools", "generate", "main"]

_emit_lock = threading.Lock()


def emit(payload):
    line = json.dumps(payload, ensure_ascii=False) + "\n"
    with _emit_lock:
        sys.stdout.write(line)
        sys.stdout.flush()


def load_model():
    model_id = os.environ.get(
        "VESPER_BASE_MODEL", "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    )
    adapter_path = Path(
        os.environ.get("VESPER_ADAPTER", str(default_model_dir() / "vesper-code"))
    )

    tokenizer = AutoTokenizer.from_pretrained(
        adapter_path,
        trust_remote_code=True,
    )
    use_cuda = torch.cuda.is_available()
    use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
    dtype = (
        torch.bfloat16
        if use_bf16
        else torch.float16
        if use_cuda
        else torch.float32
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        trust_remote_code=True,
        dtype=dtype,
        device_map="auto",
    )
    model = PeftModel.from_pretrained(base_model, adapter_path)
    model.eval()
    return model, tokenizer


class CancelCriteria(StoppingCriteria):
    """Stops `model.generate` as soon as the request is marked cancelled."""

    def __init__(self, event: threading.Event):
        self.event = event

    def __call__(self, input_ids, scores, **kwargs):
        stop = self.event.is_set()
        return torch.full(
            (input_ids.shape[0],), stop, dtype=torch.bool, device=input_ids.device
        )


class CancelRegistry:
    """Cancellation flags keyed by request id, written by the stdin reader thread."""

    def __init__(self):
        self._lock = threading.Lock()
        self._pending = set()
        self._active = {}

    def activate(self, request_id) -> threading.Event:
        event = threading.Event()
        with self._lock:
            if request_id in self._pending:
                self._pending.discard(request_id)
                event.set()
            self._active[request_id] = event
        return event

    def finish(self, request_id):
        with self._lock:
            self._active.pop(request_id, None)

    def cancel(self, request_id):
        with self._lock:
            event = self._active.get(request_id)
            if event is not None:
                event.set()
            else:
                # The cancel may arrive before the request is dequeued.
                self._pending.add(request_id)
                if len(self._pending) > 1024:
                    self._pending.clear()


def generate(model, tokenizer, request, cancel_event=None):
    request_id = request.get("id")
    messages = normalize_messages(request["messages"])
    tools = normalize_tools(request.get("tools"))
    cancel_event = cancel_event or threading.Event()

    template_kwargs = {}
    if tools:
        template_kwargs["tools"] = tools
    encoded = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
        **template_kwargs,
    )
    input_device = model.get_input_embeddings().weight.device
    encoded = {name: tensor.to(input_device) for name, tensor in encoded.items()}
    input_ids = encoded["input_ids"]
    emit({"id": request_id, "start": True, "input_tokens": int(input_ids.shape[1])})

    generation = {
        "max_new_tokens": int(request["max_tokens"]),
        "do_sample": float(request["temperature"]) > 0,
        "pad_token_id": tokenizer.eos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "stopping_criteria": StoppingCriteriaList([CancelCriteria(cancel_event)]),
    }
    if generation["do_sample"]:
        generation["temperature"] = float(request["temperature"])
        generation["top_p"] = float(request["top_p"])

    # No streamer timeout: a slow first token (CPU / long prompt) is not an error, and a
    # timeout here used to abandon a still-running generate() thread. Hangs are handled by
    # the Rust side, which kills and restarts this process.
    streamer = TextIteratorStreamer(
        tokenizer,
        skip_prompt=True,
        skip_special_tokens=True,
    )
    generation["streamer"] = streamer
    result = {}

    def run_generation():
        try:
            with torch.inference_mode():
                result["output"] = model.generate(**encoded, **generation)
        except Exception as error:  # noqa: BLE001 - reported to the client as a frame
            traceback.print_exc(file=sys.stderr)
            result["error"] = f"{type(error).__name__}: {error}"
        finally:
            # generate() ends the streamer itself on success; ending it again is harmless
            # and guarantees the consumer loop below terminates on errors too.
            streamer.end()

    thread = threading.Thread(target=run_generation, daemon=True)
    thread.start()
    try:
        for text in streamer:
            if text and not cancel_event.is_set():
                emit({"id": request_id, "delta": text})
    finally:
        thread.join()

    if "error" in result:
        emit({"id": request_id, "error": result["error"], "done": True})
        return

    new_tokens = result["output"][0, input_ids.shape[1]:]
    emit(
        {
            "id": request_id,
            "done": True,
            "completion_tokens": int(new_tokens.shape[0]),
            "cancelled": cancel_event.is_set(),
        }
    )


def read_stdin(requests: "queue.Queue", cancels: CancelRegistry):
    """Reader thread: generation requests go to the queue, cancels are applied at once."""
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError as error:
            requests.put({"_invalid": f"JSONDecodeError: {error}"})
            continue
        if isinstance(message, dict) and "cancel" in message and "messages" not in message:
            cancels.cancel(message["cancel"])
            continue
        requests.put(message)
    requests.put(None)


def main():
    try:
        model, tokenizer = load_model()
    except Exception as error:  # noqa: BLE001
        traceback.print_exc(file=sys.stderr)
        emit({"ready": False, "error": str(error)})
        return 1

    requests: "queue.Queue" = queue.Queue()
    cancels = CancelRegistry()
    threading.Thread(target=read_stdin, args=(requests, cancels), daemon=True).start()

    emit({"ready": True})
    while True:
        request = requests.get()
        if request is None:
            break
        request_id = request.get("id") if isinstance(request, dict) else None
        if isinstance(request, dict) and "_invalid" in request:
            emit({"id": None, "error": request["_invalid"], "done": True})
            continue
        event = cancels.activate(request_id)
        try:
            if not isinstance(request, dict):
                raise ValueError("request must be a JSON object")
            generate(model, tokenizer, request, event)
        except Exception as error:  # noqa: BLE001
            traceback.print_exc(file=sys.stderr)
            emit({"id": request_id, "error": f"{type(error).__name__}: {error}", "done": True})
        finally:
            cancels.finish(request_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
