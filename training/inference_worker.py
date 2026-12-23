import json
import os
import sys
import threading
import traceback
from pathlib import Path

os.environ.setdefault("HF_HOME", r"C:\Vesper-model\huggingface")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer


def emit(payload):
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def load_model():
    model_id = os.environ.get(
        "VESPER_BASE_MODEL", "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    )
    adapter_path = Path(
        os.environ.get("VESPER_ADAPTER", r"C:\Vesper-model\vesper-code")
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
        use_kernels=False,
    )
    model = PeftModel.from_pretrained(base_model, adapter_path)
    model.eval()
    return model, tokenizer


ALLOWED_ROLES = {"system", "user", "assistant", "tool"}


def normalize_messages(messages):
    """把 OpenAI 风格的消息转成 Qwen 聊天模板需要的结构。

    - assistant 可以带 tool_calls，arguments 在模板里必须是 JSON 对象（不是字符串）；
    - tool 消息是工具执行结果，模板会自动包成 <tool_response>...</tool_response>；
    - content 为 None（只发 tool_calls 的 assistant 消息）按空串处理。
    """
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must contain at least one item")

    normalized = []
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("each message must be an object")
        role = message.get("role")
        if role not in ALLOWED_ROLES:
            raise ValueError("message role must be system, user, assistant, or tool")

        content = message.get("content")
        if content is None:
            content = ""
        if not isinstance(content, str):
            raise ValueError("message content must be a string")

        tool_calls = message.get("tool_calls")
        if role == "assistant" and tool_calls:
            if not isinstance(tool_calls, list):
                raise ValueError("assistant tool_calls must be a list")
            converted = []
            for call in tool_calls:
                if not isinstance(call, dict):
                    raise ValueError("each tool call must be an object")
                function = call.get("function") if isinstance(call.get("function"), dict) else call
                name = function.get("name")
                if not isinstance(name, str) or not name:
                    raise ValueError("tool call function name must be a non-empty string")
                arguments = function.get("arguments", {})
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments) if arguments.strip() else {}
                    except json.JSONDecodeError:
                        arguments = {"_raw_arguments": arguments}
                if not isinstance(arguments, dict):
                    arguments = {"_value": arguments}
                converted.append(
                    {
                        "type": "function",
                        "function": {"name": name, "arguments": arguments},
                    }
                )
            normalized.append({"role": "assistant", "content": content, "tool_calls": converted})
        elif role == "tool":
            normalized.append({"role": "tool", "content": content})
        else:
            normalized.append({"role": role, "content": content})
    return normalized


def normalize_tools(tools):
    if tools is None:
        return None
    if not isinstance(tools, list):
        raise ValueError("tools must be a list")
    if not tools:
        return None
    for tool in tools:
        if not isinstance(tool, dict):
            raise ValueError("each tool must be an object")
    return tools


def generate(model, tokenizer, request):
    messages = normalize_messages(request["messages"])
    tools = normalize_tools(request.get("tools"))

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
    emit({"start": True, "input_tokens": int(input_ids.shape[1])})

    generation = {
        "max_new_tokens": int(request["max_tokens"]),
        "do_sample": float(request["temperature"]) > 0,
        "pad_token_id": tokenizer.eos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if generation["do_sample"]:
        generation["temperature"] = float(request["temperature"])
        generation["top_p"] = float(request["top_p"])

    streamer = TextIteratorStreamer(
        tokenizer,
        skip_prompt=True,
        skip_special_tokens=True,
        timeout=120,
    )
    generation["streamer"] = streamer
    result = {}

    def run_generation():
        try:
            with torch.inference_mode():
                result["output"] = model.generate(**encoded, **generation)
        except Exception as error:
            result["error"] = f"{type(error).__name__}: {error}"
            streamer.end()

    thread = threading.Thread(target=run_generation, daemon=True)
    thread.start()
    for text in streamer:
        if text:
            emit({"delta": text})
    thread.join()

    if "error" in result:
        emit({"error": result["error"], "done": True})
        return

    new_tokens = result["output"][0, input_ids.shape[1]:]
    emit({"done": True, "completion_tokens": int(new_tokens.shape[0])})


def main():
    try:
        model, tokenizer = load_model()
    except Exception as error:
        traceback.print_exc(file=sys.stderr)
        emit({"ready": False, "error": str(error)})
        return 1

    emit({"ready": True})
    for line in sys.stdin:
        try:
            request = json.loads(line)
            generate(model, tokenizer, request)
        except Exception as error:
            traceback.print_exc(file=sys.stderr)
            emit({"error": f"{type(error).__name__}: {error}", "done": True})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
