"""Harbor agent enforcing one API response with no executable tools."""
import asyncio
import hashlib
import http.client
import json
import os
import urllib.error
import urllib.request

from harbor.agents.base import BaseAgent


class _StreamProtocolError(Exception):
    pass


def _stream_flag(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.lower() in ("true", "false"):
        return value.lower() == "true"
    raise ValueError("stream must be true or false")


def _invalid_json_constant(_):
    raise _StreamProtocolError("nonfinite_stream_value")


def _stream_completion(response):
    result = {"usage": {}}
    pieces, fields = [], []
    finish, error = None, None
    tools_seen, done = False, False

    def event(data):
        nonlocal finish, tools_seen, done
        if data.strip() == "[DONE]":
            done = True
            return
        chunk = json.loads(data, parse_constant=_invalid_json_constant)
        if not isinstance(chunk, dict) or chunk.get("error"):
            raise _StreamProtocolError("invalid_completion_event")
        for key in ("id", "model", "provider"):
            if chunk.get(key) is not None:
                if key in result and result[key] != chunk[key]:
                    raise _StreamProtocolError("completion_identity_changed")
                result[key] = chunk[key]
        if chunk.get("usage") is not None:
            if not isinstance(chunk["usage"], dict):
                raise _StreamProtocolError("invalid_usage_event")
            result["usage"].update(chunk["usage"])
        choices = chunk.get("choices", [])
        if not isinstance(choices, list) or len(choices) > 1:
            raise _StreamProtocolError("multiple_or_invalid_choices")
        if not choices:
            if chunk.get("usage") is None:
                raise _StreamProtocolError("empty_completion_event")
            return
        choice = choices[0]
        if not isinstance(choice, dict) or type(choice.get("index", 0)) is not int or choice.get("index", 0) != 0:
            raise _StreamProtocolError("unexpected_choice_index")
        delta = choice.get("delta", {})
        if not isinstance(delta, dict):
            raise _StreamProtocolError("invalid_delta")
        content = delta.get("content")
        if content is not None:
            if not isinstance(content, str) or (finish is not None and content):
                raise _StreamProtocolError("invalid_content_delta")
            pieces.append(content)
        tools_seen |= bool(delta.get("tool_calls") or delta.get("function_call"))
        reason = choice.get("finish_reason")
        if reason is not None:
            if not isinstance(reason, str) or (finish is not None and finish != reason):
                raise _StreamProtocolError("invalid_finish_reason")
            finish = reason

    try:
        for raw in response:
            line = raw.decode("utf-8").rstrip("\r\n")
            if not line:
                if fields:
                    event("\n".join(fields))
                    fields.clear()
                    if done:
                        break
            elif line.startswith("data:"):
                fields.append(line[5:].removeprefix(" "))
        if fields and not done:
            event("\n".join(fields))
    except _StreamProtocolError as exc:
        error = str(exc)
    except (json.JSONDecodeError, UnicodeError):
        error = "malformed_stream_event"
    except (OSError, http.client.HTTPException):
        error = "stream_interrupted"
    if error is None and finish is None:
        error = "missing_finish_reason"
    if error is None and not done:
        error = "missing_done_event"
    result["choices"] = [{"message": {"content": "".join(pieces), "tool_calls": tools_seen},
                          "finish_reason": finish}]
    result["stream_complete"] = error is None
    result["stream_error"] = error
    return result


def request_answer(instruction, model, max_tokens=65536, timeout=1700, stream=False):
    streaming = _stream_flag(stream)
    key = os.environ.get("WSP_INFERENCE_API_KEY")
    base_url = os.environ.get("WSP_INFERENCE_BASE_URL", "").rstrip("/")
    if not key or not base_url:
        raise ValueError("set WSP_INFERENCE_API_KEY and WSP_INFERENCE_BASE_URL on the host")
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": instruction}],
        "max_tokens": int(max_tokens),
        "reasoning_effort": "high",
        "stream": streaming,
    }
    if streaming:
        payload["stream_options"] = {"include_usage": True}
    request = urllib.request.Request(
        base_url + "/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            result = _stream_completion(response) if streaming else json.load(response)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"inference HTTP status {exc.code}") from None
    if result.get("error") or not result.get("choices"):
        raise RuntimeError("inference response did not contain a completion")
    choice = result["choices"][0]
    message = choice["message"]
    content = message.get("content") or ""
    if not isinstance(content, str):
        raise RuntimeError("inference content was not text")
    finish = choice.get("finish_reason")
    lines = [line.strip() for line in content.splitlines() if line.strip()]
    complete = result.get("stream_complete", True)
    answer = lines[-1] if lines and finish == "stop" and complete and not message.get("tool_calls") else ""
    record = {
        "model_requested": model,
        "model_returned": result.get("model"),
        "provider": result.get("provider"),
        "response_id": result.get("id"),
        "instruction_sha256": hashlib.sha256(instruction.encode()).hexdigest(),
        "max_tokens": int(max_tokens),
        "reasoning_effort": "high",
        "api_calls": 1,
        "tools_supplied": False,
        "tool_calls_detected": bool(message.get("tool_calls")),
        "streaming": streaming,
        "finish_reason": finish,
        "usage": result.get("usage", {}),
        "answer": answer,
        "content": content,
    }
    if streaming:
        record.update(stream_complete=result["stream_complete"], stream_error=result["stream_error"])
    return answer, record


class SingleCallReader(BaseAgent):
    skip_model_parsing = True

    def __init__(self, *args, model="", max_tokens=65536, request_timeout=1700, stream=False, **kwargs):
        chosen = model or kwargs.pop("model_name", None)
        kwargs.pop("model_name", None)
        kwargs["skip_model_parsing"] = True
        super().__init__(*args, model_name=chosen, **kwargs)
        if not chosen:
            raise ValueError("pass --ak model=<model ID supported by the inference endpoint>")
        self.model = chosen
        self.max_tokens = int(max_tokens)
        self.request_timeout = int(request_timeout)
        self.stream = _stream_flag(stream)

    @staticmethod
    def name():
        return "recurrent-memory-single-call"

    def version(self):
        return "0.1.1"

    async def setup(self, environment):
        pass

    async def run(self, instruction, environment, context):
        answer, record = await asyncio.to_thread(
            request_answer, instruction, self.model, self.max_tokens, self.request_timeout, self.stream
        )
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        (self.logs_dir / "response.json").write_text(json.dumps(record, indent=2) + "\n")
        answer_file = self.logs_dir / "answer.txt"
        answer_file.write_text(answer + "\n")
        await environment.upload_file(answer_file, "/app/answer.txt")
        usage = record["usage"]
        context.n_input_tokens = usage.get("prompt_tokens")
        context.n_output_tokens = usage.get("completion_tokens")
        context.cost_usd = usage.get("cost")
        context.metadata = {k: v for k, v in record.items() if k != "content"}
