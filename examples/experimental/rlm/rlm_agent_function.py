"""Recursive Language Model (RLM) episode as a miles agent function, with a local Python REPL.

miles calls ``run`` once per sample (``--custom-agent-function-path rlm_agent_function.run``).
One call is one depth-1 RLM episode, the loop of ``rlm_train.env.RLMTrainEnv`` in
https://github.com/alexzhang13/rlm (``training/``): the policy never sees the long context,
only a Python REPL holding it as ``context``. Each turn it writes ```` ```repl ```` blocks; they
run in a local subprocess, their output comes back as the next user message, and the episode
ends when the code sets ``answer["ready"] = True`` or the turn limit is reached.

- The root turns go through the miles session server (``base_url``), so they are recorded as
  token ids and logprobs and become the training sample.
- ``llm_query`` / ``llm_query_batched`` calls made by the REPL code are answered by the same
  policy through the rollout router, untraced: they shape the reward but are not trained on.
- The REPL is RLM's own worker (``rlm_train/worker.py``), started by file path so the
  ``rlm_train`` package, which imports Verifiers, is never imported. The prompts and the code
  block parser are ``rlm``'s own.

The worker runs model-written code with plain ``exec`` in a subprocess: it is isolated from this
process's state, not sandboxed from the machine.

Two deliberate differences from ``RLMTrainEnv``: a turn cut at the token limit ends the episode
(it has no complete code block to run), and so does a history that has reached
``metadata["max_seq_len"]``, since miles would truncate the sample there anyway.
"""

import asyncio
import importlib.util
import json
import logging
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import httpx
from aiohttp import web
from rlm.core.types import QueryMetadata
from rlm.utils.parsing import find_code_blocks
from rlm.utils.prompts import RLM_SYSTEM_PROMPT, build_rlm_system_prompt, build_user_prompt

logger = logging.getLogger(__name__)

# as in rlm_train.env / rlm_train.proxy / rlm_train.repl.subprocess
_MAX_REPL_OUTPUT_CHARS = 20_000
_SUB_LLM_CONCURRENCY = 16
_WORKER_STARTUP_TIMEOUT_S = 30.0
_WORKER_REQUEST_TIMEOUT_S = 1200.0
_WORKER_STREAM_LIMIT = 16 * 1024 * 1024
_LLM_TIMEOUT_S = 1800.0
# llm_query calls refused past the episode's limit before the episode is ended: code that retries on the error
# string otherwise spins until the worker timeout (one episode made 4.6 million such calls in 20 minutes). A finite
# loop over the lines of a context stays well under it and may still answer.
_REFUSED_CALLS_BEFORE_STOP = 20_000


async def run(base_url: str, prompt, request_kwargs: dict, metadata: dict, **kwargs) -> dict:
    """Run one RLM episode and return its outcome under ``metadata["rlm"]`` for the reward function."""
    task, config = metadata["task"], metadata["rlm_config"]
    context = Path(task["context_path"]).read_text()
    max_iterations = config["max_iterations"]
    messages = build_rlm_system_prompt(
        system_prompt=RLM_SYSTEM_PROMPT,
        query_metadata=QueryMetadata(context),
        custom_tools=None,
        root_prompt=task["root_prompt"],
        orchestrator=True,
    )
    messages.append(build_user_prompt(root_prompt=task["root_prompt"], iteration=0, max_iterations=max_iterations))

    episode = {"final_answer": None, "iterations": 0, "repl_calls": 0, "stop_reason": "max_iterations"}
    root_time = tool_time = 0.0
    rollout_id = f"rlm_{uuid.uuid4().hex[:12]}"
    async with httpx.AsyncClient(timeout=_LLM_TIMEOUT_S) as client:
        proxy = await _SubLLMProxy.start(client=client, rollout_id=rollout_id, config=config)
        worker = None
        try:
            worker = await _ReplWorker.start(proxy_url=proxy.url, rollout_id=rollout_id)
            await worker.request("load_context", payload=context, index=None)
            for iteration in range(max_iterations):
                started = time.monotonic()
                reply = await _policy_turn(client, base_url, messages, request_kwargs)
                root_time += time.monotonic() - started
                if reply is None:
                    episode["stop_reason"] = "policy_request_rejected"
                    break
                messages.append(reply["message"])
                episode["iterations"] += 1
                if reply["finish_reason"] == "length":
                    episode["stop_reason"] = "turn_truncated"
                    break

                started = time.monotonic()
                outputs = await _run_code_blocks(worker, proxy, reply["message"]["content"])
                tool_time += time.monotonic() - started
                if outputs is None:
                    episode["stop_reason"] = "sub_llm_calls_exhausted"
                    break
                episode["repl_calls"] += len(outputs)
                final_answer = next((o["final_answer"] for o in outputs if o["final_answer"] is not None), None)
                if final_answer is not None:
                    episode["final_answer"] = final_answer
                    episode["stop_reason"] = "answered"
                    break
                if (limit := metadata.get("max_seq_len")) is not None and reply["total_tokens"] >= limit:
                    episode["stop_reason"] = "context_budget"
                    break
                messages.extend(_format_repl_outputs(outputs))
                messages.append(
                    build_user_prompt(
                        root_prompt=task["root_prompt"], iteration=iteration + 1, max_iterations=max_iterations
                    )
                )
        finally:
            if worker is not None:
                await worker.stop()
            await proxy.stop()
        root_engine = await _root_engine_split(client, base_url)

    episode["sub_llm_calls"] = proxy.num_calls
    episode["sub_llm_errors"] = proxy.num_errors
    # Wall time of the episode's three parts; a REPL block's time not spent waiting on llm_query is its own code.
    episode["root_time"] = root_time
    episode["sub_llm_time"] = proxy.busy_time
    episode["code_time"] = max(tool_time - proxy.busy_time, 0.0)
    # What the engines report per request, summed: concurrent llm_query calls add up past sub_llm_time.
    episode |= {f"root_{key}": value for key, value in root_engine.items()}
    episode |= {f"sub_{key}": value for key, value in proxy.engine.items()}
    return {"rlm": episode, "agent_metrics": {"total_tool_time": tool_time}}


def _new_engine_split() -> dict[str, float]:
    return dict.fromkeys(
        ("queue_time", "prefill_time", "decode_time", "prompt_tokens", "cached_tokens", "completion_tokens"), 0.0
    )


def _add_engine_split(split: dict[str, float], meta_info: dict) -> None:
    """Add one request's seconds queued, in prefill and in decode, and its token counts, as sglang reports them."""
    queue = meta_info["queue_time"]
    first_token = meta_info["first_token_latency"]  # arrival to the end of prefill, queueing included
    split["queue_time"] += queue
    split["prefill_time"] += first_token - queue
    split["decode_time"] += meta_info["e2e_latency"] - first_token
    for key in ("prompt_tokens", "cached_tokens", "completion_tokens"):
        split[key] += meta_info.get(key) or 0


async def _root_engine_split(client: httpx.AsyncClient, base_url: str) -> dict[str, float]:
    """The engine split of the episode's root turns, from the session's records (the replies leave it out)."""
    response = await client.get(base_url)
    response.raise_for_status()
    split = _new_engine_split()
    for record in response.json()["records"]:
        if record["status_code"] == 200 and record["path"].endswith("/chat/completions"):
            _add_engine_split(split, record["response"]["choices"][0]["meta_info"])
    return split


async def _policy_turn(
    client: httpx.AsyncClient, base_url: str, messages: list[dict], request_kwargs: dict
) -> dict | None:
    """One traced root turn, or None when the engine rejects the request (the history outgrew its context)."""
    response = await client.post(
        f"{base_url}/v1/chat/completions", json={"model": "default", "messages": messages, **request_kwargs}
    )
    if response.status_code == 400:
        logger.warning(f"policy turn rejected: {response.text[:500]}")
        return None
    response.raise_for_status()
    body = response.json()
    choice = body["choices"][0]
    message = {"role": "assistant", "content": choice["message"].get("content") or ""}
    # replayed verbatim so the session's strict matcher sees the turn it stored
    if reasoning := choice["message"].get("reasoning_content"):
        message["reasoning_content"] = reasoning
    return {
        "message": message,
        "finish_reason": choice["finish_reason"],
        "total_tokens": body["usage"]["total_tokens"],
    }


async def _run_code_blocks(worker: "_ReplWorker", proxy: "_SubLLMProxy", text: str) -> list[dict[str, Any]] | None:
    """Execute every ```repl``` block of a turn in order; a worker failure is shown to the model as stderr.

    None when a block kept calling llm_query past the episode's limit: the worker is killed and the episode is over.
    """
    outputs = []
    for code in find_code_blocks(text):
        request = asyncio.ensure_future(worker.request("exec", code=code))
        exhausted = asyncio.ensure_future(proxy.exhausted.wait())
        await asyncio.wait({request, exhausted}, return_when=asyncio.FIRST_COMPLETED)
        exhausted.cancel()
        if not request.done():
            request.cancel()
            await worker.stop()
            return None
        try:
            result = request.result()
        except _WorkerError as error:
            result = {"stdout": "", "stderr": f"Worker error: {error}", "final_answer": None, "locals_keys": []}
        outputs.append(result)
    return outputs


def _format_repl_outputs(outputs: list[dict[str, Any]]) -> list[dict[str, str]]:
    """The user message reporting a turn's REPL output, formatted as ``rlm_train.env`` does."""
    if not outputs:
        return []
    parts = []
    for index, output in enumerate(outputs):
        header = f"REPL output (block {index + 1}):" if len(outputs) > 1 else "REPL output:"
        parts.append(f"{header}\n{_format_one_output(output)}")
    return [{"role": "user", "content": "\n\n".join(parts)}]


def _format_one_output(output: dict[str, Any]) -> str:
    parts = []
    if output.get("stdout"):
        parts.append(f"\n{output['stdout']}")
    if output.get("stderr"):
        parts.append(f"\n{output['stderr']}")
    if output.get("locals_keys"):
        parts.append(f"REPL variables: {list(output['locals_keys'])}\n")
    body = "\n\n".join(parts) if parts else "No output"
    if len(body) > _MAX_REPL_OUTPUT_CHARS:
        body = body[:_MAX_REPL_OUTPUT_CHARS] + f"... + [{len(body) - _MAX_REPL_OUTPUT_CHARS} chars...]"
    return body


class _WorkerError(RuntimeError):
    pass


class _ReplWorker:
    """One ``rlm_train/worker.py`` subprocess, driven over its JSONL stdio protocol."""

    def __init__(self, proc: asyncio.subprocess.Process):
        self._proc = proc
        self._num_requests = 0

    @classmethod
    async def start(cls, *, proxy_url: str, rollout_id: str) -> "_ReplWorker":
        env = {
            **os.environ,
            "RLM_TRAIN_PROXY_URL": proxy_url,
            "RLM_TRAIN_ROLLOUT_ID": rollout_id,
            "RLM_TRAIN_DEPTH": "1",
        }
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-u",
            str(_worker_script()),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            env=env,
            limit=_WORKER_STREAM_LIMIT,
        )
        worker = cls(proc)
        try:
            init = await asyncio.wait_for(worker._read_line(), timeout=_WORKER_STARTUP_TIMEOUT_S)
            if not init.get("ok"):
                raise _WorkerError(f"worker init failed: {init.get('error')}")
        except BaseException:
            await worker.stop()
            raise
        return worker

    async def request(self, kind: str, **fields) -> dict[str, Any]:
        self._num_requests += 1
        request_id = f"r{self._num_requests}"
        line = json.dumps({"id": request_id, "type": kind, **fields}) + "\n"
        try:
            self._proc.stdin.write(line.encode())
            await self._proc.stdin.drain()
            reply = await asyncio.wait_for(self._read_line(), timeout=_WORKER_REQUEST_TIMEOUT_S)
        except TimeoutError as error:
            self._proc.kill()
            raise _WorkerError(f"{kind} exceeded {_WORKER_REQUEST_TIMEOUT_S:g}s; worker killed") from error
        except (BrokenPipeError, ConnectionResetError) as error:
            raise _WorkerError("worker exited") from error
        if reply.get("id") != request_id or not reply.get("ok"):
            raise _WorkerError(f"worker error: {reply.get('error', reply)}")
        return reply

    async def stop(self) -> None:
        if self._proc.returncode is None:
            self._proc.kill()
        await self._proc.wait()

    async def _read_line(self) -> dict[str, Any]:
        line = await self._proc.stdout.readline()
        if not line:
            raise _WorkerError("worker closed stdout")
        try:
            return json.loads(line)
        except json.JSONDecodeError as error:
            raise _WorkerError(f"bad worker line: {line[:200]!r}") from error


def _worker_script() -> Path:
    """RLM's REPL worker, located without importing ``rlm_train`` (its ``__init__`` imports Verifiers)."""
    spec = importlib.util.find_spec("rlm_train")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("the rlm-train package is not installed; run this example's `prepare` first")
    return Path(next(iter(spec.submodule_search_locations))) / "worker.py"


class _SubLLMProxy:
    """Localhost endpoint the REPL worker posts ``llm_query`` calls to; forwards them to the rollout router."""

    def __init__(self, *, client: httpx.AsyncClient, config: dict, runner: web.AppRunner, url: str):
        self._client = client
        self._chat_url = config["sub_llm_chat_url"]
        self._request_fields = config["sub_llm_request_fields"]
        self._headers = config["sub_llm_headers"]
        self._calls_left = config["max_sub_llm_calls"]
        self._refused = 0
        self.exhausted = asyncio.Event()  # set once the episode keeps calling past its limit
        self._semaphore = asyncio.Semaphore(_SUB_LLM_CONCURRENCY)
        self._runner = runner
        self.url = url
        self.num_calls = 0
        self.num_errors = 0
        self.busy_time = 0.0  # wall time with at least one call in flight
        self.engine = _new_engine_split()
        self._in_flight = 0
        self._busy_since = 0.0

    @classmethod
    async def start(cls, *, client: httpx.AsyncClient, rollout_id: str, config: dict) -> "_SubLLMProxy":
        app = web.Application(client_max_size=_WORKER_STREAM_LIMIT)
        runner = web.AppRunner(app, access_log=None)
        proxy = cls(client=client, config=config, runner=runner, url="")
        app.router.add_post(f"/rollout/{rollout_id}/llm_query", proxy._handle_single)
        app.router.add_post(f"/rollout/{rollout_id}/llm_query_batched", proxy._handle_batched)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        proxy.url = f"http://127.0.0.1:{runner.addresses[0][1]}"
        return proxy

    async def stop(self) -> None:
        await self._runner.cleanup()

    async def _handle_single(self, request: web.Request) -> web.Response:
        body = await request.json()
        try:
            return web.json_response({"response": await self._complete(body["prompt"])})
        except Exception as error:  # the worker hands any failure to the model as an "Error: ..." string
            return web.json_response({"error": str(error)})

    async def _handle_batched(self, request: web.Request) -> web.Response:
        body = await request.json()

        async def complete_one(prompt) -> str:
            try:
                return await self._complete(prompt)
            except Exception as error:
                return f"Error: {error}"

        responses = await asyncio.gather(*(complete_one(prompt) for prompt in body["prompts"]))
        return web.json_response({"responses": responses})

    async def _complete(self, prompt: str | list) -> str:
        messages = prompt if isinstance(prompt, list) else [{"role": "user", "content": str(prompt)}]
        # One episode looping over its context call by call would otherwise hold the whole rollout step.
        if self._calls_left <= 0:
            self._refused += 1
            if self._refused >= _REFUSED_CALLS_BEFORE_STOP:
                self.exhausted.set()
            raise RuntimeError("this episode has used up its llm_query calls; answer with what you have")
        self._calls_left -= 1
        if self._in_flight == 0:
            self._busy_since = time.monotonic()
        self._in_flight += 1
        try:
            async with self._semaphore:
                response = await self._client.post(
                    self._chat_url,
                    json={"model": "default", "messages": messages, "return_meta_info": True, **self._request_fields},
                    headers=self._headers,
                )
        finally:
            self._in_flight -= 1
            if self._in_flight == 0:
                self.busy_time += time.monotonic() - self._busy_since
        if response.status_code != 200:
            self.num_errors += 1
            logger.warning(f"sub-LLM call rejected: HTTP {response.status_code}: {response.text[:500]}")
            raise RuntimeError(f"HTTP {response.status_code}: {response.text[:500]}")
        self.num_calls += 1
        choice = response.json()["choices"][0]
        _add_engine_split(self.engine, choice["meta_info"])
        return choice["message"].get("content") or ""
