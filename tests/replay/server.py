"""Loopback-only scripted model and desktop; never execute received commands."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import signal
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
from PIL import Image

from tests.replay.desktop import ScriptedHTTP


def events(body):
    for message in body.get("messages", []):
        content = message.get("content")
        parts = content if isinstance(content, list) else [{"text": content}]
        for part in parts:
            text = part.get("text")
            if isinstance(text, str):
                try:
                    yield json.loads(text)
                except ValueError:
                    pass


class ReplayServer:
    def __init__(self, agent="general", fault=None):
        self.agent, self.fault = agent, fault
        self.requests, self.errors = [], []
        self.slow_calls = self.general_calls = self.gui_calls = self.writes = self.model_disconnects = 0
        self.actor_pid = None
        self.write_started = threading.Event()
        self.release_write = threading.Event()
        self.force_next_dispatch = False
        self.blocked_targets = 0
        self.target_writes = 1
        self.next_subgoal_id = "fill-body"
        self.desktop = ScriptedHTTP()
        self.desktop.choices = iter(["1", "TYPE_TEXT", "DONE", "DONE"])
        picture = io.BytesIO()
        Image.new("RGB", (64, 48), "white").save(picture, format="PNG")
        self.picture = picture.getvalue()
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                self.respond(None)

            def do_POST(self):
                self.respond(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))

            def respond(self, body):
                record = {"method": self.command, "path": self.path, "body": body}
                owner.requests.append(record)
                try:
                    payload = owner.reply(self.path, body)
                    record["response"] = (
                        {"png_base64": base64.b64encode(payload).decode()}
                        if isinstance(payload, bytes)
                        else payload
                        if payload is not None
                        else {"transport": "connection_closed"}
                    )
                    if payload is None:
                        self.connection.shutdown(socket.SHUT_RDWR)
                        self.connection.close()
                        return
                    raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
                    self.send_response(200)
                    self.send_header(
                        "Content-Type", "image/png" if isinstance(payload, bytes) else "application/json"
                    )
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                except (BrokenPipeError, ConnectionResetError):
                    if owner.fault not in {"model_timeout", "crash_after_write", "cancel_after_write"}:
                        raise
                    owner.model_disconnects += 1
                except Exception as error:
                    owner.errors.append(repr(error))
                    self.send_error(500)

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.http.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"

    def __enter__(self):
        self.thread = threading.Thread(target=self.http.serve_forever, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.http.shutdown()
        self.http.server_close()
        self.thread.join(timeout=5)

    def reply(self, path, body):
        if path == "/screenshot":
            return self.picture
        if path == "/v1/chat/completions":
            if body["model"] == "replay-jev":
                if self.fault == "model_timeout":
                    time.sleep(0.25)
                questions = json.loads(body["messages"][1]["content"])["questions"]
                answers = {}
                for name, question in questions.items():
                    if name == "target":
                        choice = "DONE" if self.writes >= self.target_writes else "1"
                        if choice == "1" and "1" not in question["criteria"]:
                            self.blocked_targets += 1
                            choice = "BLOCKED"
                    else:
                        choice = {
                            "operation": "TYPE_TEXT",
                            "goal_scope": "within_request",
                            "completion": "satisfied",
                        }[name]
                    assert choice in question["criteria"], (name, question)
                    answers[name] = {
                        "type": "choice",
                        "choice": choice,
                        "confidence": 1,
                        "probabilities": {choice: 1},
                    }
                return self.chat(json.dumps({"answers": answers}))
            if body.get("tools"):
                if self.agent == "gui":
                    self.gui_calls += 1
                    calls = self.gui_calls
                    name, arguments = (
                        ("execute_pyautogui_code", {"code": "pyautogui.click(1, 1)"})
                        if calls == 1
                        else ("finish_task", {"status": "success", "answer": "verified"})
                    )
                else:
                    self.general_calls += 1
                    calls = self.general_calls
                    name, arguments = (
                        ("run_command", {"command": "printf replay"})
                        if calls == 1
                        else ("finish_task", {"status": "success", "answer": "verified"})
                    )
                return self.chat(
                    None,
                    [
                        {
                            "id": f"{self.agent}-{calls}",
                            "type": "function",
                            "function": {"name": name, "arguments": json.dumps(arguments)},
                        }
                    ],
                )
            self.slow_calls += 1
            state = [event for event in events(body) if event.get("event") == "current_state"][-1]
            identity = state["observation"]["observation_id"]
            decision = {
                "action": "SUCCESS",
                "summary": "scripted verification",
                "verification": "inspect current image",
                "observation_id": identity,
                "evidence_refs": [identity],
            }
            if self.slow_calls == 1 or self.force_next_dispatch:
                self.force_next_dispatch = False
                decision.update(
                    action="CONTINUE",
                    contract={
                        "subgoal_id": self.next_subgoal_id,
                        "agent_id": self.agent,
                        "goal": "Click the replay button" if self.agent == "gui" else "Fill Body",
                        "success_criteria": (
                            ["Replay button was clicked"]
                            if self.agent == "gui"
                            else ["Body holds replay text"]
                        ),
                        "allowed_tools": ["agent_desktop"]
                        if self.agent == "gui_jev"
                        else ["execute_pyautogui_code"]
                        if self.agent == "gui"
                        else ["execute_pyautogui_code", "run_command"],
                        "budget": {"max_model_calls": 10, "max_tool_calls": 80, "max_seconds": 40},
                        "agent_input": {"window_id": "w1", "text": ["replay text"]}
                        if self.agent == "gui_jev"
                        else {},
                    },
                )
            return self.chat(json.dumps(decision))
        if path == "/execute":
            argv = body["command"]
            if argv[0] == "/vm/agent-desktop":
                if "set-value" in argv:
                    self.writes += 1
                    if self.fault == "lost_response":
                        return None
                    if self.fault == "tool_error":
                        refusal = {
                            "ok": False,
                            "error": {
                                "code": "ACTION_FAILED",
                                "details": {"kind": "post_action_verification"},
                                "disposition": {"delivery": "delivery_uncertain", "retry": "unsafe"},
                            },
                        }
                        return {"returncode": 1, "output": json.dumps(refusal)}
                request = httpx.Request("POST", "http://current-vm/execute", json=body)
                response = asyncio.run(self.desktop(request)).json()
                if "set-value" in argv and self.fault in {"crash_after_write", "cancel_after_write"}:
                    self.write_started.set()
                    if self.fault == "crash_after_write":
                        # The observation deliberately remains ambiguous after the accepted effect.
                        self.desktop.value = "private-old-value"
                        os.kill(self.actor_pid, signal.SIGKILL)
                    else:
                        assert self.release_write.wait(timeout=10), "test controller did not release delivery"
                return response
            if len(argv) == 4:  # GeneralEnvironment's guest wrapper
                self.writes += 1
                return {
                    "returncode": 0,
                    "output": json.dumps(
                        {"stdout": "replay", "stderr": "", "returncode": 0, "timed_out": False}
                    ),
                }
            # Desktop metadata probe: a scripted empty window, never run Python.
            return {"returncode": 0, "output": "{}"}
        raise AssertionError(f"unexpected endpoint: {path}")

    @staticmethod
    def chat(content, calls=None):
        message = {"role": "assistant", "content": content}
        if calls:
            message["tool_calls"] = calls
        return {
            "id": "replay-completion",
            "object": "chat.completion",
            "created": 1,
            "model": "replay",
            "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls" if calls else "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }
