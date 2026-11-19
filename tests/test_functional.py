import tempfile
import threading
import time
import unittest
from datetime import datetime as real_datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from core.agent import Agent, MoodState
from core.base import Detection
from core.knowledge import FileKnowledge
from core.memory import LogStore
from core.speaker import Speaker
from core.vectorstore import VectorStore
from workflows import log_loop, motion_watcher, voice_loop


def message(content="", tool_calls=None):
    return SimpleNamespace(content=content, tool_calls=tool_calls or [])


class FakeLLM:
    def __init__(self, responses=None):
        self.responses = list(responses or [])
        self.calls = []

    def complete(self, messages, tools=None):
        self.calls.append((messages, tools))
        return self.responses.pop(0) if self.responses else message("reply")

    def chat(self, messages):
        return (self.complete(messages).content or "").strip()

    def embed(self, texts):
        return [np.array([1.0, 0.0], dtype=np.float32) for _ in texts]


class FakeMemory:
    title = "memory"

    def __init__(self):
        self.items = []

    def build(self, query):
        return "remembered detail" if query else ""

    def add(self, text):
        self.items.append(text)


class FakeTool:
    name = "echo"

    def schema(self):
        return {"type": "function", "function": {"name": self.name}}

    def run(self, value):
        return value.upper()


class CoreFunctionalTests(unittest.TestCase):
    def test_mood_drift_applies_only_new_idle_steps_and_mapping_is_valid(self):
        mood = MoodState(mood="\u5174\u594b", last_active=0)
        with patch("core.agent.time.time", return_value=3600):
            mood.idle_drift()
            first = mood.mood
            mood.idle_drift()
            self.assertEqual(mood.mood, first)
            self.assertEqual(first, "\u5e73\u9759")

        mood.set("\u6492\u5a07")
        with patch("core.agent.time.time", return_value=mood.last_active + 1800):
            mood.idle_drift()
        self.assertEqual(mood.mood, "\u65e0\u804a")

    def test_agent_persona_context_and_short_term_history(self):
        llm = FakeLLM([message("first"), message("second")])
        memory = FakeMemory()
        agent = Agent(
            llm,
            "base persona",
            [memory],
            [],
            persona_cfg={
                "system_prompt": "base persona",
                "traits": ["curious"],
                "speaking_style": "brief",
                "relationship_title": "human",
            },
        )
        system = agent.build_system("question")
        self.assertIn("base persona", system)
        self.assertIn("curious", system)
        self.assertIn('"human"', system)
        self.assertIn("remembered detail", system)
        self.assertEqual(agent.chat("one"), "first")
        self.assertEqual(agent.chat("two"), "second")
        self.assertEqual(len(agent.history), 4)
        self.assertEqual(agent.mood.interaction_count, 2)
        self.assertTrue(llm.calls[1][0][1]["role"] in ("system", "assistant", "user"))

    def test_agent_chat_attaches_current_image_without_storing_it_in_history(self):
        llm = FakeLLM([message("I can see the scene")])
        agent = Agent(llm, "persona", [], [])
        jpeg = b"fake-jpeg"
        agent.history.extend(
            [
                {"role": "user", "content": "what is my hair length?"},
                {"role": "assistant", "content": "Your hair is shoulder-length."},
            ]
        )

        self.assertEqual(agent.chat("what do you see?", image=jpeg), "I can see the scene")
        sent = llm.calls[0][0]
        self.assertIn("以当前画面为准", sent[0]["content"])
        self.assertIn("旧记忆和以前助手的回答都不是视觉证据", sent[0]["content"])
        self.assertFalse(any(m["role"] == "assistant" for m in sent[1:-1]))
        self.assertEqual(sent[-1]["content"][0], {"type": "text", "text": "what do you see?"})
        self.assertTrue(sent[-1]["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,"))
        self.assertEqual(agent.history[-2], {"role": "user", "content": "what do you see?"})
        self.assertEqual(agent.history[-1], {"role": "assistant", "content": "I can see the scene"})

    def test_agent_tool_round_trip_and_bad_arguments(self):
        call = SimpleNamespace(
            id="call-1",
            function=SimpleNamespace(name="echo", arguments='{"value":"hello"}'),
        )
        llm = FakeLLM([message(tool_calls=[call]), message("done")])
        agent = Agent(llm, "persona", [], [FakeTool()])
        self.assertEqual(agent.chat("use echo"), "done")
        tool_message = llm.calls[1][0][-1]
        self.assertEqual(tool_message["role"], "tool")
        self.assertEqual(tool_message["content"], "HELLO")

        bad_call = SimpleNamespace(
            function=SimpleNamespace(name="echo", arguments="not-json")
        )
        self.assertIn("工具执行出错", agent._call_tool(bad_call))

    def test_agent_periodic_summary_is_saved_to_memory(self):
        llm = FakeLLM([message("reply"), message("remember this")])
        memory = FakeMemory()
        agent = Agent(llm, "persona", [], [], memory=memory, summarize_every=1)
        agent.chat("important event")
        self.assertEqual(memory.items, ["remember this"])
        self.assertEqual(agent._turns_since_summary, 0)

    def test_log_and_vector_stores_persist_and_rank(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "state.db")
            logs = LogStore(db)
            logs.add("first")
            logs.add("second")
            self.assertEqual([text for _, text in logs.recent(1)], ["second"])
            logs.close()

            store = VectorStore(db, "vectors")
            store.add("match", [1, 0], source="source")
            store.add("other", [0, 1], source="other")
            self.assertEqual(store.search([1, 0], 1)[0][1], "match")
            self.assertEqual(store.search([1, 0], 0), [])
            self.assertEqual(store.source_digest("source"), "")
            store.delete_source("source")
            self.assertEqual(store.count(), 1)
            store.close()

    def test_file_knowledge_chunks_indexes_and_injects_worldview(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            world, docs = root / "world", root / "docs"
            world.mkdir()
            docs.mkdir()
            (world / "persona.md").write_text("world setting", encoding="utf-8")
            (docs / "guide.md").write_text("first fact\n\nsecond fact", encoding="utf-8")
            provider = FileKnowledge(
                {
                    "always_dir": str(world),
                    "docs_dir": str(docs),
                    "db_path": str(root / "knowledge.db"),
                    "chunk_chars": 64,
                    "min_score": 0,
                },
                FakeLLM(),
            )
            built = provider.build("query")
            self.assertIn("world setting", built)
            self.assertIn("相关资料", built)
            self.assertGreaterEqual(provider.store.count(), 1)
            provider.store.close()

    def test_speaker_drops_quiet_announcement_and_holds_queue_during_chat(self):
        class RecordingTTS:
            def __init__(self):
                self.items = []
                self.called = threading.Event()

            def speak(self, text):
                self.items.append(text)
                self.called.set()

        tts = RecordingTTS()
        active = threading.Event()
        speaker = Speaker(tts, "23:00-07:00", active)
        with patch("core.speaker.datetime") as clock:
            clock.now.return_value = real_datetime(2026, 1, 1, 23, 30)
            self.assertTrue(speaker.in_quiet_hours())
            speaker.say("quiet")
            self.assertTrue(speaker._queue.empty())
            clock.now.return_value = real_datetime(2026, 1, 1, 12, 0)
            active.set()
            speaker.say("queued")
            time.sleep(0.05)
            self.assertEqual(tts.items, [])
            active.clear()
            self.assertTrue(tts.called.wait(2))
            self.assertEqual(tts.items, ["queued"])

    def test_log_loop_once_writes_and_propagates_errors(self):
        class Pet:
            config = {"log": {"interval_seconds": 1}}
            conversation_active = threading.Event()
            logs = SimpleNamespace(recent=lambda n: [])
            camera = SimpleNamespace(read=lambda: "frame")

            def __init__(self):
                self.writes = 0

            def write_log(self, frame, hint=""):
                self.writes += 1
                return "logged"

        pet = Pet()
        log_loop.run(pet, threading.Event(), once=True)
        self.assertEqual(pet.writes, 1)

        pet.camera.read = lambda: (_ for _ in ()).throw(RuntimeError("camera failed"))
        with self.assertRaisesRegex(RuntimeError, "camera failed"):
            log_loop.run(pet, threading.Event(), once=True)

    def test_motion_watcher_triggers_only_on_false_to_true_edges(self):
        class StopAfter(threading.Event):
            def __init__(self):
                super().__init__()
                self.waits = 0

            def wait(self, timeout=None):
                self.waits += 1
                if self.waits >= 4:
                    self.set()
                return self.is_set()

        class Camera:
            quality = 85

            def read(self):
                return np.zeros((16, 16, 3), dtype=np.uint8)

        class Detector:
            def detect(self, frame):
                return [Detection("cat", 0.9, (0, 0, 8, 8))]

        class LLM:
            answers = iter(["是", "是", "否", "是"])

            def chat_vision(self, jpeg, messages):
                return next(self.answers)

        class Pet:
            camera = Camera()
            detector = Detector()
            llm = LLM()

            def __init__(self, root):
                self.config = {
                    "watcher": {
                        "fps": 1000,
                        "triggers": [
                            {
                                "name": "cat-event",
                                "labels": ["cat"],
                                "judge": "is cat on table?",
                                "check_interval_seconds": 0,
                                "cooldown_seconds": 0,
                                "say": ["down"],
                            }
                        ],
                    },
                    "log": {"snapshot_dir": str(root)},
                }
                self.announcements = []
                self.logs = []

            def announce(self, text):
                self.announcements.append(text)

            def save_snapshot(self, frame, tag):
                path = Path(self.config["log"]["snapshot_dir"]) / f"{len(self.logs)}.jpg"
                path.write_bytes(b"snapshot")
                return path

            def write_log(self, frame, prompt=None, hint=""):
                self.logs.append((prompt, hint))
                return "event logged"

        with tempfile.TemporaryDirectory() as tmp:
            stop = StopAfter()
            pet = Pet(tmp)
            motion_watcher.run(pet, stop)
            self.assertEqual(len(pet.logs), 2)
            self.assertEqual(pet.announcements, ["down", "down"])

    def test_voice_loop_runs_wake_vad_stt_agent_and_reply(self):
        chunks = [np.zeros(1600, dtype=np.float32) for _ in range(2)]

        class FakeMic:
            def __init__(self, device):
                self.reads = 0
                self.closed = False

            def read(self):
                self.reads += 1
                if self.reads <= len(chunks):
                    return chunks[self.reads - 1]
                stop.set()
                return None

            def flush(self):
                pass

            def close(self):
                self.closed = True

        class FakeVAD:
            def __init__(self, cfg):
                pass

            def reset(self):
                pass

            def feed(self, chunk):
                return [np.ones(3200, dtype=np.float32)]

        class FakeWake:
            def detect(self, chunk):
                return True

            def reset(self):
                pass

        class FakeSTT:
            def transcribe(self, segment):
                return "recognized words"

        class FakeSpeaker:
            def __init__(self):
                self.speaking = threading.Event()
                self.items = []

            def say(self, text, urgent=False):
                self.items.append((text, urgent))

        class FakeAgent:
            history = []
            images = []

            def chat(self, text, image=None):
                self.images.append(image)
                self.history = [{"role": "user", "content": text}]
                return "agent response"

        class FakeCamera:
            quality = 80

            def read(self):
                return np.zeros((8, 8, 3), dtype=np.uint8)

        class FakePet:
            config = {
                "voice": {
                    "enabled": True,
                    "session_timeout_seconds": 10,
                    "wake_reply": ["wake reply"],
                    "stt": {"type": "test"},
                    "vad": {},
                    "wakeword": {"type": "test"},
                },
                "persona": {"name": "pet"},
            }
            conversation_active = threading.Event()

            def __init__(self):
                self.speaker = FakeSpeaker()
                self.agent = FakeAgent()
                self.memory = None
                self.camera = FakeCamera()

        stop = threading.Event()
        pet = FakePet()
        with patch("workflows.voice_loop.Microphone", FakeMic), patch(
            "workflows.voice_loop.Segmenter", FakeVAD
        ), patch(
            "workflows.voice_loop.create",
            side_effect=lambda kind, cfg: FakeSTT() if kind == "stt" else FakeWake(),
        ):
            voice_loop.run(pet, stop)
        self.assertEqual(
            pet.speaker.items,
            [("wake reply", True), ("agent response", True)],
        )
        self.assertTrue(pet.agent.images[0].startswith(b"\xff\xd8"))
        self.assertFalse(pet.conversation_active.is_set())


if __name__ == "__main__":
    unittest.main()
