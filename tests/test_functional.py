import tempfile
import threading
import time
import unittest
import wave
from datetime import datetime as real_datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from core.app import Pet
from core.agent import Agent, MoodState
from core.base import Detection
from core.knowledge import FileKnowledge
from core.intent import IntentRouter
from core.llm_client import LLMClient
from core.memory import LogStore
from core.observability import Tracing
from core.speaker import Speaker
from core.tts import CosyVoiceTTS, PiperTTS, split_sentences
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
    def test_intent_router_rules_and_mixed_intents(self):
        router = IntentRouter(config={"semantic_fallback": False})
        self.assertEqual(router.classify("陪我聊会儿").intent, "conversation")
        visual = router.classify("看看现在摄像头里的猫在干什么")
        self.assertEqual(visual.intent, "visual")
        self.assertTrue(visual.need_camera)
        remembered = router.classify("你还记得我之前告诉你的事情吗")
        self.assertTrue(remembered.need_memory)
        mixed = router.classify("刚才那只猫现在还在桌上吗")
        self.assertEqual(mixed.intent, "mixed")
        self.assertTrue(mixed.need_camera and mixed.need_memory)

    def test_intent_router_embedding_tie_falls_back_safely(self):
        class EmbeddingLLM:
            def embed(self, texts):
                vectors = []
                for text in texts:
                    if text == "这":
                        vectors.append(np.array([1.0, 1.0, 0.0], dtype=np.float32))
                    elif "看看" in text:
                        vectors.append(np.array([1.0, 0.0, 0.0], dtype=np.float32))
                    elif "记得" in text:
                        vectors.append(np.array([0.0, 1.0, 0.0], dtype=np.float32))
                    else:
                        vectors.append(np.array([0.0, 0.0, 1.0], dtype=np.float32))
                return vectors

        router = IntentRouter(
            EmbeddingLLM(), config={"semantic_fallback": True, "threshold": 0.01, "margin": 0.08}
        )
        decision = router.classify("这")
        self.assertEqual(decision.intent, "conversation")
        self.assertTrue(decision.fallback)
        self.assertEqual(decision.reason, "semantic_low_margin")

    def test_trace_spans_persist_parentage_and_default_redaction(self):
        with tempfile.TemporaryDirectory() as tmp:
            tracing = Tracing({"db_path": str(Path(tmp) / "traces.db")})
            with tracing.span("user.turn", attributes=tracing.attributes(
                text="我的普通消息", source="ui"
            )):
                with tracing.span("intent.route", attributes={"route.intent": "conversation"}):
                    pass
            rows = tracing.recent()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["source"], "ui")
            item = tracing.get_trace(rows[0]["trace_id"])
            self.assertEqual({s["name"] for s in item["spans"]}, {"user.turn", "intent.route"})
            self.assertEqual(item["attributes"]["input_summary"], "text chars=6")
            child = next(s for s in item["spans"] if s["name"] == "intent.route")
            self.assertTrue(child["parent_span_id"])
            tracing.close()

    def test_trace_optional_text_capture_redacts_secrets_and_contact_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            tracing = Tracing({
                "db_path": str(Path(tmp) / "traces.db"), "capture_content": True,
            })
            summary = tracing.attributes(
                text="联系13812345678或user@example.com，api_key=sk-1234567890123456"
            )["input_summary"]
            self.assertIn("[PII]", summary)
            self.assertIn("[REDACTED]", summary)
            self.assertNotIn("13812345678", summary)
            self.assertNotIn("user@example.com", summary)
            self.assertNotIn("sk-1234567890123456", summary)
            tracing.close()

    def test_chat_and_embedding_token_usage_are_aggregated_per_trace(self):
        with tempfile.TemporaryDirectory() as tmp:
            tracing = Tracing({"db_path": str(Path(tmp) / "traces.db")})
            llm = LLMClient.__new__(LLMClient)
            llm.tracing = tracing
            llm.model = "chat-model"
            llm.embedding_model = "embedding-model"
            llm.max_tokens = 32
            chat_response = SimpleNamespace(
                usage=SimpleNamespace(prompt_tokens=7, completion_tokens=2, total_tokens=9),
                choices=[SimpleNamespace(message=message("reply"))],
            )
            embedding_response = SimpleNamespace(
                usage=SimpleNamespace(prompt_tokens=5, total_tokens=5),
                data=[SimpleNamespace(embedding=[1.0, 0.0])],
            )
            llm._client = SimpleNamespace(
                chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_: chat_response))
            )
            llm._embed_client = SimpleNamespace(
                embeddings=SimpleNamespace(create=lambda **_: embedding_response)
            )

            with tracing.span("user.turn", attributes={"source": "test"}):
                llm.complete([{"role": "user", "content": "hello"}])
                llm.embed(["hello"])

            trace = tracing.recent(1)[0]
            usage = trace["token_usage"]
            self.assertEqual(usage["prompt_tokens"], 12)
            self.assertEqual(usage["completion_tokens"], 2)
            self.assertEqual(usage["total_tokens"], 14)
            self.assertEqual(usage["calls"], 2)
            self.assertEqual(usage["usage_calls"], 2)
            self.assertEqual(usage["missing_calls"], 0)
            self.assertTrue(usage["available"])
            self.assertEqual(usage["by_model"]["chat-model"]["total_tokens"], 9)
            self.assertEqual(usage["by_model"]["embedding-model"]["total_tokens"], 5)
            detail = tracing.get_trace(trace["trace_id"])
            self.assertEqual(detail["token_usage"], usage)
            tracing.close()

    def test_trace_reports_missing_provider_token_usage(self):
        with tempfile.TemporaryDirectory() as tmp:
            tracing = Tracing({"db_path": str(Path(tmp) / "traces.db")})
            llm = LLMClient.__new__(LLMClient)
            llm.tracing = tracing
            llm.model = "provider-without-usage"
            llm.max_tokens = 32
            llm._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
                create=lambda **_: SimpleNamespace(usage=None, choices=[SimpleNamespace(message=message("reply"))])
            )))
            with tracing.span("user.turn", attributes={"source": "test"}):
                llm.complete([{"role": "user", "content": "hello"}])
            usage = tracing.recent(1)[0]["token_usage"]
            self.assertEqual(usage["calls"], 1)
            self.assertEqual(usage["usage_calls"], 0)
            self.assertEqual(usage["missing_calls"], 1)
            self.assertFalse(usage["available"])
            tracing.close()

    def test_pet_respond_routes_camera_only_for_visual_turns(self):
        with tempfile.TemporaryDirectory() as tmp:
            tracing = Tracing({"db_path": str(Path(tmp) / "traces.db")})

            class FakeCamera:
                quality = 80

                def __init__(self):
                    self.reads = 0

                def read(self):
                    self.reads += 1
                    return np.zeros((8, 8, 3), dtype=np.uint8)

            class FakeAgent:
                def __init__(self):
                    self.calls = []

                def chat(self, text, image=None, route=None):
                    self.calls.append((text, image, route))
                    return "reply"

            from core.app import Pet
            pet = Pet.__new__(Pet)
            pet.tracing = tracing
            pet.intent_router = IntentRouter(config={"semantic_fallback": False})
            fake_camera = FakeCamera()
            pet._camera = fake_camera
            pet.agent = FakeAgent()
            pet.speaker = None

            with patch("core.app.encode_jpeg", return_value=b"jpeg"):
                self.assertEqual(pet.respond("陪我聊会儿"), "reply")
                self.assertEqual(fake_camera.reads, 0)
                self.assertIsNone(pet.agent.calls[-1][1])
                self.assertEqual(pet.respond("看看现在摄像头里的猫在干什么"), "reply")
                self.assertEqual(fake_camera.reads, 1)
                self.assertEqual(pet.agent.calls[-1][1], b"jpeg")

            rows = tracing.recent()
            self.assertEqual(len(rows), 2)
            self.assertEqual({row["intent"] for row in rows}, {"conversation", "visual"})
            tracing.close()

    def test_piper_plays_generated_audio(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "voice.onnx"
            model.touch()
            tts = PiperTTS({"model": str(model)})
            audio_started = []
            tts.on_audio_start = audio_started.append

            def write_audio(args, **_kwargs):
                output = Path(args[args.index("--output_file") + 1])
                with wave.open(str(output), "wb") as wav:
                    wav.setnchannels(1)
                    wav.setsampwidth(2)
                    wav.setframerate(16000)
                    wav.writeframes(np.zeros(160, dtype=np.int16).tobytes())

            with patch("core.tts.subprocess.run", side_effect=write_audio), patch(
                "sounddevice.play"
            ) as play, patch("sounddevice.wait") as wait:
                tts.speak("测试播报")

            play.assert_called_once()
            self.assertEqual(play.call_args.args[1], 16000)
            wait.assert_called_once_with()
            self.assertAlmostEqual(audio_started[0], 0.01)

    def test_split_sentences_merges_short_pieces(self):
        self.assertEqual(
            split_sentences("好。今天天气真不错！我们一起出去玩一会儿吧。"),
            ["好。今天天气真不错！", "我们一起出去玩一会儿吧。"],
        )
        # 末尾不足 min_chars 的短句并入前一句
        self.assertEqual(split_sentences("今天天气真不错！好。"), ["今天天气真不错！好。"])
        self.assertEqual(split_sentences("嗯。"), ["嗯。"])
        self.assertEqual(split_sentences("  \n "), [])

    def test_cosyvoice_instruct_posts_form_and_plays_raw_pcm(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref = Path(tmp) / "ref.wav"
            ref.write_bytes(b"RIFFfake")
            tts = CosyVoiceTTS({"ref_audio": str(ref), "instruct": "用河南话说这句话"})
            audio_started = []
            tts.on_audio_start = audio_started.append
            pcm = np.zeros(2400, dtype=np.int16).tobytes()
            response = SimpleNamespace(content=pcm, raise_for_status=lambda: None)
            with patch("requests.post", return_value=response) as post, patch(
                "sounddevice.OutputStream"
            ) as stream_cls:
                tts.speak("今天下班以后，咱们一起去吃烩面吧。")

            self.assertTrue(post.call_args.args[0].endswith("/inference_instruct2"))
            self.assertEqual(post.call_args.kwargs["data"]["instruct_text"], "用河南话说这句话<|endofprompt|>")
            self.assertIn("prompt_wav", post.call_args.kwargs["files"])
            self.assertEqual(stream_cls.call_args.kwargs["samplerate"], 24000)
            stream = stream_cls.return_value
            stream.write.assert_called_once()
            stream.stop.assert_called_once_with()
            self.assertAlmostEqual(audio_started[0], 0.1)

    def test_cosyvoice_preset_voice_uses_form_not_json(self):
        tts = CosyVoiceTTS({"voice": "中文女"})
        response = SimpleNamespace(content=b"\x00\x00\x00", raise_for_status=lambda: None)
        with patch("requests.post", return_value=response) as post:
            pcm = tts._synthesize("你好")
        self.assertTrue(post.call_args.args[0].endswith("/inference_sft"))
        self.assertNotIn("json", post.call_args.kwargs)
        self.assertEqual(post.call_args.kwargs["data"], {"tts_text": "你好", "spk_id": "中文女"})
        self.assertEqual(len(pcm), 1)  # 奇数字节被截成完整的 int16 样本

    def test_cosyvoice_rejects_incomplete_config(self):
        with self.assertRaises(ValueError):
            CosyVoiceTTS({"instruct": "用河南话说这句话"})
        with tempfile.TemporaryDirectory() as tmp:
            ref = Path(tmp) / "ref.wav"
            ref.write_bytes(b"x")
            with self.assertRaises(ValueError):
                CosyVoiceTTS({"ref_audio": str(ref)})

    def test_pet_camera_is_initialized_once_across_threads(self):
        pet = Pet.__new__(Pet)
        pet.config = {}
        pet._camera = None
        pet._camera_lock = threading.Lock()
        barrier = threading.Barrier(5)
        created = []

        def make_camera(_config):
            time.sleep(0.02)
            camera = object()
            created.append(camera)
            return camera

        results = []
        with patch("core.app.Camera", side_effect=make_camera):
            threads = [
                threading.Thread(target=lambda: (barrier.wait(), results.append(pet.camera)))
                for _ in range(5)
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()

        self.assertEqual(len(created), 1)
        self.assertEqual(len(results), 5)
        self.assertTrue(all(camera is created[0] for camera in results))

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

    def test_yolo_detect_filters_classes_but_detect_all_shows_everything(self):
        from core.detectors import YoloDetector

        def box(cls_id, conf, xyxy):
            return SimpleNamespace(
                cls=[cls_id],
                conf=[conf],
                xyxy=[SimpleNamespace(tolist=lambda xyxy=xyxy: xyxy)],
            )

        result = SimpleNamespace(
            names={0: "person", 1: "cat"},
            boxes=[box(0, 0.8, [0, 0, 5, 5]), box(1, 0.9, [1, 1, 6, 6])],
        )
        detector = YoloDetector.__new__(YoloDetector)
        detector.model = SimpleNamespace(predict=lambda *a, **k: [result])
        detector.conf, detector.imgsz, detector.device = 0.25, 640, None
        detector._lock = threading.Lock()

        detector.classes = {"cat"}
        self.assertEqual([d.label for d in detector.detect(None)], ["cat"])
        self.assertEqual([d.label for d in detector.detect_all(None)], ["person", "cat"])
        detector.classes = None
        self.assertEqual([d.label for d in detector.detect(None)], ["person", "cat"])

    def test_draw_detections_highlights_only_focus_labels(self):
        from workflows.preview import FOCUS_COLOR, OTHER_COLOR, draw_detections

        frame = np.zeros((40, 40, 3), dtype=np.uint8)
        draw_detections(
            frame,
            [Detection("cat", 0.9, (2, 20, 18, 38)), Detection("person", 0.8, (22, 20, 38, 38))],
            focus={"cat"},
        )
        self.assertEqual(tuple(frame[30, 2]), FOCUS_COLOR)
        self.assertEqual(tuple(frame[30, 22]), OTHER_COLOR)

    def test_camera_stream_publishes_annotated_jpeg_with_all_detections(self):
        from workflows.preview import CameraStream

        class Detector:
            classes = {"cat"}

            def detect(self, frame):
                raise AssertionError("display must not use the class-filtered detect()")

            def detect_all(self, frame):
                return [Detection("person", 0.8, (2, 2, 10, 10))]

        pet = SimpleNamespace(
            detector=Detector(),
            camera=SimpleNamespace(read=lambda: np.zeros((32, 32, 3), dtype=np.uint8)),
        )
        stream = CameraStream(pet, fps=100)
        stream.start()
        try:
            seq, jpeg = stream.wait_frame(0, timeout=5)
        finally:
            stream.stop()
        self.assertGreater(seq, 0)
        self.assertTrue(jpeg.startswith(b"\xff\xd8"))

    def test_ui_server_serves_mjpeg_stream_and_static_files(self):
        import urllib.request

        import main as app_main

        class FakeStream:
            def __init__(self):
                self.calls = 0

            def wait_frame(self, last_seq, timeout=5.0):
                self.calls += 1
                if self.calls > 1:
                    raise ConnectionResetError
                return 1, b"\xff\xd8jpegdata"

        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "hello.txt").write_text("hi", encoding="utf-8")
            port = app_main.start_ui_server(Path(tmp), stream=FakeStream())
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/hello.txt", timeout=5) as r:
                self.assertEqual(r.read(), b"hi")
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/camera.mjpg", timeout=5) as r:
                self.assertIn("multipart/x-mixed-replace", r.headers["Content-Type"])
                self.assertIn(b"\xff\xd8jpegdata", r.read())

    def test_ui_server_streams_real_camera_stream_connected_before_first_frame(self):
        import http.client
        import time

        import main as app_main
        from workflows.preview import CameraStream

        def slow_read():
            time.sleep(0.5)
            return np.zeros((32, 32, 3), dtype=np.uint8)

        pet = SimpleNamespace(
            detector=SimpleNamespace(classes={"cat"}, detect_all=lambda frame: []),
            camera=SimpleNamespace(read=slow_read),
        )
        stream = CameraStream(pet, fps=20)
        stream.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                port = app_main.start_ui_server(Path(tmp), stream=stream)
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                conn.request("GET", "/camera.mjpg")
                resp = conn.getresponse()
                data = b""
                while b"\xff\xd8" not in data:
                    chunk = resp.read1(4096)
                    self.assertTrue(chunk, "stream closed before any frame arrived")
                    data += chunk
                conn.close()
        finally:
            stream.stop()
        self.assertIn(b"--frame", data)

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
                return False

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
            wake_requested = threading.Event()

            def __init__(self):
                self.wake_requested.set()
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
