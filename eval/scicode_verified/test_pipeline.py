import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('verified_pipeline', ROOT / 'pipeline.py')
pipeline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pipeline)


class Response:
    def __init__(self, payload):
        self.payload = payload
    def __enter__(self):
        return io.BytesIO(json.dumps(self.payload).encode())
    def __exit__(self, *args):
        return False


class RequestTests(unittest.TestCase):
    def config(self, protocol='openai_chat'):
        return {'model': {'name': 'test-model', 'base_url': 'https://example.test/v1',
                          'protocol': protocol, 'api_key_env': 'FAKE_TEST_KEY'},
                'generation': {'max_tokens': 123, 'temperature': None, 'top_p': None,
                               'top_k': None, 'reasoning_effort': None, 'stream': False,
                               'api_timeout_seconds': 10, 'extra_body': {}}}

    def test_openai_request_and_invalid_short_response(self):
        seen = []
        def request(req, **kwargs):
            seen.append((req.full_url, json.loads(req.data)))
            return Response({'choices': [{'message': {'content': '!'}, 'finish_reason': 'stop'}]})
        with mock.patch.dict(os.environ, {'FAKE_TEST_KEY': 'dummy'}), mock.patch.object(pipeline.urllib.request, 'urlopen', request):
            with self.assertRaisesRegex(pipeline.GenerationIncomplete, 'one-character'):
                pipeline.generate(self.config(), 'hello')
        self.assertEqual(seen[0][0], 'https://example.test/v1/chat/completions')
        self.assertEqual(seen[0][1]['max_tokens'], 123)
        self.assertEqual(seen[0][1]['messages'][0]['content'], 'hello')

    def test_anthropic_request(self):
        seen = []
        def request(req, **kwargs):
            seen.append((req.full_url, json.loads(req.data)))
            return Response({'content': [{'type': 'text', 'text': 'code'}], 'stop_reason': 'end_turn'})
        with mock.patch.dict(os.environ, {'FAKE_TEST_KEY': 'dummy'}), mock.patch.object(pipeline.urllib.request, 'urlopen', request):
            result = pipeline.generate(self.config('anthropic'), 'hello')
        self.assertEqual(result['content'], 'code')
        self.assertEqual(seen[0][0], 'https://example.test/v1/messages')
        self.assertEqual(seen[0][1]['max_tokens'], 123)

    def test_resume_generation_compatibility(self):
        a = self.config()['generation']
        b = dict(a, workers_per_round=4, api_timeout_seconds=3600)
        a['workers_per_round'] = 1
        self.assertTrue(pipeline.generation_compatible(a, b))
        self.assertFalse(pipeline.generation_compatible(a, dict(b, temperature=0.5)))


class GradingIsolationTests(unittest.TestCase):
    def test_grading_error_excludes_verdict_and_keeps_later_problems_running(self):
        def grade(config, code, cases, step, directory, stop):
            if step == "33.1":
                raise RuntimeError("injected grader exception")
            return {"step_id": step, "passed": True}

        upstream = SimpleNamespace(
            SKIP=set(), build_prompt=lambda *args: "test prompt", extract_code=lambda text: text,
        )
        problems = [
            {"problem_id": problem, "required_dependencies": "", "sub_steps": [
                {"step_number": f"{problem}.{step}", "test_cases": []} for step in range(1, 4)
            ]}
            for problem in range(33, 38)
        ]
        response = {"content": "pass", "reasoning_content": None, "finish_reason": "stop", "usage": {}}
        with (
            tempfile.TemporaryDirectory() as output,
            mock.patch.object(pipeline, "verify_config"),
            mock.patch.object(pipeline, "generate", return_value=response),
            mock.patch.object(pipeline, "grade_step", side_effect=grade),
        ):
            config = {
                "output": output, "model": {"name": "test", "api_key_env": "FAKE_TEST_KEY"},
                "benchmark": {"with_background": True}, "grading": {"workers_per_round": 1},
                "generation": {"workers_per_round": 1, "stop_on_api_error": False},
                "_config_digest": "test",
            }
            stop = threading.Event()
            result = pipeline.run_round(config, upstream, problems, 1, stop)
            error = json.loads((Path(output) / "errors/round_1/grading_33.1.json").read_text())
            self.assertEqual(error["error_message"], "injected grader exception")
            self.assertFalse(list(Path(output).rglob("33.1.score.json")))
        self.assertFalse(stop.is_set())
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(result["steps_total"], 14)
        self.assertEqual(result["incomplete"], [
            {"problem_id": "33", "step": "33.1", "phase": "grading", "error": "RuntimeError"}
        ])
        scores = {row["problem_id"]: row for row in result["results"]}
        self.assertIsNone(scores["33"]["problem_correct"])
        self.assertTrue(all(scores[str(i)]["n_steps_scored"] == 3 for i in range(34, 38)))


if __name__ == '__main__':
    unittest.main()
