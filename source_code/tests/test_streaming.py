"""A draft shown while it is written, and the agent's steps shown as they happen."""
from copy import deepcopy
import json
import unittest

from colab.runtime import demo
from dacntt.rag.session import ResearchSession
from dacntt.verification.pipeline import ClaimGate
from colab.runtime.serving import StreamReader
from test_colab import DOCS, QUESTION, ROOT, VERIFIED, FakeGenerator, FakeNLI

HEAD = b'HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n'


def chunked(*events: dict) -> bytes:
    body = b''
    for event in events:
        data = f'data: {json.dumps(event)}\n\n'.encode()
        body += f'{len(data):x}\r\n'.encode() + data + b'\r\n'
    done = b'data: [DONE]\n\n'
    return body + f'{len(done):x}\r\n'.encode() + done + b'\r\n0\r\n\r\n'


class StreamReaderTests(unittest.TestCase):
    def test_events_split_anywhere_give_the_plain_reply(self):
        stream = HEAD + chunked({'choices': [{'text': 'Suy nghĩ</think>'}]}, {'choices': [{'text': 'Trả lời'}]},
                                {'choices': [{'text': '.', 'finish_reason': 'stop'}]},
                                {'choices': [], 'usage': {'prompt_tokens': 5, 'completion_tokens': 9}})
        seen = []
        reader = StreamReader(seen.append)
        for k in range(0, len(stream), 7):
            reader.feed(stream[k:k + 7])
        self.assertEqual(seen, ['Suy nghĩ</think>', 'Suy nghĩ</think>Trả lời', 'Suy nghĩ</think>Trả lời.'])
        reply = reader.result()
        body = json.loads(reply['body'])
        self.assertEqual(reply['status'], 200)
        self.assertEqual(body['choices'][0], {'text': 'Suy nghĩ</think>Trả lời.', 'finish_reason': 'stop'})
        self.assertEqual(body['usage']['completion_tokens'], 9)

    def test_an_error_reply_and_a_failing_listener(self):
        reader = StreamReader(print)
        reader.feed(b'HTTP/1.1 400 Bad Request\r\nContent-Length: 11\r\n\r\n{"error":1}')
        self.assertEqual(reader.result(), {'status': 400, 'body': b'{"error":1}'})

        def broken(text):
            raise ValueError('display failed')
        reader = StreamReader(broken)
        reader.feed(HEAD + chunked({'choices': [{'text': 'A'}]}, {'choices': [{'text': 'B', 'finish_reason': 'stop'}]}))
        self.assertIsNone(reader.on_text)
        self.assertEqual(json.loads(reader.result()['body'])['choices'][0]['text'], 'AB')
        self.assertEqual(StreamReader(print).result()['error'].__class__, ValueError)


class Streaming(FakeGenerator):
    streams = True

    def generate(self, messages, reasoning='off', max_new_tokens=None, on_text=None):
        result = super().generate(messages, reasoning, max_new_tokens)
        if messages[0]['content'].startswith('Bạn là trợ lý'):
            result = {**result, 'raw_answer': VERIFIED, 'reasoning_text': 'Đọc [1].'}
            if on_text is not None:
                whole = 'Đọc [1].</think>' + VERIFIED
                for end in (4, 16, len(whole)):
                    on_text(whole[:end])
        return result


class LiveAgentTests(unittest.TestCase):
    def session(self, generator, **options):
        session = ResearchSession(ROOT, generator=generator, gate=ClaimGate(FakeNLI()), display_policy='annotate',
                                  **options)
        session._fuse = lambda rankings, top_k: deepcopy(DOCS)
        return session

    def test_a_streaming_generator_passes_each_draft_while_it_is_written(self):
        written = []
        result = self.session(Streaming()).answer(QUESTION, method='bm25', reasoning='low',
                                                  on_text=lambda stage, text: written.append((stage, text)))
        self.assertEqual([s for s, _ in written], ['answer'] * 3)
        self.assertTrue(written[-1][1].endswith(VERIFIED))
        self.assertEqual(result['raw_answer'], VERIFIED)
        # A generator that cannot stream is called as before.
        before = len(written)
        plain = self.session(FakeGenerator()).answer(QUESTION, method='bm25', on_text=lambda *a: written.append(a))
        self.assertTrue(plain['display']['state'])
        self.assertEqual(len(written), before)

    def test_steps_are_seen_as_they_happen_and_shown_in_the_timeline(self):
        events, steps = {}, {}

        def happened(number, event, detail=None):
            events[number] = event
            if event['kind'] == 'step':
                steps[event['trace_index']] = detail
        result = self.session(Streaming(), full_trace=True).answer(QUESTION, method='bm25', reasoning='low',
                                                                   on_event=happened)
        self.assertEqual(len(events), len(result['agent_trace']))
        self.assertTrue(all(e.get('stage') for e in events.values() if e['kind'] == 'model_call'))
        live = demo.live_steps(events, steps)
        self.assertEqual([s['title'] for s in live][:3], ['Kiểm tra phạm vi câu hỏi', 'Tìm tài liệu liên quan',
                                                          'Suy luận và viết bản nháp'])
        html = demo.render_progress({}, ['route'], 1.0, QUESTION, {'stage': 'answer', 'text': 'Đọc [1]'}, 'low', live)
        self.assertIn('Các bước agent đã làm', html)
        self.assertIn('Đang suy nghĩ', html)

    def test_the_live_view_folds_the_reasoning_once_the_answer_starts(self):
        thinking = demo.render_live({'stage': 'answer', 'text': 'Đọc nguồn [1]'}, 'medium')
        self.assertIn('Đang suy nghĩ', thinking)
        self.assertNotIn('dx-caret', thinking)
        writing = demo.render_live({'stage': 'answer', 'text': 'Đọc nguồn</think>HbA1c phản ánh', 'thought': 4.2},
                                   'medium')
        self.assertIn('Đã suy nghĩ trong 4,2 giây', writing)
        self.assertIn('HbA1c phản ánh<span class="dx-caret"></span></p>', writing)
        self.assertNotIn('Đang suy nghĩ', demo.render_live({'stage': 'answer', 'text': 'Trả lời'}, 'off'))
        self.assertEqual(demo.render_live({}, 'low'), '')


if __name__ == '__main__':
    unittest.main()
