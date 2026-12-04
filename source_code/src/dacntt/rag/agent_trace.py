"""Full record of one request: every model call with its input, hidden reasoning and output, every judgment of a
draft, and every pipeline step, in the order they happened (ResearchSession with full_trace=True).

The benchmark records keep counts and outputs only; the demo keeps this record so a reader can follow how the agent
reached its answer, including the drafts it replaced.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
import threading
from typing import Any

CALL_FIELDS = ('reasoning', 'complete', 'stop_reason', 'input_tokens', 'output_tokens', 'reasoning_tokens', 'seconds')


Listener = Callable[[int, dict[str, Any], Any], None]


class AgentRecorder:
    """Events of the request running in the current thread. Nothing is recorded outside start() and stop(), so the
    start-up contracts of the gate and parallel requests of a benchmark never mix into a request's record.

    A `listener` given to start() sees each event as it happens (the demo shows the steps while the agent works): a
    step with its content, a judged draft, and a model call once the pipeline has named its stage (CallLog).
    """

    def __init__(self) -> None:
        self._local = threading.local()

    def start(self, listener: Listener | None = None) -> None:
        self._local.events, self._local.listener = [], listener

    def stop(self) -> list[dict[str, Any]]:
        events = getattr(self._local, 'events', None) or []
        self._local.events = self._local.listener = None
        return events

    def add(self, kind: str, detail: Any = None, **fields: Any) -> int | None:
        """Append one event and return its number (1-based), or None when no request is being recorded."""
        events = getattr(self._local, 'events', None)
        if events is None:
            return None
        events.append({'kind': kind, **fields})
        if kind != 'model_call':
            self._tell(len(events), detail)
        return len(events)

    def named(self, number: int, stage: str | None) -> None:
        """Name the stage of model call `number`, known only once its call record is kept."""
        events = getattr(self._local, 'events', None)
        if events is not None and 0 < number <= len(events):
            events[number - 1]['stage'] = stage
            self._tell(number)

    def _tell(self, number: int, detail: Any = None) -> None:
        listener = getattr(self._local, 'listener', None)
        if listener is None:
            return
        try:
            listener(number, self._local.events[number - 1], detail)
        except Exception:
            # Showing the work must never stop it.
            self._local.listener = None


class TracedGenerator:
    """The generator with each generate() call recorded as a 'model_call' event.

    The response gains 'call', the number of its event. Every call record of the pipeline copies the response's fields,
    so the stage that made a call can be read back from result['model_calls'] (agent_events).
    """

    def __init__(self, generator: Any, recorder: AgentRecorder) -> None:
        self.generator, self.recorder = generator, recorder

    def generate(self, messages: Sequence[Mapping[str, str]], *args: Any, **options: Any) -> dict[str, Any]:
        sent = [dict(m) for m in messages]
        try:
            response = self.generator.generate(messages, *args, **options)
        except Exception as error:
            self.recorder.add('model_call', messages=sent, options=_plain(options), error=f'{type(error).__name__}: {error}'[:500])
            raise
        number = self.recorder.add('model_call', messages=sent, options=_plain(options),
                                   output=response.get('raw_answer'), reasoning_text=response.get('reasoning_text'),
                                   **{k: response.get(k) for k in CALL_FIELDS})
        return {**response, 'call': number} if number else response

    def __getattr__(self, name: str) -> Any:
        return getattr(self.generator, name)


class StepLog(list):
    """The request's step list (result['trace']); each appended step is also a 'step' event holding its index, so the
    record places it between the model calls and judgments around it without a second copy."""

    def __init__(self, recorder: AgentRecorder) -> None:
        super().__init__()
        self.recorder = recorder

    def append(self, step: Any) -> None:
        super().append(step)
        self.recorder.add('step', step, trace_index=len(self) - 1)

    def extend(self, steps: Iterable[Any]) -> None:
        for step in steps:
            self.append(step)


class CallLog(list):
    """The request's call records (result['model_calls']); a record that names a traced call ('call') gives its stage
    to that call's event."""

    def __init__(self, recorder: AgentRecorder) -> None:
        super().__init__()
        self.recorder = recorder

    def append(self, record: Any) -> None:
        super().append(record)
        if isinstance(record, Mapping) and record.get('call'):
            self.recorder.named(record['call'], record.get('stage'))

    def extend(self, records: Iterable[Any]) -> None:
        for record in records:
            self.append(record)


def claim_summary(verdict: Mapping[str, Any]) -> dict[str, Any]:
    """What one claim's judgment says, for the record of a draft."""
    judge = verdict.get('judge') or {}
    translation = verdict.get('translation') or {}
    summary = {'claim': verdict.get('claim'), 'status': verdict.get('status'), 'reason': verdict.get('failure'),
               'rule': verdict.get('rule'), 'path': verdict.get('path'),
               'citations': list(verdict.get('supporting_citations') or []),
               'blocked_by': list(verdict.get('blocked_by') or [])}
    if judge.get('label'):
        summary['judge'] = {'label': judge['label'], 'accepted': judge.get('accepted'), 'quote': judge.get('quote'),
                            'failures': judge.get('failures', [])}
    if translation.get('english'):
        summary['translation'] = {'english': translation['english'],
                                  'back_translation': translation.get('back_translation'),
                                  'failures': translation.get('failures', [])}
    if verdict.get('givens'):
        summary['givens'] = verdict['givens']
    return summary


def draft_judgment(answer: str, outcome: Mapping[str, Any]) -> dict[str, Any]:
    """The 'verification' event of one judged draft."""
    check = outcome.get('check') or {}
    return {'answer': answer, 'state': outcome.get('state'), 'reason': outcome.get('reason'),
            'checks': list(check.get('reasons') or []),
            'claims': [claim_summary(v) for v in outcome.get('claims') or []]}


def agent_events(events: Sequence[Mapping[str, Any]], calls: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The recorded events with each model call named by the stage that made it."""
    stages = {c['call']: c.get('stage') for c in calls if c.get('call')}
    return [{**e, 'stage': stages.get(n)} if e['kind'] == 'model_call' else dict(e)
            for n, e in enumerate(events, 1)]


def _plain(options: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in options.items() if v is None or isinstance(v, (str, int, float, bool))}
