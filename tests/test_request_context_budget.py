"""Offline request-window regressions using actual provider payloads."""
import json
import math

import httpx
import pytest

from research.agents.provider import ModelClient, ProviderError
from research.agents.schemas import json_action_schema, tool_definitions


def make_client(api, context, **settings):
    kind = api if api in ('ollama', 'codex_cli') else 'openai'
    return ModelClient({'kind': kind, 'model': 'offline',
        'base_url': 'http://127.0.0.1:1/v1', 'config': {
            'api': api, 'context_window_tokens': context, 'max_output_tokens': context,
            'max_retries': 0, **settings}}, request_guard=settings.get('guard') or (lambda event: None))


MESSAGES = [{'role': 'user', 'content': 'Review the research plan using available tools.'}]


def estimated_tokens(fields):
    return math.ceil(len(json.dumps(fields, ensure_ascii=False).encode('utf-8')) / 3) + 256


def test_all_real_tools_fill_a_tight_responses_window_before_transport():
    events = []
    client = make_client('responses', 8192, guard=events.append)
    for call in (client.build_request, client.complete):
        with pytest.raises(ProviderError) as error:
            call(MESSAGES, tools=tool_definitions(), max_output_tokens=8192)
        assert error.value.code == 'context_window_exceeded'
        assert error.value.usage['input_tokens'] == error.value.usage['output_tokens'] == 0
    assert events == []


def test_responses_window_counts_separate_tools_and_native_replay():
    client = make_client('responses', 13000)
    tools = tool_definitions()
    replay = [{'role': 'assistant', 'content': 'not sent', 'native_output': [
        {'type': 'function_call', 'call_id': 'call-1', 'name': 'read_file',
         'arguments': json.dumps({'path': 'x' * 250})}]},
        {'role': 'tool', 'content': 'observed result', 'native_call_id': 'call-1'}]
    _, payload = client.build_request([*MESSAGES, *replay], tools=tools, max_output_tokens=20000)
    fields = {key: payload[key] for key in ('input', 'tools')}
    assert payload['tools'] == tools
    assert payload['input'][-2]['type'] == 'function_call'
    assert payload['input'][-1]['type'] == 'function_call_output'
    assert estimated_tokens(fields) + payload['max_output_tokens'] == 13000


@pytest.mark.parametrize('api', ['chat_completions', 'ollama'])
def test_json_only_http_modes_reserve_the_fields_they_send(api):
    client = make_client(api, 9000)
    messages = [{'role': 'user', 'content': 'text', 'images': ['a' * 256]}]
    _, payload, allocation = client.prepare_request(messages, tools=tool_definitions())
    assert 'tools' not in payload
    assert ('images' in payload['messages'][-1]) == (api == 'ollama')
    cap = payload['options']['num_predict'] if api == 'ollama' else payload['max_tokens']
    text_messages = [{key: value for key, value in message.items() if key != 'images'}
                     for message in payload['messages']]
    assert cap + estimated_tokens({'messages': text_messages}) == 9000
    assert allocation.get('unestimated_image_inputs', 0) == (1 if api == 'ollama' else 0)


def test_ollama_context_and_allocation_agree_when_declared_and_configured_windows_differ():
    client = make_client('ollama', 22000, context_length=8000,
                         model_capabilities={'context_window_tokens': 16000})
    _, payload, allocation = client.prepare_request(MESSAGES)
    assert payload['options']['num_ctx'] == 8000
    assert payload['options']['num_predict'] + allocation['estimated_input_tokens'] == 8000


@pytest.mark.parametrize('api', ['responses', 'chat_completions', 'ollama'])
def test_base64_image_size_is_not_treated_as_text_tokens(api):
    client = make_client(api, 8192)
    image_data = 'a' * 100000
    if api == 'responses':
        message = {'role': 'user', 'content': [{'type': 'input_image', 'image_url': f'data:image/png;base64,{image_data}'}]}
    elif api == 'chat_completions':
        message = {'role': 'user', 'content': [
            {'type': 'image_url', 'image_url': {'url': f'data:image/png;base64,{image_data}'}}]}
    else:
        message = {'role': 'user', 'content': '', 'images': [image_data]}
    _, payload, allocation = client.prepare_request([message])
    assert image_data in json.dumps(payload)
    assert allocation['unestimated_image_inputs'] == 1
    assert allocation['tokens'] > 0


def test_codex_counts_actual_structured_output_only_when_configured():
    client = make_client('codex_cli', 25000)
    _, payload, plain = client.prepare_request(MESSAGES)
    assert 'response_schema' not in payload
    client.config['_forest_action_schema'] = json_action_schema(['read_file', 'finish'])
    _, payload, structured = client.prepare_request(MESSAGES)
    assert payload['response_schema'] == client.config['_forest_action_schema']
    assert structured['tokens'] < plain['tokens']
    assert structured['tokens'] + structured['estimated_input_tokens'] == 25000


def test_responses_retry_grows_to_schema_aware_ceiling_and_settles_both_requests(monkeypatch):
    events, sent = [], []
    client = make_client('responses', 12000, guard=events.append)
    tools = tool_definitions()
    original_client = httpx.Client

    def process(request):
        payload = json.loads(request.content)
        sent.append(payload)
        first = len(sent) == 1
        value = {'id': f'response-{len(sent)}', 'status': 'incomplete' if first else 'completed',
                 'usage': {'input_tokens': 9100, 'output_tokens': 10}, 'output': [
                     {'type': 'message', 'content': [{'type': 'output_text', 'text': '{"ok":true}'}]}]}
        if first:
            value['incomplete_details'] = {'reason': 'max_output_tokens'}
        return httpx.Response(200, json=value)

    monkeypatch.setattr(httpx, 'Client', lambda **kwargs: original_client(
        transport=httpx.MockTransport(process), **kwargs))
    result = client.complete(MESSAGES, tools=tools, max_output_tokens=1000)
    ceiling = 12000 - estimated_tokens({key: sent[0][key] for key in ('input', 'tools')})
    assert 1000 < ceiling < 2000
    assert [payload['max_output_tokens'] for payload in sent] == [1000, ceiling]
    assert [event['max_output_tokens'] for event in events if event['phase'] == 'before'] == [1000, ceiling]
    assert result['usage']['input_tokens'] == 18200
    assert result['output_recovery']['request_count'] == 2


@pytest.mark.parametrize('remaining', [1, 15, 16])
def test_responses_reserves_the_protocol_minimum_or_rejects_locally(remaining):
    probe = make_client('responses', 20000)
    _, _, original = probe.prepare_request(MESSAGES, tools=tool_definitions())
    context = original['estimated_input_tokens'] + remaining
    events = []
    client = make_client('responses', context, guard=events.append)
    if remaining < 16:
        with pytest.raises(ProviderError) as error:
            client.complete(MESSAGES, tools=tool_definitions())
        assert error.value.code == 'context_window_exceeded'
        assert events == []
    else:
        _, payload = client.build_request(MESSAGES, tools=tool_definitions())
        assert payload['max_output_tokens'] == 16


def test_codex_counts_images_inside_its_json_prompt_as_text():
    client = make_client('codex_cli', 8192)
    messages = [{'role': 'user', 'content': [
        {'type': 'input_image', 'image_url': 'data:image/png;base64,' + 'a' * 100000}]}]
    with pytest.raises(ProviderError) as error:
        client.build_request(messages)
    assert error.value.code == 'context_window_exceeded'
