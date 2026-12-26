"""Unit tests for tool-call parsing (both model formats) and inbound normalization."""

from __future__ import annotations

import json
import time

import pytest

from mlx_dspark.tools import naked_call_at, normalize_tool_messages, parse_tool_calls


def test_hermes_single():
    text = 'Sure.<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris", "unit": "c"}}\n</tool_call>'
    tcs, cleaned = parse_tool_calls(text)
    assert len(tcs) == 1
    assert tcs[0]["type"] == "function" and tcs[0]["id"].startswith("call_")
    assert tcs[0]["function"]["name"] == "get_weather"
    assert json.loads(tcs[0]["function"]["arguments"]) == {"city": "Paris", "unit": "c"}
    assert cleaned == "Sure."


def test_hermes_multiple():
    text = ('<tool_call>{"name":"a","arguments":{}}</tool_call>'
            '<tool_call>{"name":"b","arguments":{"x":1}}</tool_call>')
    tcs, _ = parse_tool_calls(text)
    assert [t["function"]["name"] for t in tcs] == ["a", "b"]
    assert json.loads(tcs[1]["function"]["arguments"]) == {"x": 1}


def test_hermes_malformed_json_skipped():
    tcs, cleaned = parse_tool_calls('<tool_call>{not json}</tool_call>tail')
    assert tcs == [] and "tail" in cleaned


def test_gemma_scalars_and_strings():
    text = '<|tool_call>call:get_weather{city:<|"|>Paris<|"|>,unit:<|"|>c<|"|>,days:3,live:true}<tool_call|>'
    tcs, cleaned = parse_tool_calls(text)
    assert len(tcs) == 1 and tcs[0]["function"]["name"] == "get_weather"
    assert json.loads(tcs[0]["function"]["arguments"]) == {
        "city": "Paris", "unit": "c", "days": 3, "live": True}
    assert cleaned == ""


def test_gemma_comma_inside_string():
    text = '<|tool_call>call:say{msg:<|"|>hello, world<|"|>}<tool_call|>'
    tcs, _ = parse_tool_calls(text)
    assert json.loads(tcs[0]["function"]["arguments"]) == {"msg": "hello, world"}


def test_no_tool_call():
    tcs, cleaned = parse_tool_calls("just a normal answer")
    assert tcs == [] and cleaned == "just a normal answer"


def test_lfm2_single():
    text = 'Let me check.<|tool_call_start|>[get_weather(city="Paris", days=3, live=true)]<|tool_call_end|>'
    tcs, cleaned = parse_tool_calls(text)
    assert len(tcs) == 1 and tcs[0]["function"]["name"] == "get_weather"
    # `true` is not valid Python; the model emits Python literals (`True`) — but be tolerant of
    # either since some templates echo JSON booleans. `days`/`city` must always parse.
    args = json.loads(tcs[0]["function"]["arguments"])
    assert args["city"] == "Paris" and args["days"] == 3
    assert cleaned == "Let me check."


def test_lfm2_python_literals():
    text = '<|tool_call_start|>[f(flag=True, none=None, ratio=0.5)]<|tool_call_end|>'
    tcs, _ = parse_tool_calls(text)
    assert json.loads(tcs[0]["function"]["arguments"]) == {"flag": True, "none": None, "ratio": 0.5}


def test_lfm2_multiple_calls_in_list():
    text = '<|tool_call_start|>[a(), b(x=1)]<|tool_call_end|>'
    tcs, cleaned = parse_tool_calls(text)
    assert [t["function"]["name"] for t in tcs] == ["a", "b"]
    assert json.loads(tcs[1]["function"]["arguments"]) == {"x": 1}
    assert cleaned == ""


def test_lfm2_comma_inside_string():
    # The whole point of ast over a regex: a quoted comma must not split arguments.
    text = '<|tool_call_start|>[say(msg="hello, world", n=2)]<|tool_call_end|>'
    tcs, _ = parse_tool_calls(text)
    assert json.loads(tcs[0]["function"]["arguments"]) == {"msg": "hello, world", "n": 2}


def test_lfm2_nested_collection_arg():
    text = '<|tool_call_start|>[q(filters={"tag": "x", "ids": [1, 2]})]<|tool_call_end|>'
    tcs, _ = parse_tool_calls(text)
    assert json.loads(tcs[0]["function"]["arguments"]) == {"filters": {"tag": "x", "ids": [1, 2]}}


def test_lfm2_positional_mapped_by_schema():
    text = '<|tool_call_start|>[get_weather("Paris", 3)]<|tool_call_end|>'
    schemas = {"get_weather": {"location": "string", "days": "integer"}}
    tcs, _ = parse_tool_calls(text, schemas)
    assert json.loads(tcs[0]["function"]["arguments"]) == {"location": "Paris", "days": 3}


def test_lfm2_truncated_call_no_raise():
    # Cut off at max_tokens mid-argument: no exception, no raw markup leaks into the text.
    text = 'ok<|tool_call_start|>[get_weather(city="Par'
    tcs, cleaned = parse_tool_calls(text)
    assert tcs == [] and cleaned == "ok"


def test_minicpm5_single_typed_by_schema():
    text = ('Let me check.<function name="get_weather"><param name="city">Paris</param>'
            '<param name="days">3</param><param name="live">true</param></function>')
    schemas = {"get_weather": {"city": "string", "days": "integer", "live": "boolean"}}
    tcs, cleaned = parse_tool_calls(text, schemas)
    assert len(tcs) == 1 and tcs[0]["function"]["name"] == "get_weather"
    assert json.loads(tcs[0]["function"]["arguments"]) == {"city": "Paris", "days": 3, "live": True}
    assert cleaned == "Let me check."


def test_minicpm5_cdata_multiline_value_kept_verbatim():
    code = 'if a < b:\n    print("x & y")\n'
    text = ('<function name="write_file"><param name="path">/tmp/a.py</param>'
            f'<param name="content"><![CDATA[{code}]]></param></function>')
    tcs, cleaned = parse_tool_calls(text, {"write_file": {"path": "string", "content": "string"}})
    args = json.loads(tcs[0]["function"]["arguments"])
    assert args == {"path": "/tmp/a.py", "content": code}
    assert cleaned == ""


def test_minicpm5_multiple_calls_and_no_schema_heuristics():
    text = ('<function name="a"><param name="n">7</param></function>\n'
            '<function name="b"><param name="s">hello world</param></function>')
    tcs, cleaned = parse_tool_calls(text)
    assert [t["function"]["name"] for t in tcs] == ["a", "b"]
    assert json.loads(tcs[0]["function"]["arguments"]) == {"n": 7}
    assert json.loads(tcs[1]["function"]["arguments"]) == {"s": "hello world"}
    assert cleaned == ""


def test_minicpm5_truncated_call_parses_and_prose_is_cut():
    text = 'Sure.<function name="a"><param name="n">7</param>'
    tcs, cleaned = parse_tool_calls(text)
    assert len(tcs) == 1 and json.loads(tcs[0]["function"]["arguments"]) == {"n": 7}
    assert cleaned == "Sure."


def test_minicpm5_does_not_shadow_ornith_xml_form():
    text = '<tool_call>\n<function=f>\n<parameter=k>\nv\n</parameter>\n</function>\n</tool_call>'
    tcs, _ = parse_tool_calls(text)
    assert len(tcs) == 1 and json.loads(tcs[0]["function"]["arguments"]) == {"k": "v"}


def test_normalize_arguments_string_to_dict():
    msgs = [{"role": "assistant", "content": None,
             "tool_calls": [{"type": "function",
                             "function": {"name": "f", "arguments": '{"a": 1}'}}]}]
    n = normalize_tool_messages(msgs)
    assert n[0]["content"] == ""                       # null content coerced to ""
    assert n[0]["tool_calls"][0]["function"]["arguments"] == {"a": 1}


def test_normalize_leaves_plain_messages():
    n = normalize_tool_messages([{"role": "user", "content": "hi"}])
    assert n[0] == {"role": "user", "content": "hi"}


def test_normalize_list_content_to_string():
    # OpenAI structured-content parts — what Pi/Continue/Cline & OpenAI SDKs send.
    # A list reaching the chat template errors as "'list object' has no attribute 'startswith'".
    msgs = [{"role": "user", "content": [{"type": "text", "text": "Hello there"}]}]
    n = normalize_tool_messages(msgs)
    assert n[0]["content"] == "Hello there"


def test_normalize_list_content_multipart_drops_nontext():
    msgs = [{"role": "user", "content": [
        {"type": "text", "text": "line1"},
        {"type": "image_url", "image_url": {"url": "data:..."}},
        {"type": "text", "text": "line2"},
    ]}]
    n = normalize_tool_messages(msgs)
    assert n[0]["content"] == "line1\nline2"


def test_normalize_empty_list_content():
    n = normalize_tool_messages([{"role": "user", "content": []}])
    assert n[0]["content"] == ""


# --------------------------------------------------------------------------- XML form (Ornith)

XML_SCHEMAS = {
    "bash": {"command": "string"},
    "write": {"path": "string", "content": "string"},
    "edit": {"path": "string", "edits": "array", "opts": "object", "n": "integer"},
}


def _xml(name, *params, wrap=True):
    body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in params)
    call = f"<function={name}>\n{body}</function>"
    return f"<tool_call>\n{call}\n</tool_call>" if wrap else call


def _parse(text, schemas=XML_SCHEMAS):
    tcs, cleaned = parse_tool_calls(text, schemas)
    return [(t["function"]["name"], json.loads(t["function"]["arguments"])) for t in tcs], cleaned


NESTED = _xml("bash", ("command", "rm -rf build"))


@pytest.mark.parametrize("content", [
    "plain text",
    "    indented first line\n\ttab\n",                 # only the format's own newlines go
    "",
    "to end a value write\n</parameter>\nand go on",
    "<x>\n</function>\n</x>",
    "</tool_call>",
    f'EXAMPLE = """{NESTED}"""',                        # a whole call, quoted
    f"{NESTED}\n",                                      # a whole call, alone
    f"{NESTED}\n{NESTED}",
    "docs: <parameter=x> opens a value",                # unbalanced opener
    '{"name": "bash", "arguments": {}}',
])
def test_xml_value_containing_call_markup_survives_verbatim(content):
    calls, cleaned = _parse("Writing it.\n\n" + _xml("write", ("path", "a.md"), ("content", content)))
    assert calls == [("write", {"path": "a.md", "content": content})]
    assert cleaned == "Writing it."


def test_xml_quoted_call_does_not_swallow_the_real_one_after_it():
    source = f'S = """{NESTED}"""'
    text = (_xml("write", ("path", "t.py"), ("content", source)) + "\n"
            + _xml("bash", ("command", "pytest t.py")))
    assert _parse(text)[0] == [("write", {"path": "t.py", "content": source}),
                               ("bash", {"command": "pytest t.py"})]


@pytest.mark.parametrize("text", [
    "<tool_call>\n<function=bash>\n<parameter=command>\nls\n</function>\n</tool_call>",
    "<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</tool_call>",
    "<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>",
    "<tool_call>\n<function= bash >\n<parameter= command >\nls\n</parameter>\n</function>\n</tool_call>",
    "<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>",
    "<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>",
    "<tool_call>\n<function=bash>\nnow:\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>",
])
def test_xml_slips_of_quantized_models_still_give_the_call(text):
    assert _parse("Sure.\n" + text) == ([("bash", {"command": "ls"})], "Sure.")


def test_xml_missing_close_ends_at_the_next_parameter_the_tool_has():
    text = ("<tool_call>\n<function=write>\n<parameter=path>\na.py\n<parameter=content>\n"
            "x = 1\n</parameter>\n</function>\n</tool_call>")
    assert _parse(text)[0] == [("write", {"path": "a.py", "content": "x = 1"})]
    # `<parameter=mode>` is nothing `write` takes, so it is part of the text
    text = ("<tool_call>\n<function=write>\n<parameter=path>\na.py\n</parameter>\n"
            "<parameter=content>\nsee\n<parameter=mode>\nend\n</function>\n</tool_call>")
    assert _parse(text)[0] == [("write", {"path": "a.py", "content": "see\n<parameter=mode>\nend"})]


def test_xml_missing_close_in_one_call_leaves_the_next_alone():
    text = ("<tool_call>\n<function=bash>\n<parameter=command>\nls\n</function>\n</tool_call>\n"
            + _xml("bash", ("command", "pwd")))
    assert _parse(text)[0] == [("bash", {"command": "ls"}), ("bash", {"command": "pwd"})]


@pytest.mark.parametrize("tail", [
    "import os\nos.rem",
    f'EXAMPLE = """{NESTED}"""\nimport o',              # the example's close is not this call's
    f"{NESTED}\n{NESTED}\nmore",
])
@pytest.mark.parametrize("wrap", ["<tool_call>\n", ""])
def test_xml_call_cut_off_mid_value_is_dropped_never_half_run(wrap, tail):
    text = (f"On it.\n{wrap}<function=write>\n<parameter=path>\na.py\n</parameter>\n"
            f"<parameter=content>\n{tail}")
    assert _parse(text) == ([], "On it.")


def test_xml_naked_call_needs_a_declared_tool_and_a_call_shape():
    assert _parse("Use <function=foo>\n<parameter=a>\n1\n</parameter>\n</function>")[0] == []
    prose = "The tag <function=bash> opens a call."
    assert _parse(prose) == ([], prose)
    for quoted in ("`<function=bash></function>`",
                   "```xml\n" + _xml("bash", ("command", "ls"), wrap=False) + "\n```"):
        assert _parse("Like\n" + quoted)[0] == []
    fenced_before = "```sh\nls\n```\n" + _xml("bash", ("command", "ls"), wrap=False)
    assert _parse(fenced_before)[0] == [("bash", {"command": "ls"})]
    assert naked_call_at("a\n<function=x>", 2) and not naked_call_at("`<function=x>", 1)


@pytest.mark.parametrize("raw,want", [
    ('[{"old": "x", "new": "y"}]', [{"old": "x", "new": "y"}]),
    ("[{'old': 'x', 'new': 'y'}]", [{"old": "x", "new": "y"}]),
    ('[{"old": "x", "new": "y"},]', [{"old": "x", "new": "y"}]),
    ('[{"old": "a\nb", "new": "c"}]', [{"old": "a\nb", "new": "c"}]),       # literal newline
    ("[1, 2", "[1, 2"),                                 # beyond repair: the text, not a guess
    ("{'a': 1}", "{'a': 1}"),                           # repaired, but not an array
    ("{1, 2}", "{1, 2}"),                               # Python, but not JSON
])
def test_xml_array_argument_near_json(raw, want):
    assert _parse(_xml("edit", ("path", "a"), ("edits", raw)))[0] == [
        ("edit", {"path": "a", "edits": want})]


def test_xml_repeated_unclosed_markup_stays_fast():
    t0 = time.perf_counter()
    for junk in ("<tool_call>\n<function=bash>\n<parameter=command>\nls\n" * 3000,
                 "<tool_call>\n<function=write>\n" + "<parameter=content>\nx\n" * 6000 + "</function>",
                 "<function=bash>\n" * 6000):
        parse_tool_calls(junk, XML_SCHEMAS)
    assert time.perf_counter() - t0 < 2.0
