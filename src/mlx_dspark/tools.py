"""Tool-calling glue: translate between OpenAI ``tool_calls`` and each model's native syntax.

Six output formats are parsed (detected by markers, so it doesn't matter which model is
loaded — it also covers any model that borrows one of these conventions):

  * **Hermes / JSON** (Qwen3, DeepSpec drafters' targets, many others)::

        <tool_call>{"name": "f", "arguments": {...}}</tool_call>

  * **Gemma-4** (bespoke)::

        <|tool_call>call:f{key:<|"|>str val<|"|>,n:3,flag:true}<tool_call|>

    where string values are wrapped in Gemma's ``<|"|>`` quote markers and other scalars are
    bare. Flat arguments are parsed fully; deeply nested structures fall back to string values
    (rare for tool calls, and documented).

  * **XML / "function"** (Ornith-1.0, and the several other models that copy this convention)::

        <tool_call>
        <function=example_function_name>
        <parameter=example_parameter_1>
        value_1
        </parameter>
        </function>
        </tool_call>

    Values are *raw text* and may span multiple lines, so their JSON type isn't recoverable
    from the syntax. Pass the request's tool schemas (:func:`schema_types`) and each value is
    coerced to its declared type; without them we fall back to conservative heuristics that
    only touch short single-line scalars, since a multi-line value is essentially always a
    string (file contents, code) and mis-coercing one would corrupt it.

    The syntax has no escaping, so a value that itself contains ``</parameter>`` or a whole
    call (a file about tool calls, an XML file) can only be told apart from the call's own tags
    by structure: see :func:`_xml_calls`, which also accepts the slips quantized models make
    (no ``<tool_call>`` wrapper, a missing ``</parameter>``).

  * **ATEM** (Meta's muse_glimmer "Onyx ATEM" harmony format)::

        <atem:function_calls>
        <atem:invoke name="example_function_name">
        <atem:parameter name="example_parameter_1">value_1</atem:parameter>
        </atem:invoke>
        </atem:function_calls>

    The value grammar is the model's own: the tokenizer ships a ``response_template`` whose
    ``value_parser`` is *JSON with an allow-non-json fallback* — so each value is ``json.loads``'d
    (numbers, booleans, ``null``, objects/arrays parse to their type) and left as a raw string
    when that fails (a bare unquoted string, code, file contents). No schema needed; the format
    types its own scalars. See NOTES "Muse-Glimmer-30B".

  * **MiniCPM5 / attribute-XML** (OpenBMB MiniCPM5; SGLang's ``minicpm5`` parser)::

        <function name="example_function_name"><param name="example_parameter_1">value_1</param></function>

    Like the Ornith form the values are raw text (schema-coerced the same way), with one
    addition from the model's own chat template: a value containing ``<``, ``&`` or a newline
    is wrapped in a CDATA block (``<![CDATA[...]]>``), which is unwrapped here. Distinct from
    the Ornith form by the ``name="…"`` attribute (``<function name=`` vs ``<function=``) and
    by having no ``<tool_call>`` wrapper.

  * **LFM2 / pythonic** (LiquidAI LFM2.5)::

        <|tool_call_start|>[get_weather(location="Paris", days=3)]<|tool_call_end|>

    A Python-style list of function calls between LFM2's ``<|tool_call_start|>`` /
    ``<|tool_call_end|>`` tokens (both emitted as *non-special* tokens, so they survive
    detokenization). Parsed with :mod:`ast` (not a regex — a quoted comma or a nested list/dict
    would defeat one): each call's keyword arguments carry their own Python types, and a rare
    positional argument is mapped to the request's tool-schema parameter order.

:func:`parse_tool_calls` returns OpenAI ``tool_calls`` (``function.arguments`` serialized to a
JSON string, per the OpenAI schema) plus the assistant text with the call blocks removed.
:func:`normalize_tool_messages` goes the other way for inbound history: it turns an OpenAI
assistant message's ``function.arguments`` JSON *string* back into a dict so the model's chat
template (which iterates a mapping) renders prior tool calls correctly.
"""

from __future__ import annotations

import ast
import contextlib
import json
import re
import uuid
import warnings

_HERMES = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_GEMMA = re.compile(r"<\|tool_call>\s*call:\s*([^\{]+?)\s*\{(.*?)\}\s*<tool_call\|>", re.DOTALL)
_GEMMA_STR = '<|"|>'
_GEMMA_FIELD = re.compile(r'([A-Za-z_]\w*)\s*:\s*(<\|"\|>.*?<\|"\|>|[^,]*)', re.DOTALL)
# XML form: <tool_call><function=NAME><parameter=KEY>value</parameter>…</function></tool_call>.
# Scanned by _xml_calls, not matched whole: values are unescaped, so a regex over the call ends
# a value at the first tag-lookalike inside it and hands the client a silently truncated file.
XML_NAKED = "<function="           # the opener of a call that lost its <tool_call> wrapper
_XML_OPEN = re.compile(r"(<tool_call>\s*)?<function=\s*([^>\s]+?)\s*>")
_XML_PARAM_OPEN = re.compile(r"<parameter=\s*([^>\s]+?)\s*>")
_XML_PARAM_TAG = re.compile(r"<parameter=[^>\s]|</parameter>")
_XML_FN_TAG = re.compile(r"<function=[^>\s]|</function>")
_XML_ANY_TAG = re.compile(r"<parameter=|</function>|<function=|</?tool_call>")
_XML_PARAM_CLOSE, _XML_FN_CLOSE, _XML_WRAP_CLOSE = "</parameter>", "</function>", "</tool_call>"
_WS = re.compile(r"\s*")
# How many tags a value's end is searched through before it counts as unclosed. Real calls need
# a handful; without a bound, output that repeats an unclosed parameter costs quadratic time.
_XML_MAX_TAGS = 400
# ATEM (muse_glimmer): <atem:invoke name="NAME">…<atem:parameter name="K">V</atem:parameter>…
# </atem:invoke>. The regexes are the tokenizer's own (response_template.fields.tool_calls);
# the closing </atem:invoke> is optional so a call truncated at max_tokens still parses.
_ATEM = re.compile(r'<atem:invoke\b[^>]*?\bname="([^"]+)"\s*>(.*?)(?:</atem:invoke>|\Z)', re.DOTALL)
_ATEM_PARAM = re.compile(r'<atem:parameter\b[^>]*?\bname="([^"]+)"[^>]*?>(.*?)</atem:parameter>',
                         re.DOTALL)
# MiniCPM5 (OpenBMB): <function name="NAME"><param name="K">V</param>…</function>, values
# optionally CDATA-wrapped (the chat template wraps any value containing '<', '&' or a newline).
# The closing </function> is optional so a call truncated at max_tokens still parses.
_MINICPM = re.compile(r'<function\s+name="([^"]+)"\s*>(.*?)(?:</function>|\Z)', re.DOTALL)
_MINICPM_PARAM = re.compile(r'<param\s+name="([^"]+)"\s*>(.*?)</param>', re.DOTALL)
_CDATA = re.compile(r"\A\s*<!\[CDATA\[(.*?)\]\]>\s*\Z", re.DOTALL)
# LFM2 (LiquidAI): <|tool_call_start|>[func_name(key="v", n=3)]<|tool_call_end|>. The body is a
# Python-style call list, so it's parsed with `ast` (below), not a regex. `<|tool_call_start|>`
# is emitted as a NON-special token (it survives detokenization), which is what makes it
# parseable at all. The closing token is optional so a call truncated at max_tokens still parses.
_LFM = re.compile(r"<\|tool_call_start\|>\s*(.*?)\s*(?:<\|tool_call_end\|>|\Z)", re.DOTALL)


def _coerce(raw: str):
    raw = raw.strip()
    low = raw.lower()
    if low in ("true", "false"):
        return low == "true"
    if low in ("null", "none"):
        return None
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        pass
    return raw


def _parse_gemma_args(body: str) -> dict:
    args: dict = {}
    n = len(_GEMMA_STR)
    for m in _GEMMA_FIELD.finditer(body):
        key, raw = m.group(1), m.group(2).strip()
        if raw.startswith(_GEMMA_STR) and raw.endswith(_GEMMA_STR) and len(raw) >= 2 * n:
            args[key] = raw[n:-n]
        else:
            args[key] = _coerce(raw)
    return args


def schema_types(tools) -> dict[str, dict[str, str]]:
    """``{tool_name: {param: json_type}}`` from a tool list in either the OpenAI shape
    (``{"type": "function", "function": {"name", "parameters"}}``) or the Anthropic one
    (``{"name", "input_schema"}``). Used to coerce raw XML parameter text to its real type."""
    out: dict[str, dict[str, str]] = {}
    for t in tools or []:
        if not isinstance(t, dict):
            continue
        fn = t.get("function") if isinstance(t.get("function"), dict) else t
        name = fn.get("name")
        if not name:
            continue
        schema = fn.get("parameters") or fn.get("input_schema") or {}
        props = schema.get("properties") if isinstance(schema, dict) else None
        if not isinstance(props, dict):
            continue
        out[name] = {k: v.get("type") for k, v in props.items() if isinstance(v, dict)}
    return out


def _loads_lenient(raw: str, kind: type):
    """``raw`` as JSON; failing that, as the near-JSON models write for list / object arguments:
    literal newlines inside strings, a trailing comma, Python quoting (``[{'old': 'x'}]``). A
    repaired value must be a ``kind`` that serializes back to JSON, else ``raw`` is returned."""
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError, RecursionError):
        pass

    def python_literal(text):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")          # "\\d" in a string: kept, not worth a warning
            return ast.literal_eval(text.strip())

    for load in (lambda t: json.loads(t, strict=False), python_literal):
        try:
            value = load(raw)
            json.dumps(value)
        except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
            continue
        if isinstance(value, kind):
            return value
    return raw


def _coerce_typed(raw: str, jtype: str | None):
    """A raw XML parameter value -> its declared JSON type. Unparseable values stay strings
    rather than raising: a wrong-typed argument is recoverable by the client, a 500 isn't."""
    if jtype == "string":
        return raw
    if jtype == "boolean":
        return raw.strip().lower() == "true"
    if jtype in ("integer", "number"):
        try:
            return int(raw.strip()) if jtype == "integer" else float(raw.strip())
        except ValueError:
            return raw
    if jtype in ("object", "array"):
        return _loads_lenient(raw, list if jtype == "array" else dict)
    # No schema for this parameter: only touch short single-line scalars. A multi-line value
    # is essentially always a string (file contents, code) and coercing it would corrupt it.
    if "\n" not in raw and len(raw) <= 32:
        return _coerce(raw)
    return raw


def _skip_ws(text: str, i: int) -> int:
    return _WS.match(text, i).end()


def _trim_newlines(value: str) -> str:
    """The one newline the format puts on each side of a value; the rest is the value's own."""
    return value.removeprefix("\n").removesuffix("\n")


def _closed_value(text: str, start: int) -> tuple[str, int] | None:
    """``(value, position after its </parameter>)`` for a value that is properly closed.

    The value's own close is the first ``</parameter>`` that is not paired with a ``<parameter=``
    inside the value and that is followed by what can only come after a value: another parameter,
    the end of the function or of the wrapper, or the end of the text. ``None`` = no such close."""
    depth, pos = 0, start
    for _ in range(_XML_MAX_TAGS):
        tag = _XML_PARAM_TAG.search(text, pos)
        if tag is None:
            return None
        pos = tag.end()
        if tag.group() != _XML_PARAM_CLOSE:
            depth += 1
        elif depth:
            depth -= 1
        else:
            after = _skip_ws(text, pos)
            if after == len(text) or text.startswith(
                    ("<parameter=", _XML_FN_CLOSE, _XML_WRAP_CLOSE), after):
                return text[start:tag.start()], pos
    return None


def _unclosed_value(text: str, start: int, seen, types) -> tuple[str, int] | None:
    """The same pair for a value whose ``</parameter>`` is missing (or buried under unbalanced
    tags): it runs to the next parameter this tool really has and hasn't been given yet, else to
    the function's own ``</function>`` (one that doesn't close a ``<function=`` in the value).
    ``None`` when the function never closes: the call was cut off mid-value, and writing half a
    file or running half a command is worse than dropping the call."""
    depth = 0
    for tag in _XML_FN_TAG.finditer(text, start):
        if tag.group() != _XML_FN_CLOSE:
            depth += 1
        elif depth:
            depth -= 1
        else:
            end = tag.start()
            break
    else:
        return None
    for m in _XML_PARAM_OPEN.finditer(text, start, end):
        key = m.group(1)
        if text[m.start() - 1] == "\n" and key not in seen and (not types or key in types):
            end = m.start()
            break
    value = text[start:end]
    if value.rstrip().endswith(_XML_PARAM_CLOSE):
        value = value.rstrip().removesuffix(_XML_PARAM_CLOSE)
    return value, end


def _xml_call(text: str, pos: int, types: dict[str, str] | None) -> tuple[dict | None, int] | None:
    """``(args, end)`` of the call whose ``<function=NAME>`` ends at ``pos``. ``None`` = the text
    stops inside a value, so all of it belongs to this call; ``(None, pos)`` = not a call."""
    args: dict = {}
    while True:
        at = _skip_ws(text, pos)
        param = _XML_PARAM_OPEN.match(text, at)
        if param is None:
            if text.startswith(_XML_FN_CLOSE, at):
                end = at + len(_XML_FN_CLOSE)
                break
            if args and text.startswith(_XML_WRAP_CLOSE, at):
                end = at                            # </function> dropped, the wrapper closed
                break
            # stray text between the elements: carry on from the next one of this function
            tag = _XML_ANY_TAG.search(text, at)
            if tag is None or tag.group() not in ("<parameter=", _XML_FN_CLOSE):
                return None, pos
            pos = tag.start()
            if pos == at:                           # `<parameter=` that isn't a whole tag
                return None, pos
            continue
        key = param.group(1)
        got = (_closed_value(text, param.end())
               or _unclosed_value(text, param.end(), {*args, key}, types))
        if got is None:
            return None
        args[key] = _coerce_typed(_trim_newlines(got[0]), (types or {}).get(key))
        pos = got[1]
    wrap = _skip_ws(text, end)
    if text.startswith(_XML_WRAP_CLOSE, wrap):
        end = wrap + len(_XML_WRAP_CLOSE)
    return args, end


def naked_call_at(text: str, i: int) -> bool:
    """Whether the ``<function=`` at ``i`` can open a call that lost its ``<tool_call>`` wrapper
    (Qwen3.5-family models drop it now and then), rather than be mentioned: not right after a
    quote or backtick, and not inside an open code fence."""
    before = text[:i].rstrip(" \t")
    if before.endswith(("`", '"', "'")):
        return False
    return sum(line.lstrip().startswith("```") for line in before.split("\n")) % 2 == 0


def _xml_calls(text: str, schemas: dict[str, dict[str, str]] | None
               ) -> tuple[list[tuple[str, dict]], str]:
    """The XML-form calls in ``text`` and the text without them. A call with no wrapper counts
    only if it names one of the request's tools and goes straight on to a parameter or a close."""
    calls: list[tuple[str, dict]] = []
    kept: list[str] = []
    pos = done = 0
    while (m := _XML_OPEN.search(text, pos)) is not None:
        name, pos = m.group(2), m.end()
        if m.group(1) is None:
            after = _skip_ws(text, pos)
            if (schemas and name not in schemas) or not naked_call_at(text, m.start()):
                continue
            if after < len(text) and not text.startswith(("<parameter=", _XML_FN_CLOSE), after):
                continue
        got = _xml_call(text, pos, (schemas or {}).get(name))
        if got is None:                             # cut off mid-value: the rest is that value
            kept.append(text[done:m.start()])
            done = len(text)
            break
        args, pos = got
        if args is None:
            continue
        calls.append((name, args))
        kept.append(text[done:m.start()])
        done = pos
    kept.append(text[done:])
    return calls, "".join(kept)


def _parse_minicpm_args(body: str, types: dict[str, str] | None) -> dict:
    args: dict = {}
    for m in _MINICPM_PARAM.finditer(body):
        key, raw = m.group(1), m.group(2)
        cd = _CDATA.match(raw)
        if cd:
            # CDATA is the template's escape for text values; keep it verbatim (only coerce
            # to a declared non-string type, never by heuristic).
            jtype = (types or {}).get(key)
            args[key] = (_coerce_typed(cd.group(1), jtype)
                         if jtype and jtype != "string" else cd.group(1))
        else:
            args[key] = _coerce_typed(raw, (types or {}).get(key))
    return args


def _atem_value(raw: str):
    """A muse ATEM parameter value -> its type, per the model's own ``value_parser`` (JSON with
    an allow-non-json fallback): parse as JSON (numbers/booleans/null/objects/arrays get their
    real type), else keep the raw string verbatim. Spaces are intentionally *not* stripped — the
    template documents that string values keep their whitespace (file contents, code)."""
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return raw


def _parse_atem_args(body: str) -> dict:
    return {m.group(1): _atem_value(m.group(2)) for m in _ATEM_PARAM.finditer(body)}


def _lfm_call_name(func) -> str:
    """Name of the called function in an LFM2 pythonic call — a bare ``Name`` (``f``) or a
    dotted ``Attribute`` (``mod.f``, which we join back to ``mod.f``)."""
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        base = _lfm_call_name(func.value)
        return f"{base}.{func.attr}" if base else func.attr
    return ""


def _lfm_value(node):
    """A pythonic-call argument node -> its Python value. ``ast.literal_eval`` covers every JSON
    scalar/collection (str, int, float, bool, None, list, dict, tuple); anything else (a bare
    identifier, an expression) falls back to its source text so the argument is never dropped."""
    try:
        return ast.literal_eval(node)
    except (ValueError, SyntaxError, TypeError):
        try:
            return ast.unparse(node)
        except Exception:  # noqa: BLE001 — a best-effort string beats losing the argument
            return None


def _parse_pythonic_calls(body: str, schemas: dict[str, dict[str, str]] | None = None
                          ) -> list[tuple[str, dict]]:
    """Parse an LFM2 tool-call body — ``[func_name(key="v", n=3), other(x=1)]`` — into
    ``(name, args)`` pairs. Uses `ast` rather than a regex so quoted commas, nested lists/dicts
    and mixed scalar types parse correctly. Keyword args are used by name; the rare positional
    arg is mapped to the tool schema's parameter order when a schema is available (else dropped,
    since OpenAI ``tool_calls`` arguments are named). A syntactically invalid body (e.g. a call
    truncated mid-argument) yields no calls rather than raising."""
    body = body.strip()
    if not body:
        return []
    try:
        tree = ast.parse(body, mode="eval").body
    except SyntaxError:
        return []
    nodes = tree.elts if isinstance(tree, (ast.List, ast.Tuple)) else [tree]
    out: list[tuple[str, dict]] = []
    for node in nodes:
        if not isinstance(node, ast.Call):
            continue
        name = _lfm_call_name(node.func)
        if not name:
            continue
        args: dict = {}
        params = list((schemas or {}).get(name, {}).keys())
        for i, a in enumerate(node.args):          # positional -> schema param order
            if i < len(params):
                args[params[i]] = _lfm_value(a)
        for kw in node.keywords:                   # keyword args win over positional
            if kw.arg is not None:
                args[kw.arg] = _lfm_value(kw.value)
        out.append((name, args))
    return out


def _as_openai(name: str, args) -> dict:
    if not isinstance(args, str):
        args = json.dumps(args, ensure_ascii=False)
    return {"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
            "function": {"name": name, "arguments": args}}


def parse_tool_calls(text: str, schemas: dict[str, dict[str, str]] | None = None
                     ) -> tuple[list[dict], str]:
    """(tool_calls, cleaned_text). ``tool_calls`` is OpenAI-shaped; empty if none found.

    ``schemas`` (from :func:`schema_types`) is optional and only affects the XML form, whose
    values carry no type information of their own.
    """
    calls: list[tuple[str, object]] = []
    cleaned = text
    # XML first: its body can contain '{', and Hermes requires a '{' immediately after the
    # opening tag, so the two can't be confused — but parse the stricter shape first anyway.
    if "<function=" in text:
        calls, cleaned = _xml_calls(text, schemas)
    if "<function name=" in cleaned:
        for m in _MINICPM.finditer(cleaned):
            name = m.group(1)
            calls.append((name, _parse_minicpm_args(m.group(2), (schemas or {}).get(name))))
        cleaned = _MINICPM.sub("", cleaned)
    if "<tool_call>" in cleaned:
        for m in _HERMES.finditer(cleaned):
            try:
                obj = json.loads(m.group(1))
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and obj.get("name"):
                calls.append((obj["name"], obj.get("arguments", {})))
        cleaned = _HERMES.sub("", cleaned)
    if "<|tool_call>" in text:
        for m in _GEMMA.finditer(text):
            calls.append((m.group(1).strip(), _parse_gemma_args(m.group(2))))
        cleaned = _GEMMA.sub("", cleaned)
    if "<atem:invoke" in text:
        for m in _ATEM.finditer(text):
            calls.append((m.group(1), _parse_atem_args(m.group(2))))
        cleaned = _ATEM.sub("", cleaned)
        # the invokes are wrapped in a <atem:function_calls> block; drop the now-empty wrapper
        cleaned = re.sub(r"</?atem:function_calls>\s*", "", cleaned)
    if "<|tool_call_start|>" in cleaned:
        for m in _LFM.finditer(cleaned):
            calls.extend(_parse_pythonic_calls(m.group(1), schemas))
        cleaned = _LFM.sub("", cleaned)
    # A generation cut off at max_tokens mid-call leaves an unclosed opener; everything from
    # it onward is an aborted call, not prose, so drop it rather than render raw markup.
    for opener in ("<tool_call>", "<atem:invoke", "<atem:function_calls>", "<|tool_call_start|>",
                   "<function name="):
        dangling = cleaned.find(opener)
        if dangling != -1:
            cleaned = cleaned[:dangling]
    return [_as_openai(name, args) for name, args in calls], cleaned.strip()


def _flatten_content(content):
    """OpenAI allows ``content`` to be a list of typed parts rather than a plain string
    (``[{"type": "text", "text": "..."}, {"type": "image_url", ...}]``) — this is what many
    coding agents / OpenAI SDKs send. The text targets we serve (and their chat templates)
    expect a string; a list reaches the template unchanged and blows up inside it as
    ``'list object' has no attribute 'startswith'``. So join the text parts (dropping
    non-text parts — images/audio have no place in the text path) and hand the template a
    string. A plain string / ``None`` is returned unchanged.
    """
    if not isinstance(content, list):
        return content
    parts = []
    for p in content:
        if isinstance(p, dict) and isinstance(p.get("text"), str):
            parts.append(p["text"])
        elif isinstance(p, str):
            parts.append(p)
    return "\n".join(parts)


def normalize_tool_messages(messages: list[dict]) -> list[dict]:
    """Make an OpenAI message history renderable by the model chat templates:

      * list-valued ``content`` (OpenAI structured content parts) -> concatenated text
        (see :func:`_flatten_content`);
      * assistant ``function.arguments`` JSON strings -> dicts (templates iterate a mapping);
      * ``content: null`` -> ``""`` (OpenAI allows null content on tool-call messages, but the
        Qwen3 / Gemma-4 templates assume a string and error on ``None``).
    """
    out = []
    for m in messages:
        m = dict(m)
        if "content" in m:
            m["content"] = _flatten_content(m["content"])
        if m.get("content", "") is None:
            m["content"] = ""
        tcs = m.get("tool_calls")
        if tcs:
            new = []
            for tc in tcs:
                tc = dict(tc)
                fn = dict(tc.get("function", {}))
                a = fn.get("arguments")
                if isinstance(a, str):
                    with contextlib.suppress(json.JSONDecodeError, TypeError):
                        fn["arguments"] = json.loads(a)
                tc["function"] = fn
                new.append(tc)
            m["tool_calls"] = new
        out.append(m)
    return out
