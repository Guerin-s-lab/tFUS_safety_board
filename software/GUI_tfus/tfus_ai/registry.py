"""Tool descriptions for an AI client, built from the API's method signatures and docstrings."""

import inspect
import re
import typing

from .api import TfusApi

JSON_TYPES = {str: "string", int: "integer", float: "number", bool: "boolean", dict: "object", list: "array"}


def _json_type(annotation):
    """JSON schema type name of a Python annotation (Optional[x] is x)."""
    if typing.get_origin(annotation) is typing.Union:
        inner = [a for a in typing.get_args(annotation) if a is not type(None)]
        annotation = inner[0] if inner else str
    return JSON_TYPES.get(annotation, "string")


def _docs(function):
    """Description and per-parameter descriptions from a docstring written as text plus an Args: block."""
    doc = inspect.getdoc(function) or ""
    head, _, args = doc.partition("\n\nArgs:")
    notes = {}
    current = None
    for line in args.splitlines():
        match = re.match(r"\s{0,4}(\w+):\s*(.*)", line)
        if match and not line.startswith("        "):
            current = match.group(1)
            notes[current] = match.group(2).strip()
        elif current and line.strip():
            notes[current] += " " + line.strip()
    return " ".join(head.split()), notes


def tools(api=None):
    """{name: (function, spec)} for every tool; `spec` has name, description and inputSchema (MCP format)."""
    found = {}
    for name, function in inspect.getmembers(api or TfusApi, predicate=callable):
        if not getattr(function, "is_tool", False):
            continue
        raw = getattr(function, "__func__", function)
        description, notes = _docs(raw)
        properties, required = {}, []
        for parameter in inspect.signature(raw).parameters.values():
            if parameter.name == "self":
                continue
            entry = {"type": _json_type(parameter.annotation)}
            if parameter.name in notes:
                entry["description"] = notes[parameter.name]
            if parameter.default is inspect.Parameter.empty:
                required.append(parameter.name)
            else:
                entry["default"] = parameter.default
            properties[parameter.name] = entry
        found[name] = (function, {
            "name": name, "description": description,
            "inputSchema": {"type": "object", "properties": properties, "required": required},
        })
    return found
