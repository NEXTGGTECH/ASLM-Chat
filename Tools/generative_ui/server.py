# Copyright NEXTGGTECH. Elastic License 2.0.

import ast
import json
import re
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
from difflib import SequenceMatcher
from threading import Lock
from urllib.parse import urlsplit
from uuid import uuid4
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .templates import expand_template, widget_reference


# Tool contract

# Keep the internal server ID outside the namespace used by discovered MCP servers.
SERVER_ID = "aslm:generative_ui"
TOOL_NAME = "render_widget"
CUSTOM_TOOL_NAME = "render_custom_widget"
EDIT_TOOL_NAME = "edit_widget"
HELP_TOOL_NAME = "widget_help"
VALIDATE_TOOL_NAME = "validate_widget"
WIDGET_KIND = "generative_widget"
SNAPSHOT_PREFIX = "widget_snapshot_"
WIDGET_REJECTED = "Widget was not displayed."
WIDGET_CALL_QUOTA = 5
WIDGET_IMAGE_QUOTA = 5
WIDGET_EDIT_QUOTA = 5
WIDGET_INSTRUCTIONS = (
    "Use a widget when it helps the reader see, compare, calculate, or explore something in the answer. "
    "One focused widget may be enough; use more when each stands on its own. Use widget_help for concise examples "
    "of templates, blocks, charts, controls and custom styles. Prefer ready-made components for lists with images, "
    "image comparisons, charts, converters, checklists, scoreboards and editable documents. Put template beside data. "
    "Compose blocks for mixed layouts. Give each visible label in the language of the answer. "
    "Give the widget one heading and add section headings only when they help distinguish content. "
    "Static illustrations and tables can sit inline. Add controls only when they change data, reveal a relevant "
    "detail or help the reader make a decision. Add links and follow-ups only when they serve the task. "
    "Use the actual points and periods for measurements, forecasts and prices. Include the source and as-of "
    "time when known and label sample data as illustrative. Use formulas for values that genuinely vary with inputs. "
    "When images are already shown in a widget, omit the separate gallery token for the same search. "
    "Use render_custom_widget for bespoke behaviors or games. Prefer its built-in theme variables and CSS classes "
    "for controls and layout. Use responsive SVG labels and declared image and text actions from widget_help custom. "
    "Use validate_widget for an uncertain definition and edit_widget for changes to a displayed widget in this reply. "
    "Publish only finished widgets and describe only features that were displayed. Resolve recoverable tool errors "
    "within the tool calls and keep the visible answer focused on the user's task. "
    f"Per user message there are {WIDGET_CALL_QUOTA} standard creations including custom widgets, "
    f"{WIDGET_IMAGE_QUOTA} additional photo-first creations and {WIDGET_EDIT_QUOTA} edits. A gallery with several "
    "images uses one creation. Errors, duplicates and no-op edits use no quota."
)
MAX_SPEC_BYTES = 49_152
MAX_CUSTOM_SPEC_BYTES = 65_536
MAX_BLOCKS = 12
MAX_POINTS = 360
MAX_EXPRESSION_LENGTH = 512
STYLES = ("auto", "inline", "surface", "panel")
CONTROL_TYPES = ("slider", "number", "select", "toggle", "text", "textarea", "range", "multiselect", "segmented",
                 "radio", "checklist", "date", "time", "color", "stepper", "presets", "xy")
TONES = ("blue", "teal", "green", "orange", "purple", "pink", "gray")
OPERATORS = {
    ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.Pow: "**", ast.Mod: "%",
    ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=", ast.Eq: "==", ast.NotEq: "!=",
    ast.In: "in", ast.NotIn: "not in",
}
FUNCTIONS = {"abs", "sqrt", "sin", "cos", "log", "floor", "ceil", "len", "lower", "sum"}
MULTI_ARGUMENT_FUNCTIONS = {"min": (2, 8), "max": (2, 8), "round": (1, 2), "clamp": (3, 3), "contains": (2, 2)}


# Describe a row of properties in terms supported by the tool adapters.
def _object(required=(), **properties):
    return {"type": "object", "properties": properties, "required": list(required), "additionalProperties": False}


# Describe an array without relying on engine-specific schema extensions.
def _array(items):
    return {"type": "array", "items": items}


_TEXT = {"type": "string"}
_NUMBER = {"type": "number"}
_EXPRESSION = {
    "type": "string",
    "description": "Use control IDs, arithmetic, comparisons, and Python-style conditions (1 if a > 0 else 0). "
    "Use x only in plot series.",
}
_DATA = {"type": "object", "additionalProperties": True}
_BLOCK = {"type": "object", "required": ["type"], "additionalProperties": True, "properties": {
    "type": {**_TEXT, "description": "Examples include metrics, plot, grid, media, flow, timeline, table and tabs. "
             "Use widget_help for the fields of a specific block."},
    "title": _TEXT,
}}
_CONTROL = {"type": "object", "required": ["id", "label"], "additionalProperties": True, "properties": {
    "id": _TEXT, "label": _TEXT,
    "type": {"type": "string", "enum": list(CONTROL_TYPES)},
    "min": _NUMBER, "max": _NUMBER, "step": _NUMBER,
}}
_PRESENTATION_FIELDS = {
    "title": {"type": "string", "description": "Optional visible heading"},
    "summary": {"type": "string", "description": "Plain-text equivalent in the answer's language, up to 400 "
                "characters. Defaults to the title when omitted."},
    "style": {"type": "string", "enum": list(STYLES), "description": "Defaults to auto, with inline static content"},
}
_STRUCTURED_FIELDS = {
    "template": {"type": "string", "description": "Top-level name from widget_help, e.g. converter, market or gallery"},
    "data": {**_DATA, "description": "Fields for the selected template. Supply template as a separate argument."},
    "blocks": {**_array(_BLOCK), "description": "Component definitions. With template, append blocks to its output."},
    "controls": _array(_CONTROL),
    "computed": _array(_object(("id", "expression"), id=_TEXT, expression=_EXPRESSION)),
    "controls_position": {"type": "string", "enum": ["auto", "top", "bottom"]},
    "reset": {"type": "boolean", "description": "Offer reset for modified values. Defaults to auto."},
}
WIDGET_PARAMETERS = _object(
    **_PRESENTATION_FIELDS, **_STRUCTURED_FIELDS,
)
CUSTOM_PARAMETERS = _object(
    ("html",), **_PRESENTATION_FIELDS,
    html={"type": "string", "description": "Self-contained HTML or body fragment. Use images for external assets."},
    css=_TEXT, javascript=_TEXT,
    images=_array(_object(("id",), id=_TEXT, alt=_TEXT, file_id=_TEXT, url=_TEXT, thumbnail_url=_TEXT,
                          page_url=_TEXT, search_query=_TEXT, result_id=_TEXT)),
    width={"type": "integer", "description": "Preferred width from 320 to 960 at full chat width"},
    height={"type": "integer", "description": "Preferred height from 160 to 900 at full chat width"},
    sizing={"type": "string", "enum": ["responsive", "canvas"],
            "description": "Responsive fits the measured content. Canvas keeps the requested aspect ratio."},
)
_CUSTOM_FIELDS = {key: value for key, value in CUSTOM_PARAMETERS["properties"].items()
                  if key not in _PRESENTATION_FIELDS}
EDIT_PARAMETERS = _object(
    ("widget_id",), widget_id=_TEXT, **_PRESENTATION_FIELDS, **_STRUCTURED_FIELDS,
    block_edits=_array(_object(
        ("op",), op={"type": "string", "enum": ["update", "insert", "remove"]},
        index={"type": "integer", "description": "Zero-based current block position. Omit to insert at the end."},
        block={**_DATA, "description": "Use render_widget block fields. For update supply only the changed "
                "fields. For insert supply a complete block including type. Omit for remove."},
    )),
    custom=_object(**_CUSTOM_FIELDS),
    source_edits=_array(_object(("field", "find", "replace"),
                                field={"type": "string", "enum": ["html", "css", "javascript"]},
                                find=_TEXT, replace=_TEXT)),
)
VALIDATE_PARAMETERS = _object(
    ("definition",), definition={**_DATA, "description": "Arguments for render_widget or render_custom_widget"},
)


# Validation

# Read a short label from the model while keeping whitespace predictable.
def _text(value, label, limit=120, *, optional=False):
    if value is None and optional:
        return ""
    if not isinstance(value, str) or len(value) > limit or (not value.strip() and not optional):
        raise ValueError(f"{label} must be a string of up to {limit} characters")
    return " ".join(value.split())


# Accept only finite numbers within the renderer's working range.
def _number(value, label):
    if type(value) not in (int, float) or not -1e15 <= value <= 1e15:
        raise ValueError(f"{label} must be a finite number between -1e15 and 1e15")
    return value


# Validate short enum fields even when a provider omits schema enforcement.
def _choice(value, choices, label):
    if value not in choices:
        raise ValueError(f"Invalid {label}")
    return value


# Keep outbound links and image sources within browser web protocols.
def _web_url(value):
    if value is None or value == "":
        return ""
    if not isinstance(value, str) or len(value) > 2048 or any(character.isspace() for character in value):
        raise ValueError("Use an absolute HTTP or HTTPS URL")
    url = urlsplit(value)
    if url.scheme not in ("http", "https") or not url.hostname or url.username is not None:
        raise ValueError("Use an absolute HTTP or HTTPS URL without credentials")
    return value


# Keep newlines and spacing in editor content and runnable source.
def _source_text(value, label, limit, *, optional=False):
    if value is None and optional:
        return ""
    if not isinstance(value, str) or len(value) > limit or (not value.strip() and not optional):
        raise ValueError(f"{label} must be a string of up to {limit} characters")
    return value


# Decode a structured argument when the model serializes a nested object or list as JSON.
def _collection(value, label):
    if isinstance(value, str) and value.lstrip().startswith(("[", "{")):
        try:
            return json.loads(value)
        except ValueError as exc:
            raise ValueError(f"{label} contains malformed JSON") from exc
    return value


# Check presence, type and length independently so the model can fix the invalid field.
def _records(value, label, limit, *, optional=False, single=False):
    value = _collection(value, label)
    if single and isinstance(value, dict):
        value = [value]
    if optional and (value is None or value == []):
        return []
    if value is None:
        raise ValueError(f"{label} is required and must be an array of objects")
    if not isinstance(value, list):
        raise ValueError(f"{label} must be an array of objects, got {type(value).__name__}")
    if not 1 <= len(value) <= limit:
        raise ValueError(f"{label} must contain 1 to {limit} objects")
    for index, row in enumerate(value):
        if not isinstance(row, dict):
            raise ValueError(f"{label}[{index}] must be an object")
    return value


# Validate a reference used by controls or edges.
def _identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]{0,23}", value):
        raise ValueError("IDs must start with a letter and use up to 24 letters, numbers or underscores")
    return value


# Normalize the application's chart color names.
def _tone(row):
    tone = row.get("tone")
    if tone is not None and tone not in TONES:
        raise ValueError("Unknown chart color")
    return tone


# Compile arithmetic into JSON data. The browser only executes known arithmetic operations.
def _expression(value, names):
    if isinstance(value, bool):
        return int(value)
    if type(value) in (int, float):
        return _number(value, "Expression number")
    source = _text(value, "Expression", MAX_EXPRESSION_LENGTH)
    try:
        tree = ast.parse(source, mode="eval")
    except SyntaxError as exc:
        raise ValueError("Invalid expression. Use Python-style conditions (a if test else b), or supply "
                         "separate plot periods for measured data") from exc
    if sum(1 for node in ast.walk(tree) if isinstance(node, ast.expr)) > 100:
        raise ValueError("Expression is too complex. Split it into named computed values")

    # Treat variable references, operations and conditions as data rather than source strings.
    def compile_node(node, depth=0):
        if depth >= 28:
            raise ValueError("Expression is nested too deeply")

        # Bound recursion independently of the size of the original source.
        def part(child):
            return compile_node(child, depth + 1)

        if isinstance(node, ast.Constant):
            if isinstance(node.value, str):
                return ["text", _source_text(node.value, "Text constant", 400, optional=True)]
            if isinstance(node.value, bool):
                return int(node.value)
            return _number(node.value, "Arithmetic constant")
        if isinstance(node, ast.Name):
            if node.id not in names:
                raise ValueError(f"Unknown control or computed value {node.id}")
            return node.id
        if isinstance(node, ast.UnaryOp):
            child = part(node.operand)
            if isinstance(node.op, ast.UAdd):
                return child
            if isinstance(node.op, ast.USub):
                return ["-", 0, child]
            if isinstance(node.op, ast.Not):
                return ["not", child]
        if isinstance(node, ast.BoolOp):
            return ["and" if isinstance(node.op, ast.And) else "or", *(part(value) for value in node.values)]
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            return [OPERATORS[type(node.op)], part(node.left), part(node.right)]
        if isinstance(node, ast.Compare) and all(type(op) in OPERATORS for op in node.ops):
            operands = [part(node.left), *(part(value) for value in node.comparators)]
            tests = [[OPERATORS[type(op)], operands[i], operands[i + 1]] for i, op in enumerate(node.ops)]
            return tests[0] if len(tests) == 1 else ["and", *tests]
        if isinstance(node, ast.IfExp):
            return ["if", part(node.test), part(node.body), part(node.orelse)]
        if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
            index = node.slice.value
            if type(index) is int and 0 <= index < 24:
                return ["at", part(node.value), index]
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            name = node.func.id
            bounds = (1, 1) if name in FUNCTIONS else MULTI_ARGUMENT_FUNCTIONS.get(name)
            if bounds and bounds[0] <= len(node.args) <= bounds[1]:
                return [name, *(part(argument) for argument in node.args)]
        raise ValueError("Unsupported expression. See widget_help topic controls for supported functions")

    return compile_node(tree.body)


# Collect referenced values while skipping text constants and operator names.
def _references(expression):
    if isinstance(expression, str):
        yield expression
    elif isinstance(expression, list) and expression and expression[0] != "text":
        for operand in expression[1:]:
            yield from _references(operand)


# Compile named values once and order them by dependency for browser evaluation.
def _computed(value, names):
    rows = _records(value, "computed", 12, optional=True)
    ids = [_identifier(row.get("id")) for row in rows]
    if len(set(ids)) != len(ids) or set(ids) & (names | {"x"}):
        raise ValueError("Computed IDs must be unique and distinct from control IDs")
    pending = {key: _expression(row.get("expression"), names | set(ids)) for key, row in zip(ids, rows)}
    ordered = []
    available = set(names)
    while pending:
        ready = [key for key, value in pending.items() if set(_references(value)) <= available]
        if not ready:
            raise ValueError("Computed values cannot depend on themselves or form a cycle")
        for key in ready:
            ordered.append({"id": key, "expression": pending.pop(key)})
        available.update(ready)
    return ordered


# Preserve strings for named choices and accept boolean values from toggle-style arguments.
def _option_value(value, label):
    if isinstance(value, str):
        return _text(value, label, 80)
    return _number(int(value) if isinstance(value, bool) else value, label)


# Validate a field's default and reuse the same checks for preset assignments.
def _control_value(control, value):
    kind, label = control["type"], f"control {control['id']}.value"
    if kind in ("text", "textarea", "date", "time", "color"):
        value = _source_text(value, label, 2000 if kind == "textarea" else 200, optional=True)
        if value and kind == "date":
            if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
                raise ValueError(f"{label} needs a date in YYYY-MM-DD format")
            _timestamp(value, label)
        elif value and kind == "time" and not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", value):
            raise ValueError(f"{label} needs a time in HH:MM format")
        elif kind == "color":
            value = value or "#0088ff"
            if not re.fullmatch(r"#[a-fA-F0-9]{6}", value):
                raise ValueError(f"{label} needs a six-digit hex color")
        return value

    # Check option membership using the same scalar representation as the client.
    if "options" in control:
        allowed = [item["value"] for item in control["options"]]
        multi = kind in ("multiselect", "checklist")
        if multi and not isinstance(value, list):
            raise ValueError(f"{label} must be an array of option values")
        choices = [_option_value(item, label) for item in (value if multi else [value])]
        if any(item not in allowed for item in choices):
            raise ValueError(f"{label} must match the declared options")
        return list(dict.fromkeys(choices)) if multi else choices[0]
    if kind == "toggle":
        if type(value) not in (int, bool, float) or value not in (0, 1):
            raise ValueError(f"{label} must be 0, 1 or a boolean")
        return int(value)

    # Apply the same numeric bounds to one or two coordinates.
    pair = kind in ("range", "xy")
    if pair and (not isinstance(value, list) or len(value) != 2):
        raise ValueError(f"{label} must contain two numeric coordinates")
    values = [_number(item, label) for item in (value if pair else [value])]
    if any(not control["min"] <= item <= control["max"] for item in values):
        raise ValueError(f"{label} must be between min and max")
    if kind == "range" and values[0] > values[1]:
        raise ValueError(f"{label} must contain the lower value first")
    return values if pair else values[0]


# Normalize controls and their starting values before compiling dependent expressions.
def _controls(value):
    controls = []
    seen = {"x"}
    value = _collection(value, "controls")
    if isinstance(value, dict) and "id" not in value and all(isinstance(row, dict) for row in value.values()):
        value = [{"id": key, **row} for key, row in value.items()]
    for row in _records(value, "controls", 12, optional=True, single=True):
        key = _identifier(row.get("id"))
        if key in seen:
            raise ValueError("Control IDs must be unique and cannot use x")
        seen.add(key)
        kind = _choice(row.get("type", "slider"), CONTROL_TYPES, "control type")
        label = f"control {key}"
        control = {"id": key, "type": kind, "label": _text(row.get("label"), f"{label}.label"),
                   "unit": _text(row.get("unit"), f"{label}.unit", 24, optional=True)}
        initial = row.get("value")

        # Record typed options and provide a sensible default for compact template definitions.
        if kind in ("select", "segmented", "radio", "multiselect", "checklist"):
            control["options"] = [{"value": _option_value(item.get("value"), "Option value"),
                                   "label": _text(item.get("label"), "Option label")}
                                  for item in _records(row.get("options"), f"{label}.options", 24)]
            if len({item["value"] for item in control["options"]}) != len(control["options"]):
                raise ValueError(f"{label}.options must have unique values")
            if initial is None:
                initial = [] if kind in ("multiselect", "checklist") else control["options"][0]["value"]
        elif kind == "presets":
            control["presets"] = _records(row.get("options"), f"{label}.options", 12)
        elif kind in ("text", "textarea", "date", "time", "color"):
            initial = row.get("text", initial)
            control["placeholder"] = _text(row.get("placeholder"), f"{label}.placeholder", optional=True)
        elif kind == "toggle":
            initial = 0 if initial is None else initial
        else:
            lower = _number(row.get("min"), f"{label}.min")
            upper = _number(row.get("max"), f"{label}.max")
            default_step = min(1, upper - lower) if kind == "stepper" else (upper - lower) / 100
            step = _number(row.get("step", default_step), f"{label}.step")
            if not 0 < step <= upper - lower:
                raise ValueError(f"{label} needs increasing bounds and a positive step within them")
            control.update(min=lower, max=upper, step=step)
            if initial is None:
                initial = [lower, upper] if kind in ("range", "xy") else lower
        if kind != "presets":
            control["value"] = _control_value(control, initial)
        for key in ("when", "enabled_when", "error_when", "error"):
            if key in row:
                control[key] = row[key]
        controls.append(control)
    return controls


# Resolve field conditions after computed values and all target controls are known.
def _bind_controls(controls, names):
    targets = {control["id"]: control for control in controls if control["type"] != "presets"}
    for control in controls:
        for field in ("when", "enabled_when", "error_when"):
            if field in control:
                control[field] = _expression(control[field], names)
        if "error_when" in control:
            control["error"] = _text(control.get("error"), f"control {control['id']}.error", 200)
        if control["type"] == "presets":
            for index, preset in enumerate(control["presets"]):
                values = preset.get("set")
                if not isinstance(values, dict) or not values or values.keys() - targets.keys():
                    raise ValueError(f"control {control['id']}.options[{index}].set needs existing control IDs")
                control["presets"][index] = {
                    "label": _text(preset.get("label"), "Preset label"),
                    "set": {key: _control_value(targets[key], value) for key, value in values.items()},
                }


# Parse ISO times to milliseconds so saved history keeps the original data interval.
def _timestamp(value, label):
    if not isinstance(value, str):
        return _number(value, label)
    try:
        parsed = datetime.fromisoformat(value)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp() * 1000
    except (ValueError, OverflowError, OSError) as exc:
        raise ValueError(f"{label} needs an ISO date/time or Unix milliseconds") from exc


# Read a finite, increasing axis from a chart block.
def _axis(row, name, scale="linear"):
    parse = _timestamp if scale == "time" else _number
    lower = parse(row.get(f"{name}_min"), f"{name} minimum")
    upper = parse(row.get(f"{name}_max"), f"{name} maximum")
    if lower >= upper:
        raise ValueError(f"{name} minimum must be below its maximum")
    if scale == "log" and lower <= 0:
        raise ValueError(f"{name} logarithmic bounds must be positive")
    return [lower, upper]


# Compile optional visibility and conditional accent colors on a component or item.
def _appearance(row, names):
    result = {}
    if "when" in row:
        result["when"] = _expression(row["when"], names)
    if "tone_when" in row:
        result["tone_when"] = [
            {"when": _expression(rule.get("when"), names), "tone": _choice(rule.get("tone"), TONES, "conditional tone")}
            for rule in _records(row["tone_when"], "tone_when", 6)
        ]
    return result


# Normalize numeric and text metrics and the quantities used in bar charts.
def _items(row, names):
    items = []
    values = row.get("items")
    if values is None and "label" in row:
        values = row
    for item in _records(values, "items", 16, single=True):
        normalized = {**_appearance(item, names), "label": _text(item.get("label"), "Item label"), "tone": _tone(item),
                      "unit": _text(item.get("unit"), "Unit", 18, optional=True)}
        decimals = item.get("decimals")
        if decimals is not None and (type(decimals) is not int or not 0 <= decimals <= 8):
            raise ValueError("Decimal places must be an integer from 0 to 8")
        normalized["decimals"] = decimals
        if "expression" in item:
            normalized["expression"] = _expression(item["expression"], names)
        elif "value" in item:
            normalized["value"] = _number(item["value"], "Item value")
        elif row["type"] == "metrics":
            normalized["text"] = _text(item.get("text"), "Metric text")
        else:
            raise ValueError("Bar items need a numeric value or expression")
        if row["type"] == "metrics" and "expression" in normalized:
            if "secondary_expression" in item:
                normalized["secondary_expression"] = _expression(item["secondary_expression"], names)
            normalized["labels"] = [
                {"value": _number(label.get("value"), "Label value"), "label": _text(label.get("label"), "Value label")}
                for label in _records(item.get("labels"), "Value labels", 8, optional=True)
            ]
        items.append(normalized)
    return items


# Assign levels to a flow diagram using forward edges. Explicit feedback edges can form loops.
def _flow(row, names):
    nodes = {}
    for node in _records(row.get("nodes"), "Flow nodes", 24):
        key = _identifier(node.get("id"))
        if key in nodes:
            raise ValueError("Flow node IDs must be unique")
        nodes[key] = {**_appearance(node, names), "id": key, "label": _text(node.get("label"), "Node label"),
                      "tone": _tone(node), "detail": _text(node.get("detail"), "Node detail", optional=True),
                      "group": _text(node.get("group"), "Node group", optional=True), "level": 0,
                      "kind": _choice(node.get("kind", "step"), ("step", "start", "end", "decision"), "flow node kind")}

    # Count incoming edges so joins are positioned after all of their predecessors.
    edges = []
    children = {key: [] for key in nodes}
    pending = dict.fromkeys(nodes, 0)
    for edge in _records(row.get("edges"), "Flow edges", 40, optional=True):
        source, target = _identifier(edge.get("source")), _identifier(edge.get("target"))
        if source not in nodes or target not in nodes or source == target:
            raise ValueError("Flow edges must connect two different nodes in the diagram")
        feedback = edge.get("feedback") is True
        edges.append({**_appearance(edge, names), "source": source, "target": target, "feedback": feedback,
                      "label": _text(edge.get("label"), "Edge label", optional=True)})
        if not feedback:
            children[source].append(target)
            pending[target] += 1

    ready = [key for key, count in pending.items() if not count]
    for source in ready:
        for target in children[source]:
            nodes[target]["level"] = max(nodes[target]["level"], nodes[source]["level"] + 1)
            pending[target] -= 1
            if pending[target] == 0:
                ready.append(target)
    if len(ready) != len(nodes):
        raise ValueError("Mark back edges as feedback so the flow can be laid out")
    return {"nodes": list(nodes.values()), "edges": edges,
            "direction": _choice(row.get("direction", "vertical"), ("vertical", "horizontal"), "flow direction")}


# Normalize a shared timeline axis and the intervals on its lanes.
def _timeline(row, names):
    scale = _choice(row.get("x_scale", "linear"), ("linear", "time"), "timeline scale")
    domain = _axis(row, "x", scale) if "x_min" in row or "x_max" in row else None
    parse = _timestamp if scale == "time" else _number
    lanes = []
    ids = set()
    for lane in _records(row.get("lanes"), "Timeline lanes", 12):
        spans = []
        for span in _records(lane.get("spans"), "Timeline spans", 24):
            start = parse(span.get("start"), "Interval start")
            end = parse(span.get("end"), "Interval end")
            if start >= end or (domain and not domain[0] <= start < end <= domain[1]):
                raise ValueError("Timeline intervals must have increasing endpoints inside the axis")
            item = {**_appearance(span, names), "start": start, "end": end, "tone": _tone(span),
                    "label": _text(span.get("label"), "Interval label"),
                    "detail": _text(span.get("detail"), "Interval detail", 240, optional=True)}
            for field in ("start_expression", "end_expression"):
                if field in span:
                    item[field] = _expression(span[field], names)
            if "id" in span:
                key = _identifier(span["id"])
                if key in ids:
                    raise ValueError("Timeline interval IDs must be unique")
                ids.add(key)
                item["id"] = key
            if "depends_on" in span:
                if not isinstance(span["depends_on"], list) or len(span["depends_on"]) > 8:
                    raise ValueError("Interval depends_on must be an array of up to 8 interval IDs")
                item["depends_on"] = [_identifier(key) for key in span["depends_on"]]
            spans.append(item)
        spans.sort(key=lambda span: span["start"])
        if any(left["end"] > right["start"] for left, right in zip(spans, spans[1:])):
            raise ValueError("Use separate lanes for overlapping timeline intervals")
        lanes.append({**_appearance(lane, names),
                      "label": _text(lane.get("label"), "Lane label", optional=True), "spans": spans})
    for lane in lanes:
        for span in lane["spans"]:
            if any(key not in ids or key == span.get("id") for key in span.get("depends_on", ())):
                raise ValueError("Timeline dependencies must reference other interval IDs")
    if domain is None:
        domain = [min(lane["spans"][0]["start"] for lane in lanes), max(lane["spans"][-1]["end"] for lane in lanes)]
    return {"x": domain, "x_scale": scale, "fixed_x": "x_min" in row, "lanes": lanes,
            "layout": _choice(row.get("layout", "timeline"), ("timeline", "gantt"), "timeline layout")}


PLOT_KINDS = ("line", "area", "scatter", "step", "bar", "grouped_bar", "stacked_bar", "pie", "donut", "histogram",
              "heatmap", "radar", "candlestick", "range", "sparkline", "gauge", "waveform")
POINT_KINDS = {"line", "area", "scatter", "step", "sparkline", "waveform"}


# Convert a category, timestamp or number to the coordinate used by the renderer.
def _position(value, scale, categories, label):
    if scale == "category":
        name = _text(value, label, 80) if isinstance(value, str) else str(_number(value, label))
        if name not in categories:
            if len(categories) >= 48:
                raise ValueError("Plot supports up to 48 categories")
            categories[name] = len(categories)
        return categories[name]
    parsed = _timestamp(value, label) if scale == "time" else _number(value, label)
    if scale == "log" and parsed <= 0:
        raise ValueError(f"{label} must be positive for a logarithmic axis")
    return parsed


# Normalize ordinary measurements, intervals, candles and heatmap cells.
def _point(raw, kind, scale, categories, y_scale):
    point = dict(zip(("x", "y", "label"), raw)) if isinstance(raw, list) and 2 <= len(raw) <= 3 else raw
    if not isinstance(point, dict):
        raise ValueError("Use a point object or an [x, y] pair")
    x = _position(point.get("x"), scale, categories, "Point x")
    label = _text(point.get("label"), "Point label", 120, optional=True)
    result = {"x": x, "label": label}
    if kind in ("candlestick", "range"):
        low, high = (_number(point.get(key), f"Point {key}") for key in ("low", "high"))
        if low > high or (y_scale == "log" and low <= 0):
            raise ValueError("Point low and high must form a valid range on the chosen axis")
        result.update(low=low, high=high, y=(low + high) / 2)
        if kind == "candlestick":
            opened = _number(point.get("open"), "Point open")
            closed = _number(point.get("close", point.get("y")), "Point close")
            if not (low <= opened <= high and low <= closed <= high):
                raise ValueError("Point open and close must be inside low and high")
            result.update(open=opened, y=closed)
        return result
    if "y" not in point:
        raise ValueError("Point y is required. Use null to mark a gap")
    if point["y"] is None and kind in POINT_KINDS:
        return {**result, "y": None}
    result["y"] = _position(point["y"], y_scale, {}, "Point y")
    if kind == "heatmap":
        result["value"] = _number(point.get("value"), "Heatmap value")
    return result


# Bin raw samples with a shared domain so series counts remain comparable.
def _histogram(series, bins, domain):
    samples = [sample for item in series for sample in item["samples"]]
    if domain is None:
        lower, upper = min(samples), max(samples)
        padding = max(abs(lower) * 0.01, 0.5) if lower == upper else 0
        domain = [lower - padding, upper + padding]
    lower, upper = domain
    step = (upper - lower) / bins
    for item in series:
        counts = [0] * bins
        for sample in item.pop("samples"):
            if lower <= sample <= upper:
                counts[min(bins - 1, int((sample - lower) / step))] += 1
        item["points"] = [{"x": lower + (i + 0.5) * step, "y": count, "low_x": lower + i * step,
                           "high_x": lower + (i + 1) * step} for i, count in enumerate(counts)]
    return domain


# Normalize a dataset and infer the X domain when it contains measured data.
def _dataset(row, names, kind, scale, y_scale, categories):
    series = []
    for index, item in enumerate(_records(row.get("series"), "series", 8, single=True)):
        try:
            entry = {**_appearance(item, names), "label": _text(item.get("label"), "Series label", optional=True),
                     "tone": _tone(item)}
            sources = item.keys() & {"points", "expression", "samples"}
            if len(sources) != 1:
                raise ValueError("Use exactly one of points, expression, or histogram samples")
            if "samples" in sources:
                samples = _collection(item["samples"], "samples")
                if kind != "histogram" or not isinstance(samples, list) or not 1 <= len(samples) <= 720:
                    raise ValueError("Histogram series need 1 to 720 samples")
                entry["samples"] = [_number(sample, "Sample") for sample in samples]
            elif "points" in sources:
                raw = _collection(item["points"], "points")
                if kind == "histogram" or not isinstance(raw, list) or not 1 <= len(raw) <= MAX_POINTS:
                    raise ValueError(f"Use 1 to {MAX_POINTS} points, or samples for a histogram")
                points = []
                for position, point in enumerate(raw):
                    try:
                        points.append(_point(point, kind, scale, categories, y_scale))
                    except ValueError as exc:
                        raise ValueError(f"points[{position}]. {exc}") from exc
                entry["points"] = sorted(points, key=lambda point: point["x"])
            else:
                if kind not in POINT_KINDS or scale == "category":
                    raise ValueError("Use points for this chart type or categorical axis")
                entry["expression"] = _expression(item["expression"], names | {"x"})
            series.append(entry)
        except ValueError as exc:
            raise ValueError(f"series[{index}]. {exc}") from exc

    # Formula sampling needs explicit bounds. A single measured point still needs a nonzero domain.
    fixed_x = "x_min" in row or "x_max" in row
    domain = _axis(row, "x", scale) if fixed_x else None
    if kind == "histogram":
        bins = row.get("bins", 10)
        if type(bins) is not int or not 2 <= bins <= 36:
            raise ValueError("bins must be an integer from 2 to 36")
        domain = _histogram(series, bins, domain)
    if domain is None:
        if any("expression" in entry for entry in series):
            raise ValueError("Set x_min and x_max on the plot block for formula series")
        positions = [point["x"] for entry in series for point in entry["points"]]
        lower, upper = min(positions), max(positions)
        padding = 60_000 if scale == "time" else max(abs(lower) * 0.01, 1)
        if scale == "log":
            domain = [lower / 2, upper * 2] if lower == upper else [lower, upper]
        else:
            domain = [lower - padding, upper + padding] if lower == upper else [lower, upper]
    if scale == "category":
        domain = [-0.5, len(categories) - 0.5]
    return {"series": series, "x": domain, **({"fixed_x": True} if fixed_x else {})}


# Read a declared control or computed binding without allowing arbitrary property lookups.
def _binding(row, key, names):
    value = row.get(key)
    if value is not None and (not isinstance(value, str) or value not in names):
        raise ValueError(f"{key} must name an existing control or computed value")
    return value


# Compile chart configuration and keep exact measured data alongside computed series.
def _plot(row, names):
    kind = _plot_kind(row)
    if kind in ("pie", "donut", "gauge"):
        total = _number(row["total"], "Plot total") if "total" in row else None
        if total is not None and total <= 0:
            raise ValueError("Plot total must be positive")
        return {"kind": kind, "items": _items(row, names), "total": total,
                "legend": row.get("legend") if type(row.get("legend")) is bool else None}
    if row.get("items") or row.get("metrics"):
        raise ValueError('Put ordinary metrics in a separate {"type":"metrics","items":[...]} block')

    # Parse scales and optional controls before normalizing the series or periods.
    scale = _choice(row.get("x_scale", "category" if kind == "radar" else "linear"),
                    ("linear", "time", "category", "log"), "x scale")
    y_scale = _choice(row.get("y_scale", "linear"), ("linear", "log"), "y scale")
    if kind == "histogram" and (scale != "linear" or y_scale != "linear"):
        raise ValueError("Histogram bins and counts use linear scales")
    if y_scale == "log" and kind in ("stacked_bar", "bar", "grouped_bar", "waveform", "radar"):
        raise ValueError("This chart type needs a linear y scale")
    result = {
        "kind": kind, "x_scale": scale, "y_scale": y_scale, "fill": row.get("fill") is True or kind == "area",
        "y": _axis(row, "y", y_scale) if "y_min" in row or "y_max" in row else None,
        "scale": _choice(row.get("scale", "auto"), ("auto", "shared", "fit"), "plot scaling mode"),
        "period_control": _binding(row, "period_control", names),
        "cursor": row.get("cursor") is not False,
        "zoom": row.get("zoom") is True, "range_select": row.get("range_select") is True,
        "legend": row.get("legend") if type(row.get("legend")) is bool else None,
    }
    for key in ("x_label", "y_label", "x_unit", "y_unit"):
        result[key] = _text(row.get(key), key, 60, optional=True)
    if scale == "time":
        result["time_zone"] = _plot_time_zone(row.get("time_zone", "UTC"))
    result["markers"] = [
        {"x": _expression(item.get("x"), names), "y": _expression(item.get("y"), names), "tone": _tone(item),
         "label": _text(item.get("label"), "Marker label", optional=True),
         "x_control": _binding(item, "x_control", names), "y_control": _binding(item, "y_control", names)}
        for item in _records(row.get("markers"), "markers", 8, optional=True)
    ]
    result["thresholds"] = [
        {"value": _expression(item.get("value"), names), "tone": _tone(item),
         "axis": _choice(item.get("axis", "y"), ("x", "y"), "threshold axis"),
         "label": _text(item.get("label"), "Threshold label", optional=True)}
        for item in _records(row.get("thresholds"), "thresholds", 8, optional=True)
    ]
    if result["period_control"] and "periods" not in row:
        raise ValueError("period_control needs a plot with periods")

    # Give all periods the same category coordinates and preserve per-period detail data.
    categories = {}
    if "periods" in row:
        if "series" in row:
            raise ValueError("Use either series or periods in a plot")
        periods = []
        defaults = {key: row[key] for key in ("x_min", "x_max", "bins") if key in row}
        for index, period in enumerate(_records(row["periods"], "periods", 12)):
            try:
                dataset = _dataset({**defaults, **period}, names, kind, scale, y_scale, categories)
                stats = _items({"type": "metrics", "items": period["stats"]}, names) if "stats" in period else []
                table = _table(period["table"], names) if "table" in period else None
                periods.append({"label": _text(period.get("label"), "Period label"),
                                "id": _text(period.get("id"), "Period ID", 80, optional=True), **dataset,
                                "stats": stats, "table": table})
            except ValueError as exc:
                raise ValueError(f"periods[{index}]. {exc}") from exc
        ids = [period["id"] for period in periods if period["id"]]
        if len(set(ids)) != len(ids):
            raise ValueError("Period IDs must be unique")
        result["periods"] = periods
    elif (kind in POINT_KINDS and (result["markers"] or result["thresholds"])
          and _collection(row.get("series"), "series") in (None, [])):
        if scale == "category" or result["y"] is None or not {"x_min", "x_max"} <= row.keys():
            raise ValueError("A plot with only markers or thresholds needs explicit x and y bounds "
                             "and a noncategorical x axis")
        result.update(series=[], x=_axis(row, "x", scale), fixed_x=True)
    else:
        result.update(_dataset(row, names, kind, scale, y_scale, categories))
    if categories:
        result["categories"] = list(categories)
        for dataset in result.get("periods", (result,)):
            dataset["x"] = [-0.5, len(categories) - 0.5]
    return result


# Recognize a candle series declared at the wrong level when no plot kind was requested.
def _plot_kind(row):
    if "kind" in row:
        return _choice(row["kind"], PLOT_KINDS, "plot kind")
    periods = _collection(row.get("periods"), "periods")
    datasets = periods if isinstance(periods, list) else [row]
    series = []
    for dataset in datasets:
        if isinstance(dataset, dict):
            items = _collection(dataset.get("series"), "series")
            if isinstance(items, dict):
                items = [items]
            if isinstance(items, list):
                series.extend(items)
    if series and all(isinstance(item, dict) and item.get("kind", item.get("type")) == "candlestick" for item in series):
        return "candlestick"
    return "area" if row.get("fill") is True else "line"


# Validate the timezone used to label normalized timestamps and tooltips.
def _plot_time_zone(value):
    zone = _text(value, "time_zone", 80)
    if zone in ("UTC", "local"):
        return zone
    try:
        ZoneInfo(zone)
    except (ValueError, ZoneInfoNotFoundError) as exc:
        raise ValueError("time_zone must be UTC, local or an IANA zone such as Europe/Paris") from exc
    return zone


# Keep image references small so the same widget can be restored in the chat history.
def _image(value, images):
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("Image must be an object with alt text and a URL or uploaded file ID")
    file_id = value.get("file_id")
    url = _web_url(value.get("url"))
    query = _text(value.get("search_query"), "Image search query", 200, optional=True)
    result_id = value.get("result_id")
    thumbnail = _web_url(value.get("thumbnail_url"))
    page = _web_url(value.get("page_url"))
    if result_id is not None:
        if not isinstance(result_id, str) or not query or file_id or url:
            raise ValueError("Use search_query and result_id together, or a URL or file_id")
        hit = images.get((query.casefold(), result_id))
        if hit is None:
            raise ValueError("Image search result not found. Use the query and ID returned in this reply")
        url, thumbnail, page, query = hit
    elif url in images:
        _, preview, source, query = images[url]
        thumbnail, page = thumbnail or preview, page or source
    else:
        query = ""
    if file_id is not None and (not isinstance(file_id, str) or not re.fullmatch(r"[a-f0-9]{32}", file_id)):
        raise ValueError("Use the ID of an existing uploaded image")
    if bool(url or thumbnail) == bool(file_id):
        raise ValueError("Use exactly one image URL, search result or uploaded file ID")
    return {
        "alt": _text(value.get("alt"), "Image alt text", 200), "url": url, "file_id": file_id,
        "thumbnail_url": thumbnail, "page_url": page, "search_query": query,
        "fit": _choice(value.get("fit", "cover"), ("cover", "contain"), "image fit"),
        "ratio": _choice(value.get("ratio", "original"), ("original", "square", "wide", "portrait"), "image ratio"),
    }


# Normalize reusable cards for tiles, illustrated lists and before/after states.
def _cards(value, field, names, images):
    cards = []
    for index, card in enumerate(_records(value, field, 12, single=True)):
        try:
            normalized = {**_appearance(card, names), "title": _text(card.get("title"), "Card title", optional=True),
                          "value": _text(card.get("value"), "Card value", optional=True),
                          "text": _text(card.get("text"), "Card text", 400, optional=True),
                          "icon": _text(card.get("icon"), "Card icon", 16, optional=True),
                          "image": _image(card.get("image"), images), "href": _web_url(card.get("href")),
                          "tone": _tone(card)}
            for key in ("text_expression", "value_expression"):
                if key in card:
                    normalized[key] = _expression(card[key], names)
            if not any(normalized.get(key) for key in (
                "title", "value", "text", "icon", "image", "text_expression", "value_expression",
            )):
                raise ValueError("A card needs text, a value, an icon or an image")
            cards.append(normalized)
        except ValueError as exc:
            raise ValueError(f"{field}[{index}]. {exc}") from exc
    return cards


# Accept paired comparison groups as well as a flat array for each side.
def _card_groups(row, kind, names, images):
    cards = row.get("cards", row.get("before") if kind == "comparison" else row.get("items"))
    after = row.get("after")
    labels = [row.get("before_label"), row.get("after_label")]
    if kind == "comparison":
        groups = _collection(cards, "cards")
        if after is None and isinstance(groups, list) and len(groups) == 2 and all(
            isinstance(group, dict) and "cards" in group for group in groups
        ):
            cards, after = (group["cards"] for group in groups)
            labels = [group.get("title") for group in groups]
    block = {"cards": _cards(cards, "cards (or before)" if kind == "comparison" else "cards", names, images)}
    if kind == "carousel" and not any(card["image"] for card in block["cards"]):
        raise ValueError("A carousel needs at least one image")
    if kind in ("grid", "comparison"):
        if "grid_columns" in row:
            columns = row["grid_columns"]
            if type(columns) is not int or not 1 <= columns <= 4:
                raise ValueError("grid_columns must be an integer from 1 to 4")
            block["grid_columns"] = columns
    if kind == "grid":
        block["layout"] = _choice(row.get("layout", "auto"),
                                  ("auto", "compact", "stretch", "inline", "accent"), "grid layout")
        block["image_layout"] = _choice(row.get("image_layout", "auto"), ("auto", "original"), "image layout")
    if kind == "media":
        block["side"] = _choice(row.get("side", "left"), ("left", "right"), "media side")
        block["size"] = _choice(row.get("size", "small"), ("small", "medium", "large"), "media size")
    if kind == "comparison":
        block["after"] = _cards(after, "after", names, images)
        block["transition"] = _text(row.get("transition"), "Transition label", optional=True)
        block["labels"] = [_text(label, "Comparison state label", optional=True) for label in labels]
        block["layout"] = _choice(row.get("layout", "stacked"), ("stacked", "paired", "side_by_side"),
                                  "comparison layout")
        if block["layout"] == "paired":
            block["direction"] = _choice(row.get("direction", "vertical"), ("vertical", "horizontal"),
                                         "comparison direction")
            block["highlight_changes"] = row.get("highlight_changes") is True
            block["show_delta"] = row.get("show_delta") is True
    for field in ("filter_by", "order_by"):
        if binding := _binding(row, field, names):
            block[field] = binding
    return block


# Keep table rows aligned with their column headers.
def _table(row, names):
    columns = row.get("columns")
    if not isinstance(columns, list) or not 1 <= len(columns) <= 8:
        raise ValueError("A table needs 1 to 8 columns")
    values = row.get("rows")
    if not isinstance(values, list) or not 1 <= len(values) <= 48:
        raise ValueError("A table needs 1 to 48 rows")
    if any(not isinstance(value, list) or len(value) != len(columns) for value in values):
        raise ValueError("Each table row must have exactly one cell per column")
    return {"columns": [_text(column, "Table heading", 80) for column in columns],
            "rows": [[_number(cell, "Numeric cell") if type(cell) in (int, float)
                      else _text(cell, "Table cell", 220, optional=True) for cell in value] for value in values],
            "sortable": row.get("sortable") is True, "rank": row.get("rank") is True,
            "filter_by": _binding(row, "filter_by", names), "order_by": _binding(row, "order_by", names)}


# Let tab panels contain prose, tabular data, or both.
def _tabs(value, names, images, depth, field):
    tabs = []
    for index, tab in enumerate(_records(value, field, 8)):
        try:
            text = _source_text(tab.get("text"), "Panel text", 1200, optional=True)
            table = _table(tab, names) if "columns" in tab or "rows" in tab else {}
            blocks = _blocks(tab["blocks"], names, images, depth + 1) if "blocks" in tab else []
            if not text and not table and not blocks:
                raise ValueError("Each panel needs text, a table or blocks")
            tabs.append({**_appearance(tab, names), "label": _text(tab.get("label"), "Panel label"), "text": text,
                         "blocks": blocks, "open": tab.get("open") is True, **table})
        except ValueError as exc:
            raise ValueError(f"{field}[{index}]. {exc}") from exc
    return tabs


# Resolve explicit user actions to a web link or a draft for the chat composer.
def _actions(value):
    actions = []
    for row in _records(value, "Actions", 8):
        href = _web_url(row.get("href"))
        prompt = _source_text(row.get("prompt"), "Follow-up prompt", 800, optional=True).strip()
        if bool(href) == bool(prompt):
            raise ValueError("Each action needs either a link or a follow-up prompt")
        actions.append({"label": _text(row.get("label"), "Action label"), "href": href, "prompt": prompt})
    return actions


# Validate converter factors in a common base unit, including affine temperature scales.
def _converter(row):
    units = []
    for item in _records(row.get("units"), "units", 24):
        factor = _number(item.get("factor"), "Unit factor")
        if not 1e-12 <= abs(factor) <= 1e12:
            raise ValueError("Unit factors must be nonzero and within the supported range")
        units.append({"id": _text(item.get("id"), "Unit ID", 24), "label": _text(item.get("label"), "Unit label"),
                      "factor": factor, "offset": _number(item.get("offset", 0), "Unit offset")})
    ids = [unit["id"] for unit in units]
    if len(ids) < 2 or len(set(ids)) != len(ids):
        raise ValueError("A converter needs at least two unique units")
    return {"units": units, "value": _number(row.get("value", 1), "Converter value"),
            "from": _choice(row.get("from", ids[0]), ids, "source unit"),
            "to": _choice(row.get("to", ids[1]), ids, "target unit")}


# Normalize dated events or a plain schedule without inventing timestamps.
def _events(row, names, calendar=False):
    items = []
    for item in _records(row.get("items"), "items", 48, optional=calendar):
        date = _text(item.get("date"), "Event date", 10, optional=not calendar)
        if date and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
            raise ValueError("Event dates use YYYY-MM-DD")
        if date:
            _timestamp(date, "Event date")
        items.append({"title": _text(item.get("title"), "Event title"),
                      "detail": _text(item.get("detail"), "Event detail", 400, optional=True),
                      "time": _text(item.get("time"), "Event time", optional=True), "date": date,
                      "href": _web_url(item.get("href")), "tone": _tone(item)})
    if not calendar:
        return {"items": items, "filter_by": _binding(row, "filter_by", names),
                "order_by": _binding(row, "order_by", names)}
    month = _text(row.get("month", items[0]["date"][:7] if items else None), "Calendar month", 7)
    if not re.fullmatch(r"\d{4}-\d{2}", month):
        raise ValueError("Calendar month uses YYYY-MM")
    _timestamp(month + "-01", "Calendar month")
    return {"items": items, "month": month}


# Normalize checklist tasks, study cards and questions for native controls.
def _tasks(row, names):
    kind = row["type"]
    items = []
    for index, item in enumerate(_records(row.get("items"), "items", 32)):
        data = {**_appearance(item, names), "id": _identifier(item.get("id", f"item{index + 1}"))}
        if kind == "checklist":
            data.update(label=_text(item.get("label"), "Task label"),
                        detail=_text(item.get("detail"), "Task detail", 400, optional=True),
                        checked=item.get("checked") is True)
        elif kind == "flashcards":
            data.update(front=_text(item.get("front"), "Card front", 600), back=_text(item.get("back"), "Card back", 600))
        else:
            options, answer = item.get("options"), item.get("answer")
            if not isinstance(options, list) or not 2 <= len(options) <= 8:
                raise ValueError(f"items[{index}].options needs 2 to 8 labels")
            if type(answer) is not int or not 0 <= answer < len(options):
                raise ValueError(f"items[{index}].answer needs a zero-based option index")
            data.update(question=_text(item.get("question"), "Question", 400), answer=answer,
                        options=[_text(option, "Answer option", 200) for option in options],
                        explanation=_text(item.get("explanation"), "Answer explanation", 400, optional=True))
        items.append(data)
    if len({item["id"] for item in items}) != len(items):
        raise ValueError("Item IDs must be unique")
    return {"items": items, "progress": row.get("progress") is not False}


# Keep matrix and segment layouts based on the same small cell representation.
def _cell_lanes(row, names):
    columns = row.get("columns", [])
    if not isinstance(columns, list) or len(columns) > 24:
        raise ValueError("columns must contain up to 24 labels")
    lanes = []
    for lane in _records(row.get("lanes"), "lanes", 12):
        cells = [{**_appearance(cell, names), "label": _text(cell.get("label"), "Cell label", 80),
                  "tone": _tone(cell), "detail": _text(cell.get("detail"), "Cell detail", 300, optional=True)}
                 for cell in _records(lane.get("cells"), "cells", 24)]
        if columns and len(cells) != len(columns):
            raise ValueError("Each matrix row must have exactly one cell per column")
        lanes.append({"label": _text(lane.get("label"), "Lane label", optional=True), "cells": cells})
    return {"lanes": lanes, "columns": [_text(column, "Column label", 80) for column in columns]}


# Require a real endpoint on both sides of each sequence message.
def _sequence(row, names):
    actors = row.get("actors")
    if not isinstance(actors, list) or not 2 <= len(actors) <= 8:
        raise ValueError("actors needs 2 to 8 labels")
    actors = [_text(actor, "Actor label", 80) for actor in actors]
    if len(set(actors)) != len(actors):
        raise ValueError("Actor labels must be unique")
    messages = []
    for item in _records(row.get("messages"), "messages", 32):
        start = _choice(item.get("from"), actors, "sequence sender")
        end = _choice(item.get("to"), actors, "sequence recipient")
        if start == end:
            raise ValueError("Use different sender and recipient labels for a sequence message")
        messages.append({**_appearance(item, names), "from": actors.index(start), "to": actors.index(end),
                         "label": _text(item.get("label"), "Message label", 200), "reply": item.get("reply") is True})
    return {"actors": actors, "messages": messages}


# Keep the matchup and its optional period scores and detail views together.
def _scoreboard(row, names, images, depth):
    teams = _records(row.get("teams"), "teams", 2)
    if len(teams) != 2:
        raise ValueError("A scoreboard needs two teams")
    result = {
        "teams": [{"name": _text(team.get("name"), "Team name"), "score": _number(team.get("score"), "Team score"),
                   "short_name": _text(team.get("short_name"), "Team abbreviation", 24, optional=True),
                   "record": _text(team.get("record"), "Team record", optional=True),
                   "image": _image(team.get("image"), images)} for team in teams],
        **{key: _text(row.get(key), key, optional=True) for key in ("event", "status", "date", "venue")},
    }
    if "final" in row:
        if type(row["final"]) is not bool:
            raise ValueError("final must be a boolean")
        result["final"] = row["final"]

    # Keep one score per team in the same order as the matchup.
    if "periods" in row:
        periods = []
        for index, period in enumerate(_records(row["periods"], "periods", 12, optional=True)):
            scores = period.get("scores")
            if not isinstance(scores, list) or len(scores) != 2:
                raise ValueError(f"periods[{index}].scores needs two scores in team order")
            periods.append({"label": _text(period.get("label"), "Period label", 40),
                            "scores": [_number(score, "Period score") for score in scores]})
        result["periods"] = periods
    if "tabs" in row:
        result["tabs"] = _tabs(row["tabs"], names, images, depth, "scoreboard.tabs")
    return result


# Build a bounded line diff using model-supplied texts as plain data.
def _diff(row):
    before = _source_text(row.get("before"), "before", 6000, optional=True).splitlines()
    after = _source_text(row.get("after"), "after", 6000, optional=True).splitlines()
    if not (before or after) or len(before) + len(after) > 360:
        raise ValueError("A diff needs text with up to 360 lines across both versions")
    lines = []
    for tag, a, b, c, d in SequenceMatcher(None, before, after).get_opcodes():
        if tag == "equal":
            lines.extend([" ", line] for line in before[a:b])
        else:
            lines.extend(["-", line] for line in before[a:b])
            lines.extend(["+", line] for line in after[c:d])
    return {"lines": lines, "language": _text(row.get("language"), "Language", 30, optional=True)}


# Normalize one component and discard fields its renderer does not use.
def _block(row, names, images, depth):
    kind = row.get("type")
    block = {**_appearance(row, names), "type": kind, "title": _text(row.get("title"), "Block title", optional=True),
             "note": _text(row.get("note"), "Block note", 260, optional=True),
             "unit": _text(row.get("unit"), "Block unit", 18, optional=True),
             "style": _choice(row.get("style", "auto"), STYLES, "block style"), "tone": _tone(row)}
    if "id" in row:
        block["id"] = _identifier(row["id"])
    source = row.get("source")
    if source is not None:
        if not isinstance(source, dict):
            raise ValueError("Source must be an object with a label")
        block["source"] = {"label": _text(source.get("label"), "Source label"),
                           "url": _web_url(source.get("url")),
                           "as_of": _text(source.get("as_of"), "Source date", optional=True)}

    # Keep only the fields supported by this block's renderer.
    if kind in ("metrics", "bars", "stacked"):
        block["items"] = _items(row, names)
        if kind == "metrics" and "layout" in row:
            block["layout"] = _choice(row["layout"], ("compact", "stretch"), "metrics layout")
        if kind in ("bars", "stacked") and "total" in row:
            block["total"] = _number(row["total"], "Bar total")
            if block["total"] <= 0:
                raise ValueError("Bar total must be positive")
    elif kind == "flow":
        block.update(_flow(row, names))
    elif kind == "timeline":
        block.update(_timeline(row, names))
    elif kind == "plot":
        block.update(_plot(row, names))
    elif kind in ("grid", "media", "comparison", "carousel"):
        block.update(_card_groups(row, kind, names, images))
    elif kind == "image_comparison":
        block["mode"] = _choice(row.get("mode", "side_by_side"), ("side_by_side", "slider"), "image comparison mode")
        for key in ("before", "after"):
            image = _image(row.get(key), images)
            if image is None:
                raise ValueError(f"{key} needs an image")
            block[key] = {**image, "label": _text(row[key].get("label"), "Image label", optional=True)}
    elif kind == "table":
        block.update(_table(row, names))
    elif kind in ("tabs", "details"):
        key = "tabs" if kind == "tabs" else "sections"
        block[key] = _tabs(row.get(key), names, images, depth, key)
        if kind == "tabs":
            block["select_by"] = _binding(row, "select_by", names)
    elif kind == "editor":
        editable = row.get("editable") is not False
        block["text"] = _source_text(row.get("text"), "Editor text", 5000, optional=editable)
        block["placeholder"] = _text(row.get("placeholder"), "Editor placeholder", optional=True)
        block["language"] = _text(row.get("language"), "Language", 30, optional=True)
        block.update(editable=editable, copy=row.get("copy") is True,
                     draft=row.get("draft") is True)
    elif kind == "actions":
        block["actions"] = _actions(row.get("actions"))
    elif kind == "text":
        if "expression" in row:
            block["expression"] = _expression(row["expression"], names)
        else:
            block["text"] = _source_text(row.get("text"), "Block text", 1200)
    elif kind == "template":
        expansion = expand_template(row.get("template"), _collection(row.get("data"), "template.data"))
        if expansion.get("controls") or expansion.get("computed"):
            raise ValueError("Put templates with controls or computations at the widget root")
        block["blocks"] = _blocks(expansion["blocks"], names, images, depth + 1)
    elif kind == "converter":
        block.update(_converter(row))
    elif kind in ("events", "calendar"):
        block.update(_events(row, names, calendar=kind == "calendar"))
    elif kind in ("checklist", "quiz", "flashcards"):
        block.update(_tasks(row, names))
    elif kind in ("matrix", "segments"):
        block.update(_cell_lanes(row, names))
    elif kind == "sequence":
        block.update(_sequence(row, names))
    elif kind == "scoreboard":
        block.update(_scoreboard(row, names, images, depth))
    elif kind == "diff":
        block.update(_diff(row))
    else:
        raise ValueError("Unknown widget block type. Use widget_help topic blocks")
    return block


# Validate nested components with paths and a common nesting limit.
def _blocks(value, names, images, depth=0):
    if depth > 3:
        raise ValueError("Widget blocks may nest up to three levels")
    blocks, ids = [], set()
    for index, row in enumerate(_records(value, "blocks", MAX_BLOCKS if depth == 0 else 8, single=True)):
        try:
            block = _block(row, names, images, depth)
            key = block.get("id")
            if key and key in ids:
                raise ValueError("Block IDs must be unique within their group")
            ids.add(key)
            block["bindings"] = sorted(set(_control_references(block)) - {"x"})
            blocks.append(block)
        except ValueError as exc:
            raise ValueError(f"blocks[{index}] ({row.get('type')}): {exc}") from exc
    return blocks


# Tool results

# Reject malformed or oversized arguments before they enter the provider and database transcripts.
def prepare_widget(arguments, limit=MAX_SPEC_BYTES, *, editing=False):
    try:
        if isinstance(arguments, dict) and set(arguments) == {"value"} and isinstance(arguments["value"], str):
            arguments = json.loads(arguments["value"])
        if not isinstance(arguments, dict):
            raise ValueError("Send one JSON object with the widget arguments")
        _check_size(arguments, limit)
    except (TypeError, ValueError, RecursionError) as exc:
        return {"ok": False, "error_result": _validation_error(exc, editing=editing)}
    return {"ok": True, "arguments": arguments}


# Allow larger payloads for source code while keeping the same argument handling.
def prepare_custom_widget(arguments):
    return prepare_widget(arguments, MAX_CUSTOM_SPEC_BYTES)


# Keep initial argument errors distinct from creation failures.
def prepare_widget_edit(arguments):
    return prepare_widget(arguments, MAX_CUSTOM_SPEC_BYTES, editing=True)


# Check the complete definition after an edit as well as the incoming arguments.
def _check_size(arguments, limit):
    encoded = json.dumps(arguments, ensure_ascii=False, allow_nan=False).encode("utf-8")
    if len(encoded) > limit:
        raise ValueError(f"Widget definition exceeds {limit // 1024} KiB. Shorten it before retrying")


# Return actionable validation feedback without disabling the tool loop.
def _validation_error(error, *, editing=False):
    prefix = "Widget was not changed." if editing else WIDGET_REJECTED
    return f"{prefix} {error}. Correct the field or continue with another widget. No quota was used."


_BINDINGS = {"filter_by", "order_by", "select_by", "period_control", "x_control", "y_control"}


# Discover actual field dependencies throughout nested components and configuration.
def _control_references(value):
    if isinstance(value, list):
        for child in value:
            yield from _control_references(child)
    elif isinstance(value, dict):
        for field, child in value.items():
            if field in _BINDINGS or field.endswith("expression") or field in ("when", "enabled_when", "error_when"):
                yield from _references(child)
            elif field == "markers":
                for marker in child:
                    yield from _references(marker["x"])
                    yield from _references(marker["y"])
                    yield from _control_references(marker)
            elif field == "thresholds":
                for threshold in child:
                    yield from _references(threshold["value"])
            else:
                yield from _control_references(child)


# Walk blocks in their reading order, including the content of tabs and sections.
def _all_blocks(blocks):
    for block in blocks:
        yield block
        yield from _all_blocks(block.get("blocks", ()))
        for panel in block.get("tabs", block.get("sections", ())):
            yield from _all_blocks(panel.get("blocks", ()))


# Check enumerable choices before a bound chart can silently fall back to its first period.
def _validate_period_choices(block, control):
    if control["type"] in ("multiselect", "checklist", "range", "xy"):
        raise ValueError(f"period_control {control['id']} needs a single period value")
    periods = block["periods"]
    names = {name for period in periods for name in (period["id"], period["label"]) if name}
    for option in control.get("options", ()):
        value = option["value"]
        if isinstance(value, str):
            if value in names:
                continue
            value = int(value) if re.fullmatch(r"[0-9]+", value) else None
        if value not in range(len(periods)):
            raise ValueError(f"period_control {control['id']} option {option['value']!r} must match a period ID, "
                             "label or zero-based index")


# Validate the structured widget and locate each error in the original call.
def _builtin_content(arguments, images):
    controls = _controls(arguments.get("controls"))
    mutable = {control["id"]: control for control in controls if control["type"] != "presets"}
    computed = _computed(arguments.get("computed"), set(mutable))
    names = set(mutable) | {value["id"] for value in computed}
    _bind_controls(controls, names)
    blocks = _blocks(arguments.get("blocks"), names, images)
    expanded = list(_all_blocks(blocks))
    if len(expanded) > 40:
        raise ValueError("Use up to 40 blocks including nested panels")

    # Check references, including the indirect use of inputs by named computed values.
    used = set(_control_references([blocks, controls]))
    for value in reversed(computed):
        if value["id"] in used:
            used.update(_references(value["expression"]))
    if unused := sorted(mutable.keys() - used):
        raise ValueError(f"Bind controls {', '.join(unused)} to a result, visibility, filtering or data selection")
    for block in expanded:
        if period_control := mutable.get(block.get("period_control")):
            _validate_period_choices(block, period_control)
        for marker in block.get("markers", ()):
            if any(mutable.get(marker[field], {}).get("type") not in ("number", "slider", "stepper")
                   for field in ("x_control", "y_control") if marker[field]):
                raise ValueError("Draggable markers need a numeric slider, number input or stepper")
    reset = arguments.get("reset")
    if reset is not None and type(reset) is not bool:
        raise ValueError("reset must be a boolean")
    return {"controls": controls, "computed": computed, "blocks": blocks, "reset": reset,
            "controls_position": _choice(arguments.get("controls_position", "auto"),
                                         ("top", "bottom", "auto"), "controls position")}


# Keep model-requested dimensions within the chat layout's practical range.
def _dimension(value, label, lower, upper):
    if type(value) is not int or not lower <= value <= upper:
        raise ValueError(f"{label} must be an integer from {lower} to {upper}")
    return value


# Store custom source as data until the client mounts its isolated preview document.
def _custom_content(arguments, images):
    custom = {
        "html": _source_text(arguments.get("html"), "HTML source", MAX_CUSTOM_SPEC_BYTES),
        "css": _source_text(arguments.get("css"), "CSS source", MAX_CUSTOM_SPEC_BYTES, optional=True),
        "javascript": _source_text(arguments.get("javascript"), "JavaScript source", MAX_CUSTOM_SPEC_BYTES,
                                   optional=True),
        "width": _dimension(arguments.get("width", 960), "Width", 320, 960),
        "height": _dimension(arguments.get("height", 360), "Height", 160, 900),
        "sizing": _choice(arguments.get("sizing", "responsive"), ("responsive", "canvas"), "sizing mode"),
    }
    if assets := _records(arguments.get("images"), "Widget images", 12, optional=True):
        custom["images"] = []
        seen = set()
        for index, asset in enumerate(assets):
            try:
                key = _identifier(asset.get("id"))
                if key in seen:
                    raise ValueError("Use unique image IDs in the widget")
                custom["images"].append({"id": key, **_image(asset, images)})
                seen.add(key)
            except ValueError as exc:
                raise ValueError(f"images[{index}]. {exc}") from exc
    return {"custom": custom}


# Validate the entire candidate before assigning a widget ID or committing a revision.
def _presentation(arguments, custom, images):
    if not isinstance(arguments, dict):
        raise ValueError("A widget definition must be an object")
    _check_size(arguments, MAX_CUSTOM_SPEC_BYTES if custom else MAX_SPEC_BYTES)
    allowed = CUSTOM_PARAMETERS if custom else WIDGET_PARAMETERS
    if unknown := sorted(arguments.keys() - allowed["properties"].keys()):
        raise ValueError(f"Unknown definition fields: {', '.join(unknown)}")
    title = _text(arguments.get("title"), "Widget title", optional=True)
    summary = _text(arguments.get("summary", title), "Widget summary", 400)
    style = _choice(arguments.get("style", "auto"), STYLES, "widget style")
    content = _custom_content(arguments, images) if custom else _builtin_content(_expand_definition(arguments), images)
    return {"title": title, "summary": summary, "style": style, **content}


# Move a template name out of data when a model nests it beside the template fields.
def _template_arguments(arguments):
    data = _collection(arguments.get("data"), "data")
    if not isinstance(data, dict) or "template" not in data:
        return arguments
    name = data["template"]
    if "template" in arguments and arguments["template"] != name:
        raise ValueError("Specify the same template name in both places or use only the top-level template")
    return {**arguments, "template": name, "data": {key: value for key, value in data.items() if key != "template"}}


# Let a template supply component, control and computation defaults.
def _expand_definition(arguments):
    arguments = _template_arguments(arguments)
    if "template" not in arguments:
        if "data" in arguments:
            raise ValueError("data requires a template name, for example template='gallery' beside data")
        return arguments
    expanded = expand_template(arguments["template"], _collection(arguments.get("data"), "data"))
    if "blocks" in arguments:
        extra = _records(arguments["blocks"], "Additional blocks", MAX_BLOCKS, single=True)
        expanded["blocks"] = [*expanded["blocks"], *extra]
    return {**expanded, **{key: value for key, value in arguments.items() if key not in ("template", "data", "blocks")}}


# Count photo-first compositions on their own, including mixed illustrated and explanatory rows.
def _quota_kind(presentation):
    blocks = list(_all_blocks(presentation.get("blocks", ())))
    supported = {"grid", "media", "comparison", "carousel", "image_comparison", "text", "template"}
    if not blocks or presentation.get("controls") or any(block["type"] not in supported for block in blocks):
        return "standard"
    for block in blocks:
        if block["type"] == "image_comparison" or any(
            card.get("image") for card in (*block.get("cards", ()), *block.get("after", ()))
        ):
            return "photo"
    return "standard"


# Ignore malformed optional URLs without discarding the other image sources.
def _search_url(value):
    try:
        return _web_url(value)
    except ValueError:
        return ""


# Apply changes by position while preserving blocks that are outside the edit.
def _edit_blocks(previous, edits):
    blocks = _records(previous, "blocks", MAX_BLOCKS, single=True).copy()
    for edit in _records(edits, "block_edits", 8, optional=True):
        operation = _choice(edit.get("op"), ("update", "insert", "remove"), "block operation")
        index = edit.get("index", len(blocks) if operation == "insert" else None)
        limit = len(blocks) if operation == "insert" else len(blocks) - 1
        if type(index) is not int or not 0 <= index <= limit:
            raise ValueError(f"Use a valid zero-based block index for {operation}")
        if operation == "remove":
            del blocks[index]
            continue
        fields = edit.get("block")
        if not isinstance(fields, dict):
            raise ValueError(f"{operation} requires a block object")
        if operation == "insert":
            blocks.insert(index, fields)
        else:
            blocks[index] = {**blocks[index], **fields}
    return blocks


# Replace small code fragments only when the quoted text occurs exactly once.
def _edit_source(arguments, edits):
    for edit in _records(edits, "source_edits", 8, optional=True):
        field = _choice(edit.get("field"), ("html", "css", "javascript"), "source field")
        before = _source_text(edit.get("find"), "Text to find", MAX_CUSTOM_SPEC_BYTES)
        after = _source_text(edit.get("replace"), "Replacement text", MAX_CUSTOM_SPEC_BYTES, optional=True)
        source = arguments.get(field, "") or ""
        if source.count(before) != 1:
            raise ValueError(f"source_edits must match exactly one fragment in {field}")
        arguments[field] = source.replace(before, after, 1)


# Build an immutable snapshot for streaming, restoring and copying the current revision.
def _widget_result(widget_id, revision, presentation, quotas):
    widget = {"version": 1, "id": widget_id, "revision": revision, **presentation}
    block_types = ", ".join(f"{index}: {block['type']}" for index, block in enumerate(widget.get("blocks", ())))
    hint = f" Blocks ({block_types})." if block_types else ""
    if widget.get("custom"):
        fields = ", ".join(key for key in ("html", "css", "javascript") if widget["custom"].get(key))
        hint = f" Source fields ({fields})."
    action = "displayed" if revision == 1 else "updated in place"
    heading = widget["title"] or "Inline widget"
    return {"model_context": f"Widget {action}: {heading} (ID {widget_id}). {widget['summary']}{hint} {quotas}",
            "ui": {"kind": WIDGET_KIND, "status": "done"}, "widget": widget}


# Accepted definition and immutable presentation for a widget in the current reply.
@dataclass(frozen=True)
class _Revision:
    definition: dict
    presentation: dict
    custom: bool
    number: int
    quota: str


# Hold only the current answer's widget definitions and independent success counts.
class WidgetTurn:
    # Start an empty turn and guard commits from concurrent tool calls.
    def __init__(self):
        self._lock = Lock()
        self._widgets = {}
        self._images = {}
        self._edits = 0

    # Keep search references scoped to the current reply and retain their preview and source URLs.
    def remember_images(self, result):
        query = " ".join(str(result.get("query") or "").split())[:200]
        if not query or result.get("status") != "done":
            return
        with self._lock:
            for record in result.get("images", ()):
                if not isinstance(record, dict) or not isinstance(record.get("id"), str):
                    continue
                url, thumbnail, page = (_search_url(record.get(key)) for key in ("image_url", "thumbnail_url", "page_url"))
                if url or thumbnail:
                    entry = (url, thumbnail, page, query)
                    self._images[(query.casefold(), record["id"])] = entry
                    if url:
                        self._images[url] = entry
                    if thumbnail:
                        self._images[thumbnail] = entry

    # Check the same definition used by creation without holding a slot or publishing a snapshot.
    def validate(self, arguments):
        with self._lock:
            try:
                definition = _collection(arguments.get("definition"), "definition")
                if not isinstance(definition, dict):
                    raise ValueError("Use the render_widget or render_custom_widget arguments object in definition")
                _presentation(definition, "html" in definition, self._images)
            except (TypeError, ValueError, RecursionError) as exc:
                return _validation_error(exc) + " " + self._remaining()
            return "Definition is valid. Call the render tool to display it. " + self._remaining()

    # Count accepted widgets by their current presentation and keep edit slots independent.
    def _remaining(self):
        counts = {kind: sum(item.quota == kind for item in self._widgets.values()) for kind in ("standard", "photo")}
        return (f"Remaining in this reply: {WIDGET_CALL_QUOTA - counts['standard']} standard, "
                f"{WIDGET_IMAGE_QUOTA - counts['photo']} photo, {WIDGET_EDIT_QUOTA - self._edits} edits.")

    # Apply the creation limit only after a definition is valid and distinct.
    def _quota_error(self, kind):
        quota = WIDGET_IMAGE_QUOTA if kind == "photo" else WIDGET_CALL_QUOTA
        if sum(item.quota == kind for item in self._widgets.values()) < quota:
            return None
        return (f"The limit of {quota} successful {kind} widget creations applies until the next user message. "
                f"You can still edit an existing widget. {self._remaining()}")

    # Validate a new widget before charging its creation quota.
    def create(self, arguments, *, custom=False):
        with self._lock:
            try:
                presentation = _presentation(arguments, custom, self._images)
            except (TypeError, ValueError, RecursionError) as exc:
                return _validation_error(exc) + " " + self._remaining()
            for widget_id, existing in self._widgets.items():
                if existing.presentation == presentation:
                    return (f"This widget is already displayed (ID {widget_id}). Use edit_widget to change it. "
                            + self._remaining())
            kind = _quota_kind(presentation)
            if error := self._quota_error(kind):
                return error
            widget_id = uuid4().hex
            self._widgets[widget_id] = _Revision(deepcopy(arguments), presentation, custom, 1, kind)
            return _widget_result(widget_id, 1, presentation, self._remaining())

    # Apply and validate a patch to a widget owned by this answer before publishing its new revision.
    def edit(self, arguments):
        widget_id = arguments.get("widget_id")
        if not isinstance(widget_id, str):
            return _validation_error("Use a widget ID returned by a creation call in this reply", editing=True)
        with self._lock:
            previous = self._widgets.get(widget_id)
            if previous is None:
                return _validation_error("Use a widget ID returned by a creation call in this reply", editing=True)
            try:
                updated = self._patched_definition(previous.definition, arguments, previous.custom)
                candidate = _presentation(updated, previous.custom, self._images)
            except (TypeError, ValueError, RecursionError) as exc:
                return _validation_error(exc, editing=True) + " " + self._remaining()
            if candidate == previous.presentation:
                return f"Widget {widget_id} already has these values. No edit was used. {self._remaining()}"
            for other_id, other in self._widgets.items():
                if widget_id != other_id and candidate == other.presentation:
                    return f"Widget {other_id} already has this presentation. No edit was used. {self._remaining()}"
            if self._edits >= WIDGET_EDIT_QUOTA:
                return (f"Widget edit quota exceeded. The limit of {WIDGET_EDIT_QUOTA} successful edits applies "
                        f"until the next user message. {self._remaining()}")
            kind = _quota_kind(candidate)
            if kind != previous.quota and (error := self._quota_error(kind)):
                return "Widget was not changed. " + error
            self._edits += 1
            revision = previous.number + 1
            self._widgets[widget_id] = _Revision(updated, candidate, previous.custom, revision, kind)
            return _widget_result(widget_id, revision, candidate, self._remaining())

    # Keep built-in block edits and custom source edits within their respective widget types.
    def _patched_definition(self, original, changes, custom):
        fields = _PRESENTATION_FIELDS.keys()
        allowed = {"widget_id", *fields}
        allowed.update(("custom", "source_edits") if custom else (*_STRUCTURED_FIELDS, "block_edits"))
        if unknown := sorted(changes.keys() - allowed):
            raise ValueError(f"Unknown edit fields: {', '.join(unknown)}")
        updated = deepcopy(original)
        updated.update({key: changes[key] for key in fields if key in changes})
        if custom:
            if "custom" in changes:
                fields = changes["custom"]
                if not isinstance(fields, dict) or set(fields) - _CUSTOM_FIELDS.keys():
                    raise ValueError("Use only HTML, CSS, JavaScript, images and sizing fields inside custom")
                updated.update(fields)
            _edit_source(updated, changes.get("source_edits"))
            return updated

        # A block edit materializes a template when it targets generated blocks by index.
        updated = _template_arguments(updated)
        block_fields = changes.keys() & {"blocks", "block_edits"}
        if len(block_fields) > 1 or (block_fields and changes.keys() & {"template", "data"}):
            raise ValueError("Use only one of blocks, block_edits, or template data changes")
        if block_fields and "template" in updated:
            updated = _expand_definition(updated)
        if "template" in changes:
            updated.pop("blocks", None)
            if changes["template"] != updated.get("template"):
                updated.pop("data", None)
        if "data" in changes:
            data = _collection(changes["data"], "data")
            if not isinstance(data, dict):
                raise ValueError("Template data changes must be an object")
            updated["data"] = {**(_collection(updated.get("data"), "data") or {}), **data}
        if "block_edits" in changes:
            updated["blocks"] = _edit_blocks(updated.get("blocks"), changes["block_edits"])
        updated.update({key: changes[key] for key in (_STRUCTURED_FIELDS.keys() - {"data"}) & changes.keys()})
        return updated


# Read the shared turn state, with a temporary state for standalone tool invocations.
def _turn(context):
    turn = (context or {}).get("widget_turn")
    return turn if isinstance(turn, WidgetTurn) else WidgetTurn()


# Create a structured widget in the active reply.
def render_widget(arguments, context=None):
    return _turn(context).create(arguments)


# Create an isolated custom widget in the active reply.
def render_custom_widget(arguments, context=None):
    return _turn(context).create(arguments, custom=True)


# Publish a new revision without adding another widget to the reply.
def edit_widget(arguments, context=None):
    return _turn(context).edit(arguments)


# Check a proposed definition without displaying it.
def validate_widget(arguments, context=None):
    return _turn(context).validate(arguments)


# Return specific fields and examples on demand without charging a widget quota.
def widget_help(arguments):
    topic = arguments.get("topic")
    return widget_reference(topic.strip().lower() if isinstance(topic, str) else "")


# Bind the presentation handler directly into the shared function-call loop.
WIDGET_SERVER = {
    "id": SERVER_ID,
    "name": "Generative UI",
    "server_file": __file__,
    "server_callable": None,
    "tool_handlers": {TOOL_NAME: render_widget, CUSTOM_TOOL_NAME: render_custom_widget, EDIT_TOOL_NAME: edit_widget,
                      HELP_TOOL_NAME: widget_help, VALIDATE_TOOL_NAME: validate_widget},
    "tool_preparers": {TOOL_NAME: prepare_widget, CUSTOM_TOOL_NAME: prepare_custom_widget,
                       EDIT_TOOL_NAME: prepare_widget_edit},
    "tools": [{
        "id": TOOL_NAME,
        "alias": TOOL_NAME,
        "name": "Render widget",
        "prepares_arguments": True,
        "optional_for_answers": True,
        "description": "Render a completed visual inside the answer. Supply template + data or component blocks. "
        "For example, {template:'stats', summary:'FP16 uses 256 MB', data:{items:[{label:'FP16',value:256,unit:'MB'}]}}. "
        "Call widget_help for exact field names. Supply periods or points for measured data and controls for inputs "
        "that produce a useful change. Use the answer's language for all visible text.",
        "parameters": WIDGET_PARAMETERS,
    }, {
        "id": CUSTOM_TOOL_NAME,
        "alias": CUSTOM_TOOL_NAME,
        "name": "Render custom widget",
        "prepares_arguments": True,
        "optional_for_answers": True,
        "description": "Show a self-contained HTML/CSS/JavaScript demo, simulator or mini-game inline. "
        "Use widget_help topic custom for the available ASLM theme variables and aslm-* classes. "
        "Keep controls in the document flow and use canvas sizing for a fixed-ratio surface.",
        "parameters": CUSTOM_PARAMETERS,
    }, {
        "id": EDIT_TOOL_NAME,
        "alias": EDIT_TOOL_NAME,
        "name": "Edit widget",
        "prepares_arguments": True,
        "optional_for_answers": True,
        "description": "Update a widget created in the current reply by its returned ID. Supply only the changes. "
        "Use block_edits for indexed changes, blocks for a full replacement, data for template fields, or "
        "source_edits for exact fragments of custom HTML, CSS or JavaScript. Successful edits have their own quota.",
        "parameters": EDIT_PARAMETERS,
    }, {
        "id": HELP_TOOL_NAME,
        "alias": HELP_TOOL_NAME,
        "name": "Widget help",
        "optional_for_answers": True,
        "description": "Get the built-in template catalog or a compact example by topic. Common topics include "
        "plot, controls, blocks, grid, images, custom, edit, converter, weather, market and scoreboard.",
        "parameters": _object(topic=_TEXT),
    }, {
        "id": VALIDATE_TOOL_NAME,
        "alias": VALIDATE_TOOL_NAME,
        "name": "Validate widget",
        "optional_for_answers": True,
        "description": "Check a widget definition before publishing when unsure about a complex layout. "
        "A valid definition still needs a render call. This tool uses no creation slots.",
        "parameters": VALIDATE_PARAMETERS,
    }],
}


# Find valid widget snapshots in persisted tool results.
def widget_payload(entry):
    if not isinstance(entry, dict) or entry.get("server_id") != SERVER_ID:
        return None
    structured = entry.get("structured_content")
    widget = structured.get("widget") if isinstance(structured, dict) else None
    if (not isinstance(widget, dict) or widget.get("version") != 1
            or not re.fullmatch(r"[a-f0-9]{32}", str(widget.get("id", "")))
            or type(widget.get("revision", 1)) is not int or widget.get("revision", 1) < 1
            or not isinstance(widget.get("title"), str) or not isinstance(widget.get("summary"), str)):
        return None
    return widget


# Return the text equivalent from a persisted result for export.
def widget_text(entry):
    widget = widget_payload(entry)
    if widget is None:
        return ""
    return "\n\n".join(part for part in (widget["title"], widget["summary"]) if part)


# Export or restore just the latest revision at the widget's first position.
def latest_widget_entries(entries):
    latest = {}
    for entry in entries:
        widget = widget_payload(entry)
        if widget is not None and (widget["id"] not in latest or
                                   widget.get("revision", 1) >= widget_payload(latest[widget["id"]]).get("revision", 1)):
            latest[widget["id"]] = entry
    return list(latest.values())
