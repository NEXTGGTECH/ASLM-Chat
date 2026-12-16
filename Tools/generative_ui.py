# Copyright NEXTGGTECH. Elastic License 2.0.

import ast
import json
import re
from uuid import uuid4


# Tool contract

# Keep the internal server ID outside the namespace used by discovered MCP servers.
SERVER_ID = "aslm:generative_ui"
TOOL_NAME = "render_widget"
WIDGET_KIND = "generative_widget"
SNAPSHOT_PREFIX = "widget_snapshot_"
WIDGET_REJECTED = "Widget was not displayed."
WIDGET_CALL_QUOTA = 5
WIDGET_INSTRUCTIONS = (
    "Use render_widget for an explicit visual request, or when changing an assumption, comparing several quantities, "
    "or following a process is substantially easier with a visual. Answer routine questions and simple comparisons "
    "in text. One focused widget may be enough. Use more when each adds something useful, "
    f"up to {WIDGET_CALL_QUOTA} per user message. A static diagram or chart is useful when the data is fixed. "
    "For an interactive request or a what-if question, choose the few inputs the reader would naturally change. "
    "Give each a slider and use its ID in the expressions for the affected results. "
    "Show at least one result that changes, such as a headline metric, a curve, a marker or comparison bars. "
    "Use a separate block for each kind of result: put a calculated total in a metrics block's items "
    "and a growth curve in a plot block's series. "
    "Example: a savings calculator can use principal, rate and years as sliders. Its total uses all three; "
    "its growth curve uses x for the year, and a marker at years shows the selected total. "
    "Let the plot choose its vertical scale when slider changes can put the curve outside fixed bounds. "
    "A decorative slider or a duplicate of the prose adds no value. Use short labels and real values in the summary, "
    "with units and assumptions where they matter. After success, explain the takeaway without repeating the widget. "
    "If the arguments are rejected, correct the reported problem once or finish in ordinary text. "
    "When the widget limit is reached, finish in text. Only describe a widget that displayed."
)
MAX_SPEC_BYTES = 16_384
TONES = ("blue", "teal", "green", "orange", "purple", "pink", "gray")
OPERATORS = {
    ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.Pow: "**",
    ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=", ast.Eq: "==", ast.NotEq: "!=",
}
FUNCTIONS = {"abs", "sqrt", "sin", "cos", "log"}


# Describe a row of properties in terms supported by the tool adapters.
def _object(required=(), **properties):
    return {"type": "object", "properties": properties, "required": list(required), "additionalProperties": False}


# Describe an array without relying on engine-specific schema extensions.
def _array(items):
    return {"type": "array", "items": items}


_TEXT = {"type": "string"}
_NUMBER = {"type": "number"}
_BOOL = {"type": "boolean"}
_TONE = {"type": "string", "enum": list(TONES)}
_EXPRESSION = {
    "type": "string",
    "description": "Use control IDs, numbers, arithmetic (+ - * / **), comparisons, abs/sqrt/sin/cos/log, "
    "and Python-style ternaries (1 if a > 0 else 0). Use x only in plot series.",
}
WIDGET_PARAMETERS = _object(
    ("title", "summary", "blocks"),
    title=_TEXT,
    summary={"type": "string", "description": "Plain-text takeaway with key values, in the answer's language"},
    controls=_array(_object(("id", "label", "min", "max", "value"), id=_TEXT, label=_TEXT,
                            min=_NUMBER, max=_NUMBER, value=_NUMBER, step=_NUMBER)),
    blocks=_array(_object(
        ("type",),
        type={"type": "string", "enum": ["metrics", "bars", "stacked", "flow", "timeline", "plot"],
              "description": "Supply items for metrics/bars/stacked, nodes and edges for flow, "
              "x_min/x_max and lanes for timeline, or x_min/x_max and series for plot."},
        title=_TEXT,
        note=_TEXT,
        unit=_TEXT,
        total=_NUMBER,
        items={**_array(_object(
            ("label",), label=_TEXT, value=_NUMBER, text=_TEXT, expression=_EXPRESSION,
            secondary_expression=_EXPRESSION, unit=_TEXT, tone=_TONE, decimals={"type": "integer"},
            labels=_array(_object(("value", "label"), value=_NUMBER, label=_TEXT)),
        )), "description": "For adjustable metrics or bars use expression, with slider IDs, instead of a fixed value."},
        nodes=_array(_object(("id", "label"), id=_TEXT, label=_TEXT, detail=_TEXT, tone=_TONE)),
        edges=_array(_object(("source", "target"), source=_TEXT, target=_TEXT, feedback=_BOOL)),
        lanes=_array(_object(("spans",), label=_TEXT, spans=_array(
            _object(("start", "end", "label"), start=_NUMBER, end=_NUMBER, label=_TEXT, tone=_TONE),
        ))),
        x_min=_NUMBER, x_max=_NUMBER,
        y_min={**_NUMBER, "description": "Optional fixed lower bound. Omit both y bounds for automatic scaling."},
        y_max={**_NUMBER, "description": "Optional fixed upper bound. Omit both y bounds for automatic scaling."},
        series={**_array(_object(("label", "expression"), label=_TEXT, expression=_EXPRESSION, tone=_TONE)),
                "description": "Required for plot. Each curve has a label and an expression using x and any sliders."},
        markers=_array(_object(("x", "y"), x=_EXPRESSION, y=_EXPRESSION, tone=_TONE)),
    )),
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


# Bound the amount of data handled by each renderer.
def _records(value, label, limit, *, optional=False):
    if optional and (value is None or value == []):
        return []
    if not isinstance(value, list) or not 1 <= len(value) <= limit or any(not isinstance(row, dict) for row in value):
        raise ValueError(f"{label} must contain 1 to {limit} objects")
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
    source = _text(value, "Expression", 200)
    try:
        tree = ast.parse(source, mode="eval")
    except SyntaxError as exc:
        raise ValueError("Invalid arithmetic expression") from exc
    if sum(1 for _ in ast.walk(tree)) > 72:
        raise ValueError("Arithmetic expression is too complex")

    # Treat variable references, operations and conditions as data rather than source strings.
    def compile_node(node):
        if isinstance(node, ast.Constant):
            return _number(node.value, "Arithmetic constant")
        if isinstance(node, ast.Name) and node.id in names:
            return node.id
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            child = compile_node(node.operand)
            return child if isinstance(node.op, ast.UAdd) else ["-", 0, child]
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            return [OPERATORS[type(node.op)], compile_node(node.left), compile_node(node.right)]
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in OPERATORS:
            return [OPERATORS[type(node.ops[0])], compile_node(node.left), compile_node(node.comparators[0])]
        if isinstance(node, ast.IfExp):
            return ["if", compile_node(node.test), compile_node(node.body), compile_node(node.orelse)]
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in FUNCTIONS and len(node.args) == 1 and not node.keywords):
            return [node.func.id, compile_node(node.args[0])]
        raise ValueError("Unsupported expression or unknown control ID")

    return compile_node(tree.body)


# Normalize a set of independent sliders and their starting values.
def _controls(value):
    controls = []
    seen = {"x"}
    for row in _records(value, "Controls", 6, optional=True):
        key = _identifier(row.get("id"))
        if key in seen:
            raise ValueError("Control IDs must be unique and cannot use x")
        seen.add(key)
        lower = _number(row.get("min"), "Control minimum")
        upper = _number(row.get("max"), "Control maximum")
        default = _number(row.get("value"), "Control value")
        step = _number(row.get("step", (upper - lower) / 100), "Control step")
        if lower >= upper or not lower <= default <= upper or not 0 < step <= upper - lower:
            raise ValueError("Control range, value or step is invalid")
        controls.append({"id": key, "label": _text(row.get("label"), "Control label"),
                         "min": lower, "max": upper, "value": default, "step": step})
    return controls


# Read a finite, increasing axis from a chart block.
def _axis(row, name):
    lower = _number(row.get(f"{name}_min"), f"{name} minimum")
    upper = _number(row.get(f"{name}_max"), f"{name} maximum")
    if lower >= upper:
        raise ValueError(f"{name} minimum must be below its maximum")
    return [lower, upper]


# Normalize numeric and text metrics and the quantities used in bar charts.
def _items(row, names):
    items = []
    for item in _records(row.get("items"), "Items", 16):
        normalized = {"label": _text(item.get("label"), "Item label"), "tone": _tone(item),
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
def _flow(row):
    nodes = {}
    for node in _records(row.get("nodes"), "Flow nodes", 24):
        key = _identifier(node.get("id"))
        if key in nodes:
            raise ValueError("Flow node IDs must be unique")
        nodes[key] = {"id": key, "label": _text(node.get("label"), "Node label"), "tone": _tone(node),
                      "detail": _text(node.get("detail"), "Node detail", optional=True), "level": 0}

    # Count incoming edges so joins are positioned after all of their predecessors.
    edges = []
    children = {key: [] for key in nodes}
    pending = dict.fromkeys(nodes, 0)
    for edge in _records(row.get("edges"), "Flow edges", 40, optional=True):
        source, target = _identifier(edge.get("source")), _identifier(edge.get("target"))
        if source not in nodes or target not in nodes or source == target:
            raise ValueError("Flow edges must connect two different nodes in the diagram")
        feedback = edge.get("feedback") is True
        edges.append({"source": source, "target": target, "feedback": feedback})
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
    return {"nodes": list(nodes.values()), "edges": edges}


# Normalize a shared timeline axis and the intervals on its lanes.
def _timeline(row):
    lower, upper = _axis(row, "x")
    lanes = []
    for lane in _records(row.get("lanes"), "Timeline lanes", 8):
        spans = []
        for span in _records(lane.get("spans"), "Timeline spans", 24):
            start = _number(span.get("start"), "Interval start")
            end = _number(span.get("end"), "Interval end")
            if not lower <= start < end <= upper:
                raise ValueError("Timeline intervals must be inside the axis")
            spans.append({"start": start, "end": end, "tone": _tone(span),
                          "label": _text(span.get("label"), "Interval label")})
        spans.sort(key=lambda span: span["start"])
        if any(left["end"] > right["start"] for left, right in zip(spans, spans[1:])):
            raise ValueError("Use separate lanes for overlapping timeline intervals")
        lanes.append({"label": _text(lane.get("label"), "Lane label", optional=True), "spans": spans})
    return {"x": [lower, upper], "lanes": lanes}


# Compile graph series and markers with their respective variable scopes.
def _plot(row, names):
    series = [
        {"label": _text(item.get("label"), "Series label"), "tone": _tone(item),
         "expression": _expression(item.get("expression"), names | {"x"})}
        for item in _records(row.get("series"), "Plot series", 4)
    ]
    markers = [
        {"x": _expression(item.get("x"), names), "y": _expression(item.get("y"), names), "tone": _tone(item)}
        for item in _records(row.get("markers"), "Plot markers", 6, optional=True)
    ]
    return {"x": _axis(row, "x"), "y": _axis(row, "y") if "y_min" in row or "y_max" in row else None,
            "series": series, "markers": markers}


# Normalize one component and discard fields its renderer does not use.
def _block(row, names):
    kind = row.get("type")
    block = {"type": kind, "title": _text(row.get("title"), "Block title", optional=True),
             "note": _text(row.get("note"), "Block note", 260, optional=True),
             "unit": _text(row.get("unit"), "Block unit", 18, optional=True)}
    if kind in ("metrics", "bars", "stacked"):
        block["items"] = _items(row, names)
        if kind in ("bars", "stacked") and "total" in row:
            block["total"] = _number(row["total"], "Bar total")
            if block["total"] <= 0:
                raise ValueError("Bar total must be positive")
    elif kind == "flow":
        block.update(_flow(row))
    elif kind == "timeline":
        block.update(_timeline(row))
    elif kind == "plot":
        if "items" in row or "metrics" in row:
            raise ValueError('Put calculated metrics in their own {"type":"metrics","items":[...]} block beside the plot')
        block.update(_plot(row, names))
    else:
        raise ValueError("Unknown widget block type")
    return block


# Tool results

# Reject malformed or oversized arguments before they enter the provider and database transcripts.
def prepare_widget(arguments):
    try:
        if set(arguments) == {"value"} and isinstance(arguments["value"], str):
            arguments = json.loads(arguments["value"])
        if not isinstance(arguments, dict):
            raise ValueError("Send one JSON object with title, summary and blocks")
        encoded = json.dumps(arguments, ensure_ascii=False, allow_nan=False).encode("utf-8")
        if len(encoded) > MAX_SPEC_BYTES:
            raise ValueError("Send fewer components or shorten their labels")
    except (TypeError, ValueError, RecursionError) as exc:
        return {"ok": False, "error_result": f"{WIDGET_REJECTED} Invalid arguments: {exc}. Finish in text or retry once."}
    return {"ok": True, "arguments": arguments}


# Collect references from compiled arithmetic. Display labels and notes are never variable references.
def _control_references(blocks):
    # Read only operands, since the first element in a compiled operation is its operator name.
    def references(expression):
        if isinstance(expression, str):
            yield expression
        elif isinstance(expression, list):
            for operand in expression[1:]:
                yield from references(operand)

    return {
        name
        for block in blocks
        for rows, keys in (("items", ("expression", "secondary_expression")), ("series", ("expression",)),
                           ("markers", ("x", "y")))
        for row in block.get(rows, [])
        for key in keys
        for name in references(row.get(key))
    }


# Validate a model's widget and return a durable presentation plus its plain-text equivalent.
def render_widget(arguments):
    try:
        title = _text(arguments.get("title"), "Widget title")
        summary = _text(arguments.get("summary"), "Widget summary", 400)
        controls = _controls(arguments.get("controls"))
        names = {control["id"] for control in controls}
        blocks = [_block(block, names) for block in _records(arguments.get("blocks"), "Blocks", 8)]
        if unused := sorted(names - _control_references(blocks)):
            raise ValueError(f"Bind sliders {', '.join(unused)} to a result through expressions or omit them")
    except (TypeError, ValueError, RecursionError) as exc:
        return f"{WIDGET_REJECTED} {exc}. Correct the call once or give the information as text."

    ui = {"kind": WIDGET_KIND, "status": "done"}
    widget = {"version": 1, "id": uuid4().hex, "title": title, "summary": summary, "controls": controls, "blocks": blocks}
    return {
        "model_context": f"Widget displayed: {title}. {summary} Continue with the takeaway in text.",
        "ui": ui,
        "widget": widget,
    }


# Bind the presentation handler directly into the shared function-call loop.
WIDGET_SERVER = {
    "id": SERVER_ID,
    "name": "Generative UI",
    "server_file": __file__,
    "server_callable": None,
    "tool_handlers": {TOOL_NAME: render_widget},
    "tool_preparers": {TOOL_NAME: prepare_widget},
    "tools": [{
        "id": TOOL_NAME,
        "alias": TOOL_NAME,
        "name": "Render widget",
        "prepares_arguments": True,
        "optional_for_answers": True,
        "description": "Render a focused inline visual where it adds value. Use controls only when the reader can "
        "explore an outcome. Bind every slider ID in a plot series, marker, metric or bar expression. Put controls "
        "at the top level and component data inside blocks. For metrics, secondary_expression forms a coordinate "
        "pair and labels can map numbers to text. A plot with a separate computed metric: "
        '{"title":"Parabola","summary":"Change the curvature with a",'
        '"controls":[{"id":"a","label":"Coefficient a","min":-3,"max":3,"value":1}],'
        '"blocks":[{"type":"plot","x_min":-4,"x_max":4,"series":[{"label":"y = ax²","expression":"a*x**2"}]},'
        '{"type":"metrics","items":[{"label":"Value at x = 2","expression":"4*a"}]}]}. '
        "Use the answer's language for every label and summary. Continue the answer with any necessary explanation.",
        "parameters": WIDGET_PARAMETERS,
    }],
}


# Return the text equivalent from a persisted result for export.
def widget_text(entry):
    if not isinstance(entry, dict) or entry.get("server_id") != SERVER_ID:
        return ""
    structured = entry.get("structured_content")
    widget = structured.get("widget") if isinstance(structured, dict) else None
    if (not isinstance(widget, dict) or widget.get("version") != 1
            or not re.fullmatch(r"[a-f0-9]{32}", str(widget.get("id", "")))
            or not isinstance(widget.get("title"), str) or not isinstance(widget.get("summary"), str)):
        return ""
    return f"{widget['title']}\n\n{widget['summary']}"
