# Copyright NEXTGGTECH. Elastic License 2.0.

import json


# Expand a reusable template into ordinary blocks before component validation.
def _block(kind, fields):
    return {"blocks": [{**fields, "type": kind}]}


# Use ordinary cards for galleries, captions and the illustrated list layout.
def _photo(kind, fields):
    cards = fields.get("cards", fields.get("images", fields.get("items")))
    if isinstance(cards, list):
        cards = [
            {"title": card.get("title", card.get("caption", "")), "text": card.get("text", ""),
             "image": card, **card} if isinstance(card, dict) and "image" not in card
            and any(key in card for key in ("url", "file_id", "result_id")) else card
            for card in cards
        ]
    return _block(kind, {**fields, "cards": cards})


# Place a single image and its caption in the same inline layout as a gallery.
def _figure(fields):
    return _block("grid", {"cards": [{**fields, "image": fields.get("image")}], "grid_columns": 1})


# Compose a compact record from the same fields as an illustrated list item.
def _profile(fields):
    return _block("media", {"cards": [fields]})


# Pair related states in one row and keep the transition label optional.
def _before_after(fields):
    return _block("comparison", {"layout": "paired", **fields})


# Use the existing comparison layout for two labeled lists.
def _pros_cons(fields):
    return _block("comparison", {
        **fields, "cards": fields.get("pros"), "after": fields.get("cons"), "layout": "side_by_side",
    })


# Define a calculator as inputs, named computations and the results they drive.
def _calculator(fields):
    blocks = fields.get("blocks", [])
    if not isinstance(blocks, list):
        raise ValueError("calculator.data.blocks must be an array")
    if "results" in fields:
        blocks = [{"type": "metrics", "items": fields["results"]}, *blocks]
    return {"controls": fields.get("controls"), "computed": fields.get("computed"), "blocks": blocks}


# Show the current quote and reuse the plot component for period data and statistics.
def _market(fields):
    plot = {key: value for key, value in fields.items() if key != "quote"}
    blocks = [{"type": "plot", "x_scale": "time", "fill": True, **plot}]
    if "quote" in fields:
        blocks.insert(0, {"type": "metrics", "items": fields["quote"], "style": "inline"})
    return {"blocks": blocks}


# Show current conditions alongside any forecast slices the model actually has.
def _weather(fields):
    blocks = []
    if "current" in fields:
        blocks.append({"type": "metrics", "items": fields["current"], "style": "inline"})
    if "forecast" in fields:
        blocks.append({"type": "tabs", "tabs": fields["forecast"]})
    return {"blocks": blocks}


# Use shared timeline lanes and an optional checklist for a local plan.
def _planner(fields):
    blocks = []
    if "lanes" in fields:
        blocks.append({**fields, "type": "timeline", "layout": "gantt"})
    if "items" in fields:
        blocks.append({"type": "checklist", "items": fields["items"]})
    return {"blocks": blocks}


# Infer the edges of a pipeline from the order of its nodes when only steps are supplied.
def _pipeline(fields):
    steps = fields.get("steps")
    if not isinstance(steps, list):
        return _block("flow", fields)
    if not 1 <= len(steps) <= 24:
        raise ValueError("pipeline.data.steps must contain 1 to 24 labels or nodes")
    nodes = []
    for index, step in enumerate(steps):
        node = {"label": step} if isinstance(step, str) else step
        if not isinstance(node, dict):
            raise ValueError(f"pipeline.data.steps[{index}] must be a label or node")
        nodes.append({"id": f"step{index + 1}", **node})
    edges = [{"source": left["id"], "target": right["id"]} for left, right in zip(nodes, nodes[1:])]
    return _block("flow", {**fields, "nodes": nodes, "edges": edges})


# Use normalized tree nodes and connect each child to its named parent.
def _tree(fields):
    nodes = fields.get("nodes")
    if not isinstance(nodes, list):
        return _block("flow", fields)
    edges = [{"source": node["parent"], "target": node.get("id")}
             for node in nodes if isinstance(node, dict) and node.get("parent")]
    return _block("flow", {**fields, "edges": fields.get("edges", edges)})


# Map evenly spaced amplitudes to a time or sample-index series.
def _waveform(fields):
    samples = fields.get("samples")
    if not isinstance(samples, list):
        raise ValueError("waveform.data.samples must be an array of amplitudes")
    interval = fields.get("interval", 1)
    if type(interval) not in (int, float) or not 0 < interval <= 1e9:
        raise ValueError("waveform.data.interval must be a positive number")
    series = [{"label": fields.get("label", "Signal"), "points": [[i * interval, y] for i, y in enumerate(samples)]}]
    return _block("plot", {**fields, "series": series, "kind": "waveform"})


# Define model-facing examples beside their expansion so the two stay in sync.
TEMPLATES = {
    "gallery": (lambda d: _photo("grid", d), {"cards": [{"image": {"file_id": "<attachment ID>", "alt": "Lake"},
                                                        "title": "North shore"}], "grid_columns": 2}),
    "image_grid": (lambda d: _photo("grid", d), {"cards": [{"title": "Refractor", "value": "80 mm",
                                                           "image": {"file_id": "<attachment ID>", "alt": "Telescope"}}]}),
    "figure": (_figure, {"image": {"file_id": "<attachment ID>", "alt": "Trail"}, "text": "The crest at dawn"}),
    "media": (lambda d: _photo("media", d), {"cards": [{"title": "Tripod", "text": "Keeps the view steady",
                                                      "image": {"file_id": "<attachment ID>", "alt": "Tripod"}}]}),
    "feature_list": (lambda d: _photo("media", d), {"cards": [{"title": "Memory", "value": "64 GB", "icon": "RAM"}]}),
    "carousel": (lambda d: _photo("carousel", d), {"cards": [
        {"image": {"file_id": "<first attachment ID>", "alt": "Dawn"}},
        {"image": {"file_id": "<second attachment ID>", "alt": "Dusk"}},
    ]}),
    "image_comparison": (lambda d: _block("image_comparison", d), {
        "before": {"file_id": "<first attachment ID>", "alt": "Before", "label": "Before"},
        "after": {"file_id": "<second attachment ID>", "alt": "After", "label": "After"},
        "mode": "slider",
    }),
    "stats": (lambda d: _block("metrics", d), {"items": [{"label": "FP16", "value": 256, "unit": "MB"}]}),
    "specifications": (lambda d: _photo("media", d), {"cards": [
        {"title": "Graphics card", "value": "12 GB GDDR7", "text": "672 GB/s bandwidth"},
    ]}),
    "profile": (_profile, {"title": "Optical tube", "value": "80 mm", "text": "Wide field"}),
    "comparison_matrix": (lambda d: _block("table", d), {"columns": ["Option", "Mass"], "rows": [["A", "1.2 kg"]]}),
    "before_after": (_before_after, {
        "before": [{"title": "Storage", "value": "500 g"}, {"title": "Bowl", "value": "0 g"}],
        "after": [{"title": "Storage", "value": "400 g"}, {"title": "Bowl", "value": "100 g"}],
        "transition": "Transfer 100 g", "highlight_changes": True, "show_delta": True,
    }),
    "state_transition": (_before_after, {"before": {"title": "Waiting"}, "after": {"title": "Running"}}),
    "pros_cons": (_pros_cons, {"pros": [{"title": "Quick setup"}], "cons": [{"title": "Narrow field"}]}),
    "ranking": (lambda d: _block("table", {**d, "rank": True}), {
        "columns": ["Team", "Points"], "rows": [["Falcons", 14], ["Owls", 11]],
    }),
    "progress": (lambda d: _block("bars", d), {"total": 12, "items": [{"label": "Complete", "value": 8}]}),
    "allocation": (lambda d: _block("stacked", d), {
        "unit": "GB", "total": 12, "items": [{"label": "Weights", "value": 4}, {"label": "Free", "value": 8}],
    }),
    "callout": (lambda d: _block("text", {"style": "surface", **d}), {"text": "Allow 20 minutes for setup."}),
    "weather": (_weather, {"current": [{"label": "Temperature", "value": 16, "unit": "°C"}],
                            "forecast": [{"label": "Tomorrow", "columns": ["Time", "Temperature"],
                                          "rows": [["08:00", "12 °C"], ["14:00", "18 °C"]]}]}),
    "market": (_market, {"y_unit": "USD", "periods": [{"label": "Morning", "series": [
        {"label": "Price", "points": [["2026-01-03T09:30:00Z", 50], ["2026-01-03T09:45:00Z", 51]]},
    ]}], "source": {"label": "Illustrative data", "as_of": "2026-01-03 UTC"}}),
    "candlestick": (lambda d: _block("plot", {"x_scale": "time", **d, "kind": "candlestick"}), {
        "series": [{"points": [
            {"x": "2026-01-03T09:30:00Z", "open": 50, "high": 54, "low": 48, "close": 52},
            {"x": "2026-01-03T09:35:00Z", "open": 52, "high": 53, "low": 49, "close": 50},
        ]}],
    }),
    "converter": (lambda d: _block("converter", d), {
        "units": [{"id": "c", "label": "Celsius (°C)", "factor": 1, "offset": 273.15},
                  {"id": "f", "label": "Fahrenheit (°F)", "factor": 5 / 9, "offset": 273.15 - 32 * 5 / 9},
                  {"id": "k", "label": "Kelvin (K)", "factor": 1}],
        "value": 20, "from": "c", "to": "f",
    }),
    "calculator": (_calculator, {"controls": [{"id": "hours", "label": "Hours", "min": 1, "max": 8, "value": 3}],
                                  "results": [{"label": "Energy", "expression": "40 * hours", "unit": "Wh"}]}),
    "scoreboard": (lambda d: _block("scoreboard", d), {
        "event": "Exhibition game", "status": "Final", "final": True, "venue": "North Field", "date": "2026-01-03",
        "teams": [{"name": "Northfield Falcons", "short_name": "Falcons", "score": 40, "record": "11-2"},
                  {"name": "Stonebridge Owls", "short_name": "Owls", "score": 37, "record": "7-6"}],
        "periods": [{"label": "Q1", "scores": [7, 3]}, {"label": "Q2", "scores": [6, 20]},
                    {"label": "Q3", "scores": [14, 7]}, {"label": "Q4", "scores": [13, 7]}],
        "tabs": [{"label": "Team stats", "columns": ["Team", "Turnovers"], "rows": [["Falcons", 1], ["Owls", 2]]}],
    }),
    "standings": (lambda d: _block("table", {**d, "rank": True}), {
        "columns": ["Team", "Won", "Lost"], "rows": [["Falcons", 6, 1], ["Owls", 5, 2]], "sortable": True,
    }),
    "schedule": (lambda d: _block("events", d), {"items": [{"time": "09:00", "title": "Setup", "detail": "Hall A"}]}),
    "calendar": (lambda d: _block("calendar", d), {"month": "2026-01", "items": [
        {"date": "2026-01-03", "title": "Practice", "detail": "North Field"},
    ]}),
    "checklist": (lambda d: _block("checklist", d), {"items": [{"id": "forecast", "label": "Check the forecast"}]}),
    "planner": (_planner, {"unit": "d", "lanes": [
        {"label": "Setup", "spans": [{"id": "setup", "start": 0, "end": 1, "label": "Prepare"}]},
        {"label": "Test", "spans": [{"id": "test", "start": 1, "end": 3, "label": "Run", "depends_on": ["setup"]}]},
    ], "items": [{"label": "Pack the equipment"}]}),
    "quiz": (lambda d: _block("quiz", d), {"items": [{"question": "Which unit measures energy?",
                                                     "options": ["W", "Wh"], "answer": 1,
                                                     "explanation": "Power times duration is energy."}]}),
    "flashcards": (lambda d: _block("flashcards", d), {"items": [{"front": "TTFT", "back": "Time to first token"}]}),
    "flowchart": (lambda d: _block("flow", d), {"nodes": [{"id": "start", "label": "Start"},
                                                          {"id": "test", "label": "Ready?", "kind": "decision"}],
                                               "edges": [{"source": "start", "target": "test"}]}),
    "architecture": (lambda d: _block("flow", d), {"nodes": [{"id": "ui", "label": "Chat", "group": "Client"},
                                                             {"id": "api", "label": "API", "group": "Module"}],
                                                   "edges": [{"source": "ui", "target": "api", "label": "Request"}]}),
    "pipeline": (_pipeline, {"steps": ["Audio", "Log-Mel", "Encoder", "Text"], "direction": "horizontal"}),
    "tree": (_tree, {"nodes": [{"id": "root", "label": "Modules"}, {"id": "chat", "label": "Chat", "parent": "root"}]}),
    "sequence": (lambda d: _block("sequence", d), {"actors": ["Client", "Server"], "messages": [
        {"from": "Client", "to": "Server", "label": "Request"},
        {"from": "Server", "to": "Client", "label": "Response", "reply": True},
    ]}),
    "timeline": (lambda d: _block("timeline", d), {"unit": "h", "lanes": [
        {"label": "Observation", "spans": [{"start": 1, "end": 4, "label": "Night sky"}]},
    ]}),
    "gantt": (lambda d: _block("timeline", {**d, "layout": "gantt"}), {"lanes": [
        {"label": "Setup", "spans": [{"id": "setup", "start": 0, "end": 1, "label": "Install"}]},
        {"label": "Test", "spans": [{"start": 1, "end": 3, "label": "Run", "depends_on": ["setup"]}]},
    ]}),
    "segments": (lambda d: _block("segments", d), {"lanes": [{"label": "Streaming", "cells": [
        {"label": "1–4", "tone": "gray", "detail": "History"}, {"label": "5–6", "tone": "teal", "detail": "Chunk"},
    ]}]}),
    "matrix": (lambda d: _block("matrix", d), {"columns": ["A", "B"], "lanes": [
        {"label": "Run 1", "cells": [{"label": "OK", "tone": "green"}, {"label": "Wait", "tone": "orange"}]},
    ]}),
    "waveform": (_waveform, {"samples": [0.2, -0.5, 0.9, -0.2, 0.1], "interval": 0.01, "x_unit": "s"}),
    "document": (lambda d: _block("editor", d), {"text": "", "placeholder": "Add a note", "draft": True}),
    "code": (lambda d: _block("editor", {"editable": False, "copy": True, **d}),
             {"language": "sql", "text": "SELECT 1;"}),
    "diff": (lambda d: _block("diff", d), {"before": "SELECT 1;", "after": "SELECT 2;", "language": "sql"}),
    "sections": (lambda d: _block("details", d), {"sections": [{"label": "Assumptions", "text": "No wind"}]}),
    "navigation": (lambda d: _block("actions", d), {"actions": [
        {"label": "Compare alternatives", "prompt": "Compare the alternatives by setup time."},
    ]}),
}


# Give the model focused block examples instead of attaching every field to every call.
_REFERENCES = {
    "plot": (
        "A plot supports line, area, scatter, step, bar, grouped_bar, stacked_bar, pie, donut, histogram, heatmap, "
        "radar, candlestick, range, sparkline, gauge and waveform. For numeric plots use series with points [x,y] "
        "or {x,y,label}; measured series may contain null y gaps. Use x_scale time (ISO date/time or Unix ms), "
        "category (string x labels), linear or log; y_scale is linear or log. Use x_label/y_label, x_unit/y_unit. "
        "Time charts display UTC by default. Set time_zone to an IANA zone or local, and use that zone in tables. "
        "Formula series put expression in each series item and set x_min and x_max on the plot block. "
        "Set both y_min/y_max to lock the scale, or scale shared "
        "to compare datasets. Parameter-driven curves retain their initial scale and expand when needed. "
        "Period entries use {id?,label,series,stats?,table?}. Use stats and table inside each period to keep them in "
        "sync with the chart. The plot provides the period switch by default. Set period_control on each affected plot "
        "to share one top-level control when several blocks depend on the same selection. Its options must match "
        "the period IDs, labels or zero-based indexes. "
        "Use cursor, zoom, range_select and legend booleans only when useful. Markers use x,y (numbers or expressions), "
        "optional label, x_control/y_control for editable numeric inputs. Thresholds use {value,label,axis?:'x'|'y'}. "
        "A line or scatter plot can display only markers and thresholds when both axes have explicit bounds. "
        "Set kind:'candlestick' on the plot with points {x,open,high,low,close}, or use the candlestick template. "
        "For range points use {x,low,high}. "
        "Heatmap points use {x,y,value}, radar uses categorical x, histogram series use samples. "
        "Pie/donut/gauge use items [{label,value,unit?}] and gauge may specify total. Shared period example:\n"
        '{"summary":"Energy by session","controls_position":"top","controls":['
        '{"id":"session","type":"segmented","label":"Session","options":[{"value":"am","label":"Morning"},'
        '{"value":"pm","label":"Evening"}]}],"blocks":[{"type":"plot","period_control":"session","y_unit":"Wh",'
        '"periods":[{"id":"am","label":"Morning","series":[{"points":[[0,12],[1,18]]}],'
        '"stats":[{"label":"Closing energy","value":18}],"table":{"columns":["Hour","Wh"],"rows":[[0,12],[1,18]]}},'
        '{"id":"pm","label":"Evening","series":[{"points":[[0,7],[1,10]]}],"stats":[{"label":"Closing energy","value":10}],'
        '"table":{"columns":["Hour","Wh"],"rows":[[0,7],[1,10]]}}]}]}'
    ),
    "controls": (
        "Controls sit at the top level and have id, label and type. Numeric slider/number/stepper use min/max/value, "
        "optional step/unit. Range and xy use the same bounds and a two-number value [a,b]. Toggle uses 0/1 or "
        "boolean. Select/segmented/radio use value plus options [{value,label}] with numbers or strings. "
        "Multiselect/checklist use the same options and an array value. Text/textarea/date/time/color accept "
        "text or value. Presets use options [{label,set:{control_id:value}}]. Controls can use when and "
        "enabled_when conditions, or error_when and error for an inline validation message. "
        "Use computed [{id,expression}] for shared calculations. Expressions use arithmetic, comparisons, "
        "Python syntax (a if test else b), and/or/not, min/max/round/clamp, abs/sqrt/sin/cos/log/floor/ceil, "
        "len/sum/lower/contains, quoted strings, and range/xy indexes like span[0]. "
        "Use when to show blocks, cards, tabs, series, nodes, edges or intervals. "
        "Bind inputs to results, filtering, state or data selection. Set controls_position to top or bottom "
        "when useful. Set reset only when returning several changed parameters to defaults is meaningful."
    ),
    "blocks": (
        "Compose up to 12 top-level components using blocks [{type,...}]. All may have optional "
        "id, title, note, unit, style (auto/inline/surface/panel), when, and source {label,url?,as_of?}. "
        "metrics/bars/stacked use items {label,value?|text?|expression?,unit?,tone?,tone_when?,decimals?}; "
        "Use layout:'stretch' on metrics when equal-width space helps compare the values. "
        "Grid and media use cards. Use topic grid for card layouts and before_after for paired comparisons. "
        "Use text or expression for prose. Text, card descriptions and panel notes support simple Markdown. "
        "Card lists and events can use filter_by (text control) and order_by (field name control). "
        "table uses columns and rows, with optional sortable, filter_by (text control) and order_by. "
        "tabs use tabs [{label,text?,columns?,rows?,blocks?}], optional select_by (zero-based numeric control); "
        "details use sections with the same content. editor uses text (can be empty), placeholder?, language?, "
        "editable?, copy?, draft?. draft inserts the current text into the composer. "
        "flow, timeline and plot have their own fields. Most template data can also be used inside a component "
        "{type:'template',template:'name',data:{...}} when it does not declare widget-wide controls."
    ),
    "grid": (
        "Use {type:'grid',cards:[{title?,text?,value?,icon?,image?,tone?}]}. Omit grid_columns to let the layout "
        "fit the card count and width. Set grid_columns from 1 to 4 to limit columns for a meaningful grouping. "
        "Layouts are auto, compact for small callouts, stretch for full-width groups, inline for text without "
        "backgrounds, and accent for tinted tiles. Use segments for ordered chunks of a stream or time window. "
        "In a paired comparison, keep before and after in the same item order. Set direction:'horizontal' for "
        "side-by-side pairs, highlight_changes:true for visible changes, and show_delta:true for numeric changes "
        "with matching units."
    ),
    "images": (
        "Use gallery, media, figure, carousel or image_comparison. An image has alt plus one of file_id, "
        "url or {search_query,result_id} from an image_search result in this reply. A URL may supply "
        "thumbnail_url and page_url. fit can be contain or cover; ratio can be original, square, wide or portrait. "
        "Cards may add title, value, text, icon or href. Galleries align photo heights by default. "
        "Set image_layout:'original' to use each photo's own ratio setting. "
        "Media accepts side left/right, with size small/medium/large. "
        "Supply real asset references. Use the same search query and ID returned by the tool."
    ),
    "custom": (
        "Use self-contained body HTML, optional CSS and JavaScript. Prefer separate css/javascript fields "
        "so subsequent source_edits can target them. Standard CSS variables: --preview-bg, --preview-surface, "
        "--preview-elevated, --preview-text, --preview-muted, --preview-border, --preview-accent, --preview-link, "
        "--preview-success, --preview-warning, --preview-danger, --preview-hover, --preview-selected "
        "and --preview-system-blue/green/indigo/orange/"
        "pink/purple/red/teal/yellow/mint. Also available: --preview-space, --preview-radius, --preview-font-size. "
        "Optional classes: aslm-grid, aslm-row, aslm-stack, aslm-card, aslm-panel, aslm-metric, aslm-button, "
        "aslm-field, aslm-select, aslm-slider, aslm-toggle, aslm-tabs, aslm-badge, aslm-table, aslm-progress, "
        "aslm-divider. Native controls already inherit the theme. Let labels in a metric wrap and the card grow. "
        'Example: <div class="aslm-grid"><div class="aslm-metric"><span class="aslm-metric-label">Covered orders</span>'
        '<output class="aslm-metric-value">64</output></div></div>. '
        "Use svg.aslm-diagram with a viewBox and .aslm-diagram-label on text to keep labels readable as the view resizes. "
        "Reserve room for labels in the viewBox and place long captions next to the diagram. Let sliders and selects "
        "wrap to the next row. Use --preview-text for captions on transparent backgrounds. Example: "
        '<svg class="aslm-diagram" viewBox="0 0 320 120"><text class="aslm-diagram-label" x="16" y="30">'
        "Workbench</text></svg>. "
        "For search or uploaded images, pass images [{id,alt,file_id or search_query+result_id}], then use "
        '<img data-aslm-image="id"> and optionally <a data-aslm-source="id">Source</a>. '
        "Use absolute HTTP(S) links for external sources. To copy an editor's current value, use "
        '<textarea id="note"></textarea><button type="button" data-aslm-copy="note">Copy</button>. '
        "Use data-aslm-draft for the same field to insert text into the chat composer. "
        "Register interactions with addEventListener in the javascript field and keep state local to the script. "
        "Use responsive sizing for layouts that reflow. Use canvas for a fixed-ratio surface. Keep controls in "
        "the natural document flow so their height is measured. The widget runs inline in an isolated frame."
    ),
    "edit": (
        "Use edit_widget with the returned ID. Patch blocks with block_edits [{op:'update',index:0,block:{title:...}}], "
        "or replace the full blocks array. Supply template data changes in data. Use source_edits for one exact "
        "match with {field:'html'|'css'|'javascript',find,replace}. Use the field that contains the original code."
    ),
}


# Materialize a named template with its section-level defaults.
def expand_template(name, fields):
    if not isinstance(name, str) or name not in TEMPLATES:
        raise ValueError("Unknown widget template. Use widget_help for the template catalog")
    if not isinstance(fields, dict):
        raise ValueError(f"{name}.data must be an object")
    expansion = TEMPLATES[name][0]({key: value for key, value in fields.items() if key != "source"})
    if fields.get("source") and isinstance(expansion["blocks"], list) and expansion["blocks"]:
        last = expansion["blocks"][-1]
        if isinstance(last, dict):
            expansion["blocks"][-1] = {**last, "source": last.get("source", fields["source"])}
    return expansion


# Return a compact catalog, a focused component guide, or an example for a named template.
def widget_reference(topic):
    if topic in TEMPLATES:
        example = {"template": topic, "summary": "Give the reader the key result", "data": TEMPLATES[topic][1]}
        intro = ("Replace the example's values and attachment placeholders with real data. "
                 "Visible title, style, note and source are optional.")
        if topic == "scoreboard":
            intro += (" Only two team names and scores are required. Teams may have an image using the usual image "
                      "fields. Period labels can be quarters, halves, sets or overtime. List their two scores in team "
                      "order and set final only when the game is over. Add tabs only for other available statistics. "
                      "Use a short event title since the renderer displays the score.")
        elif topic == "converter":
            intro += (" Use the same base unit for every entry: base = value * factor + offset. "
                      "The temperature example uses Kelvin as the base and converts 20 °C to 68 °F. "
                      "Editing the Fahrenheit value to 32 yields 0 °C.")
        return intro + "\n" + json.dumps(example, ensure_ascii=False)
    if topic in _REFERENCES:
        return _REFERENCES[topic]
    return (
        "Use render_widget with a short summary. Put the template name beside data, or supply blocks directly. "
        "Optional blocks after a template extend its layout. Call widget_help with a "
        "template name or one of plot, controls, blocks, grid, images, custom, edit. Templates: "
        + ", ".join(TEMPLATES)
    )
