# Copyright NEXTGGTECH. Elastic License 2.0.

import json

import pytest

from API import mcp
from Tools.generative_ui.server import (
    WIDGET_CALL_QUOTA,
    WIDGET_EDIT_QUOTA,
    WIDGET_IMAGE_QUOTA,
    WidgetTurn,
    widget_help,
)
from Tools.generative_ui.templates import TEMPLATES


pytestmark = pytest.mark.unit


# Replace the attachment placeholders used by model-facing examples with fixture IDs.
def _examples(value):
    if isinstance(value, dict):
        return {key: ("a" * 32 if key == "file_id" else _examples(item)) for key, item in value.items()}
    if isinstance(value, list):
        return [_examples(item) for item in value]
    return value


# Verify that the exact examples advertised to the model expand into accepted widget definitions.
@pytest.mark.parametrize("name", TEMPLATES)
def test_template_reference_examples_are_valid(name):
    example = widget_help({"topic": name}).split("\n", 1)[1]
    result = WidgetTurn().create(_examples(json.loads(example)))
    assert isinstance(result, dict), result
    assert result["widget"]["blocks"]


# Verify that validation and duplicates never use a slot and that mixed widgets have separate photo limits.
def test_photo_quota_is_independent_of_custom_creations_and_edits():
    turn = WidgetTurn()
    custom = {"title": "Simulator", "summary": "Simulator", "html": "<p>Example</p>"}
    for index in range(WIDGET_CALL_QUOTA):
        assert isinstance(turn.create({**custom, "title": f"Simulator {index}"}, custom=True), dict)
    assert "until the next user message" in turn.create(custom, custom=True)

    photo = {"summary": "Picture", "template": "gallery", "data": {"cards": [
        {"image": {"file_id": "a" * 32, "alt": "Lake"}},
        {"image": {"file_id": "b" * 32, "alt": "Shore"}},
    ]}}
    assert "Definition is valid" in turn.validate({"definition": photo})
    assert "No quota was used" in turn.create({**photo, "data": {"cards": [{}]}})
    first = turn.create(photo)
    assert "already displayed" in turn.create(photo)
    for index in range(1, WIDGET_IMAGE_QUOTA):
        assert isinstance(turn.create({**photo, "title": f"Gallery {index}"}), dict)
    assert "successful photo widget creations" in turn.create({**photo, "title": "Excess"})

    # One gallery uses a single creation, edits have their own limit, and a failed replacement is atomic.
    widget_id = first["widget"]["id"]
    assert "Unknown edit fields" in turn.edit({"widget_id": widget_id, "bogus": 1})
    for index in range(WIDGET_EDIT_QUOTA):
        result = turn.edit({"widget_id": widget_id, "title": f"Caption {index}"})
        assert result["widget"]["revision"] == index + 2
    assert "Widget edit quota exceeded" in turn.edit({"widget_id": widget_id, "title": "Extra"})


# Verify that a full block replacement compiles instead of reporting only the updated title.
def test_full_block_edit_replaces_placeholder_chart():
    turn = WidgetTurn()
    first = turn.create({"title": "Placeholder", "summary": "Curve", "blocks": [
        {"type": "plot", "x_min": 0, "x_max": 4, "series": [{"label": "test", "expression": "x"}]},
    ]})["widget"]
    actual = [
        {"type": "plot", "x_scale": "time", "periods": [
            {"id": "evening", "label": "Evening", "series": [{"label": "Measurement", "points": [
                ["2026-01-03T20:00:00Z", 18.5], ["2026-01-03T21:30:00Z", 20.4],
            ]}]},
        ], "markers": [{"x": 1767470400000, "y": 18.5}]},
        {"type": "table", "columns": ["Time", "Value"], "rows": [["20:00", 18.5], ["21:30", 20.4]]},
    ]
    rejected = turn.edit({"widget_id": first["id"], "title": "Invalid", "blocks": [{"type": "plot"}]})
    assert "No quota was used" in rejected
    revised = turn.edit({"widget_id": first["id"], "title": "Night sky", "blocks": json.dumps(actual)})["widget"]
    assert revised["id"] == first["id"]
    assert revised["revision"] == 2
    assert [block["type"] for block in revised["blocks"]] == ["plot", "table"]
    assert revised["blocks"][0]["periods"][0]["series"][0]["points"][1]["y"] == 20.4
    assert revised["blocks"][0]["markers"][0]["y"] == 18.5


# Verify that an image reference resolves only against results from the current reply.
def test_image_search_reference_retains_thumbnail_and_source():
    turn = WidgetTurn()
    turn.remember_images({"query": "night sky", "status": "done", "images": [{
        "id": "img1", "image_url": "https://example.test/night-original.jpg",
        "thumbnail_url": "https://example.test/night-small.jpg", "page_url": "https://example.test/night",
    }]})
    definition = {"summary": "Night sky", "template": "figure", "data": {
        "image": {"search_query": "night sky", "result_id": "img1", "alt": "Night sky"},
    }}
    photo = turn.create(definition)["widget"]["blocks"][0]["cards"][0]["image"]
    assert photo["thumbnail_url"].endswith("night-small.jpg")
    assert photo["page_url"].endswith("/night")
    assert photo["search_query"] == "night sky"
    assert "Image search result not found" in WidgetTurn().create(definition)


# Verify that the shared adapter captures photo references from an actual image tool result envelope.
def test_image_tool_populates_widget_turn_without_passing_it_to_other_tools():
    query = "telescope"
    turn = WidgetTurn()

    # Stand in for the web search worker without resolving any network requests.
    def search(_arguments, context):
        assert "widget_turn" not in context
        return {"model_context": "1 image found", "ui": {"kind": "image_search", "status": "done", "query": query,
                "images": [{"id": "img1", "image_url": "https://example.test/telescope.png"}]}}

    server = {"id": "web_search", "name": "Search", "server_file": __file__, "tool_handlers": {"image_search": search}}
    tool = {"id": "image_search", "name": "Image search", "alias": "web_search__image_search"}
    outcome = mcp.call_ollama_tool({tool["alias"]: {"server": server, "tool": tool}}, tool["alias"],
                                  {"query": query}, {"widget_turn": turn})
    assert outcome["_tool_result_structured"]["ui"]["kind"] == "image_search"
    definition = {"summary": "Telescope found", "template": "figure", "data": {
        "image": {"search_query": query, "result_id": "img1", "alt": "Telescope"},
    }}
    photo = turn.create(definition)["widget"]["blocks"][0]["cards"][0]["image"]
    assert photo["url"] == "https://example.test/telescope.png"


# Verify dependency sorting, conditional block references and cycle detection.
def test_computed_values_are_ordered_and_bound_inside_panels():
    data = {"summary": "Estimate", "controls": [
        {"type": "range", "id": "bounds", "label": "Window", "min": 0, "max": 8, "value": [1, 4]},
        {"type": "text", "id": "query", "label": "Filter"},
    ], "computed": [
        {"id": "total", "expression": "2 * duration if duration > 0 else 0"},
        {"id": "duration", "expression": "bounds[1] - bounds[0]"},
    ], "blocks": [{"type": "tabs", "tabs": [{"label": "Estimate", "blocks": [
        {"type": "metrics", "items": [{"label": "Energy", "expression": "total"}]},
        {"type": "table", "columns": ["Item"], "rows": [["Base"]], "filter_by": "query"},
    ]}]}]}
    turn = WidgetTurn()
    widget = turn.create(data)["widget"]
    assert [field["id"] for field in widget["computed"]] == ["duration", "total"]
    assert widget["blocks"][0]["bindings"] == ["query", "total"]
    cyclic = [{**data["computed"][0]}, {"id": "duration", "expression": "total + 1"}]
    assert "form a cycle" in turn.create({**data, "computed": cyclic})


# Verify that a template name nested by the model keeps its data, appended blocks and edit order.
def test_template_inside_data_with_additional_blocks_can_be_edited():
    turn = WidgetTurn()
    created = turn.create({
        "title": "Forecast",
        "data": {"template": "weather", "current": [{"label": "Temperature", "value": 16, "unit": "°C"}]},
        "blocks": [{"type": "editor", "placeholder": "Add a note", "copy": True, "draft": True}],
    })["widget"]
    assert created["summary"] == "Forecast"
    assert [block["type"] for block in created["blocks"]] == ["metrics", "editor"]
    assert created["blocks"][1]["text"] == ""
    assert created["blocks"][1]["placeholder"] == "Add a note"
    edited = turn.edit({"widget_id": created["id"], "block_edits": [
        {"op": "update", "index": 1, "block": {"title": "Observation"}},
    ]})["widget"]
    assert edited["blocks"][1]["title"] == "Observation"
    assert "template name" in turn.create({"title": "Conflict", "template": "market", "data": {"template": "weather"}})


# Verify that a misplaced candle type preserves OHLC data and a supplied timezone.
def test_candlestick_series_alias_preserves_prices_and_time_zone():
    turn = WidgetTurn()
    plot = {"type": "plot", "x_scale": "time", "time_zone": "Europe/Paris", "series": [
        {"type": "candlestick", "points": [{"x": "2026-01-03T09:30:00Z", "open": 50, "high": 54,
                                           "low": 48, "close": 52}]},
    ]}
    result = turn.create({"summary": "Prices", "blocks": [plot]})["widget"]["blocks"][0]
    assert result["kind"] == "candlestick"
    assert result["time_zone"] == "Europe/Paris"
    assert result["series"][0]["points"][0] == {
        "x": 1767432600000, "label": "", "open": 50, "high": 54, "low": 48, "y": 52,
    }
    assert "time_zone" in turn.create({"summary": "Prices", "blocks": [{**plot, "time_zone": "invalid"}]})


# Verify that measured charts distinguish an inferred domain from an explicit viewport.
def test_plot_keeps_explicit_x_bounds():
    plot = {"type": "plot", "kind": "bar", "series": [{"points": [[2, 5], [6, 8]]}]}
    turn = WidgetTurn()
    inferred = turn.create({"title": "Inferred", "blocks": [plot]})["widget"]["blocks"][0]
    fixed = turn.create({"title": "Fixed", "blocks": [{**plot, "x_min": 3, "x_max": 6}]})["widget"]["blocks"][0]
    assert inferred["x"] == [2, 6]
    assert not inferred.get("fixed_x")
    assert fixed["x"] == [3, 6]
    assert fixed["fixed_x"] is True


# Verify that marker-only plots keep their fixed axes without requiring a placeholder series.
def test_plot_accepts_markers_and_thresholds_without_series():
    plot = {"type": "plot", "kind": "scatter", "x_min": 0, "x_max": 10, "y_min": 0, "y_max": 10,
            "markers": [{"x": 2, "y": 3}], "thresholds": [{"value": 6, "axis": "x"}]}
    turn = WidgetTurn()
    result = turn.create({"title": "Tolerance", "blocks": [plot]})["widget"]["blocks"][0]
    assert result["series"] == []
    assert result["x"] == result["y"] == [0, 10]
    assert result["fixed_x"] is True
    assert (result["markers"][0]["x"], result["thresholds"][0]["value"]) == (2, 6)
    del plot["y_max"]
    assert "y maximum" in turn.create({"title": "Missing limit", "blocks": [plot]})


# Verify that the advertised shared selector keeps each period's data and rejects unmapped options.
def test_period_selector_validates_its_choices_and_keeps_period_details():
    definition = json.loads(widget_help({"topic": "plot"}).split("\n", 1)[1])
    turn = WidgetTurn()
    plot = turn.create(definition)["widget"]["blocks"][0]
    assert plot["period_control"] == "session"
    assert [period["stats"][0]["value"] for period in plot["periods"]] == [18, 10]
    assert plot["periods"][1]["table"]["rows"] == [[0, 7], [1, 10]]
    definition["controls"][0]["options"].append({"value": "overnight", "label": "Overnight"})
    assert "period_control session option 'overnight'" in turn.create(definition)


# Verify that an omitted column limit differs from an explicit one and that gallery settings are retained.
def test_grid_accepts_automatic_columns_and_explicit_layout():
    turn = WidgetTurn()
    grid = {"type": "grid", "layout": "inline", "image_layout": "original", "cards": [{"title": "Past context"}]}
    adaptive = turn.create({"title": "Adaptive", "blocks": [grid]})["widget"]["blocks"][0]
    fixed = turn.create({"title": "Two columns", "blocks": [{**grid, "grid_columns": 2}]})["widget"]["blocks"][0]
    assert "grid_columns" not in adaptive
    assert (adaptive["layout"], adaptive["image_layout"]) == ("inline", "original")
    assert fixed["grid_columns"] == 2
    assert "grid_columns" in turn.create({"title": "Invalid", "blocks": [{**grid, "grid_columns": 5}]})


# Verify that a scoreboard preserves period order, details and metadata when edited in place.
def test_scoreboard_periods_and_tabs_survive_metadata_edit():
    turn = WidgetTurn()
    teams = [{"name": "Northfield Falcons", "score": 4, "short_name": "Falcons"}, {"name": "Owls", "score": 3}]
    periods = [{"label": "First half", "scores": [2, 2]}, {"label": "Overtime", "scores": [2, 1]}]
    details = [{"label": "Statistics", "columns": ["Team", "Shots"], "rows": [["Falcons", 12]]}]
    data = {"teams": teams, "periods": periods, "tabs": details, "status": "Complete", "final": True}
    created = turn.create({"title": "Exhibition", "template": "scoreboard", "data": data})["widget"]
    scoreboard, = created["blocks"]
    assert scoreboard["periods"] == periods
    assert scoreboard["teams"][0]["short_name"] == "Falcons"
    assert scoreboard["tabs"][0]["rows"] == [["Falcons", 12]]
    assert scoreboard["final"] is True
    edited = turn.edit({"widget_id": created["id"], "data": {"venue": "North Field"}})["widget"]
    assert edited["id"] == created["id"]
    assert edited["blocks"][0] == {**scoreboard, "venue": "North Field"}
    broken = {**data, "periods": [{"label": "First half", "scores": [2]}]}
    assert "periods[0].scores" in turn.create({"title": "Invalid", "template": "scoreboard", "data": broken})


# Verify that custom image references keep the search preview and source in an accepted snapshot.
def test_custom_widget_resolves_declared_search_images():
    turn = WidgetTurn()
    turn.remember_images({"query": "night sky", "status": "done", "images": [{
        "id": "img1", "image_url": "https://example.test/night.jpg",
        "thumbnail_url": "https://example.test/preview.jpg", "page_url": "https://example.test/source",
    }]})
    asset = {"id": "photo", "search_query": "night sky", "result_id": "img1", "alt": "Stars"}
    definition = {"summary": "Sky", "html": '<img data-aslm-image="photo">', "images": [asset]}
    photo = turn.create(definition, custom=True)["widget"]["custom"]["images"][0]
    assert photo["id"] == "photo"
    assert photo["search_query"] == "night sky"
    assert photo["thumbnail_url"] == "https://example.test/preview.jpg"
    assert photo["page_url"] == "https://example.test/source"
    assert "images[1]" in turn.create({**definition, "images": [asset, asset]}, custom=True)


# Verify that the plot help names the plot block as the place for formula bounds and that validation
# rejects series-level bounds with the same guidance.
def test_formula_bounds_help_matches_validator_message():
    help_text = widget_help({"topic": "plot"})
    assert "set x_min and x_max on the plot block" in help_text
    turn = WidgetTurn()
    result = turn.validate({"definition": {"summary": "Curve", "blocks": [{
        "type": "plot",
        "series": [{"expression": "x", "x_min": 0, "x_max": 4}],
    }]}})
    assert "Set x_min and x_max on the plot block for formula series" in result
