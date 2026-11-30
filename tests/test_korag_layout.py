import pytest

pymupdf = pytest.importorskip("pymupdf")

from scripts.korag_layout import build_layout_profile, extract_layout


def test_running_headers_numbered_footers_and_columns():
    with pymupdf.open() as doc:
        for n in range(1, 5):
            page = doc.new_page(width=400, height=480)
            page.insert_text((40, 24), "Agency bulletin", fontsize=10)
            page.insert_text((190, 463), f"- {n + 20} -", fontsize=10)
            page.insert_text((20, 65), "(USD 2023)", fontsize=10)
            for col, x in (("Right", 218), ("Left", 25)):
                for y, label in ((110, "first"), (125, "second"), (140, "third")):
                    page.insert_text((x, y), f"{col} paragraph {label}", fontsize=10)
            page.insert_text((20, 300), f"Total 1,2{n}0.5", fontsize=10)
        result = extract_layout(doc[1], build_layout_profile(doc))
    assert [r["text"] for r in result["layout"]["separated"]] == ["Agency bulletin", "- 22 -"]
    assert result["layout"]["two_column_sections"] == 1
    assert result["text"].index("Left paragraph third") < result["text"].index("Right paragraph first")
    assert result["text"].index("Right paragraph third") < result["text"].index("Total")
    assert "1,220.5" in result["text"] and "(USD 2023)" in result["text"]


def test_only_inside_characters_replaced_and_no_duplication():
    with pymupdf.open() as doc:
        page = doc.new_page(width=300, height=180)
        page.insert_text((25, 42), "Header  1357  End", fontsize=10)
        page.insert_text((20, 78), "Footnote 2.4%", fontsize=10)
        box = page.search_for("1357")[0]
        result = extract_layout(page, set(), table_regions=[{"bbox": list(box), "text": "|1357|"}])
        text = result["text"]
        assert text.count("1357") == 1 and all(piece in text for piece in ("Header", "End", "|1357|", "2.4%"))
        assert text.index("Header") < text.index("|1357|") < text.index("End")
        assert result["layout"]["inserted_tables"] == 1
        invalid = extract_layout(page, set(), table_regions=[{"bbox": [5, 90, 10, 99], "text": "900"}])
        assert "unsafe_table_replacement" in invalid["flags"]
        assert "1357" in invalid["text"] and "900" not in invalid["text"]


def test_constant_numeric_table_cell_at_edge_is_not_a_folio():
    with pymupdf.open() as doc:
        for _ in range(4):
            page = doc.new_page(width=240, height=300)
            page.insert_text((20, 20), "320", fontsize=10)
        result = extract_layout(doc[0], build_layout_profile(doc))
    assert result["text"] == "320" and not result["layout"]["separated"]
