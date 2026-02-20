"""Tests for SkillsLoader."""

from pathlib import Path

import pytest

from agenteval.core.skills import (
    SkillsLoader,
    _clean_skill_content,
)


@pytest.fixture
def skills_dir(tmp_path):
    """Create temporary skill files."""
    skill1 = tmp_path / "search_skill.md"
    skill1.write_text("# Search Skill\n\nUse search_products for browsing.")

    skill2 = tmp_path / "cart_skill.md"
    skill2.write_text("# Cart Skill\n\nUse add_to_cart for purchases.")

    return tmp_path


# ---------------------------------------------------------------------------
# _clean_skill_content tests
# ---------------------------------------------------------------------------


class TestCleanSkillContent:
    """Tests for the _clean_skill_content helper."""

    def test_strips_leading_title(self):
        content = "# My Skill\n\n## Section One\nSome text."
        result = _clean_skill_content(content)
        assert not result.startswith("# My Skill")
        assert "#### Section One" in result
        assert "Some text." in result

    def test_strips_title_without_blank_line_after(self):
        content = "# Title\n## Immediate Section\nText."
        result = _clean_skill_content(content)
        assert "# Title" not in result
        assert "#### Immediate Section" in result

    def test_no_title_line_preserved(self):
        """Content that starts with ## (not #) should NOT be stripped."""
        content = "## Already a subsection\nSome text."
        result = _clean_skill_content(content)
        assert "#### Already a subsection" in result
        assert "Some text." in result

    def test_heading_downshift(self):
        content = "# Title\n\n## H2\n### H3\n#### H4\n##### H5\n###### H6"
        result = _clean_skill_content(content)
        assert "#### H2" in result
        assert "##### H3" in result
        assert "###### H4" in result
        # H5 and H6 cap at 6
        assert "###### H5" in result
        assert "###### H6" in result

    def test_no_headings(self):
        content = "# Title\n\nJust plain text, no sub-headings."
        result = _clean_skill_content(content)
        assert result == "Just plain text, no sub-headings."

    def test_empty_content(self):
        result = _clean_skill_content("")
        assert result == ""

    def test_real_skill_structure(self):
        """Simulate a real skill file like product_search_skill.md."""
        content = (
            "# Product Search Skill\n"
            "\n"
            "## When to Use search_products\n"
            "Use search_products when browsing.\n"
            "\n"
            "## Parameter Extraction Rules\n"
            "\n"
            "### Brand Recognition\n"
            "Extract brand as a SEPARATE parameter.\n"
        )
        result = _clean_skill_content(content)
        # Title stripped
        assert "# Product Search Skill" not in result
        # ## → ####
        assert "#### When to Use search_products" in result
        assert "#### Parameter Extraction Rules" in result
        # ### → #####
        assert "##### Brand Recognition" in result
        assert "Extract brand as a SEPARATE parameter." in result


# ---------------------------------------------------------------------------
# SkillsLoader tests
# ---------------------------------------------------------------------------


class TestSkillsLoader:
    def test_load_skills(self, skills_dir):
        paths = [str(skills_dir / "search_skill.md"), str(skills_dir / "cart_skill.md")]
        skills = SkillsLoader.load_skills(paths)
        assert len(skills) == 2
        assert skills[0].name == "search_skill"
        assert "Search Skill" in skills[0].content

    def test_load_missing_file(self, skills_dir):
        paths = [str(skills_dir / "nonexistent.md")]
        skills = SkillsLoader.load_skills(paths)
        assert len(skills) == 0

    def test_build_system_prompt_no_skills(self):
        result = SkillsLoader.build_system_prompt("You are a helpful assistant.")
        assert result == "You are a helpful assistant."

    def test_build_system_prompt_with_skills(self, skills_dir):
        paths = [str(skills_dir / "search_skill.md")]
        result = SkillsLoader.build_system_prompt("Base prompt.", paths)
        assert "Base prompt." in result
        assert "## Skills" in result
        assert "### search_skill" in result
        # Title should be stripped, body preserved
        assert "# Search Skill" not in result
        assert "search_products" in result

    def test_build_system_prompt_heading_hierarchy(self, skills_dir):
        """Verify the heading hierarchy is clean after injection."""
        # Create a skill with internal headings
        skill_file = skills_dir / "complex_skill.md"
        skill_file.write_text(
            "# Complex Skill\n\n"
            "## Section A\nContent A.\n\n"
            "### Sub-section A1\nContent A1.\n"
        )
        result = SkillsLoader.build_system_prompt(
            "Base prompt.", [str(skill_file)]
        )
        assert "## Skills" in result
        assert "### complex_skill" in result
        assert "#### Section A" in result
        assert "##### Sub-section A1" in result
        assert "# Complex Skill" not in result

    def test_build_system_prompt_empty_list(self):
        result = SkillsLoader.build_system_prompt("Base prompt.", [])
        assert result == "Base prompt."
