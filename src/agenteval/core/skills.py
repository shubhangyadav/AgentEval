"""Load skill documents and inject them into system prompts.

Skills are markdown files that provide domain-specific instructions for
the agent.  They are appended under a ``## Skills`` section in the system
prompt with headings down-shifted by 2 levels so they nest cleanly.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import List, Optional

from agenteval.core.models import Skill

logger = logging.getLogger(__name__)

# Matches markdown heading lines: # Heading, ## Heading, etc.
_HEADING_RE = re.compile(r"^(#{1,6})\s+", re.MULTILINE)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _clean_skill_content(content: str) -> str:
    """Prepare raw skill markdown for embedding inside a system prompt.

    1. Strip the leading ``# Title`` line (redundant with the wrapper header).
    2. Down-shift all remaining headings by 2 levels so they nest cleanly
       under the ``### skill_name`` wrapper (e.g. ``## Foo`` → ``#### Foo``).
    3. Cap headings at H6 (######) — markdown doesn't support deeper levels.
    """
    lines = content.split("\n")

    # --- Strip leading title --------------------------------------------------
    # Find the first non-blank line; if it's a single ``#`` heading, remove it.
    start = 0
    for i, line in enumerate(lines):
        if line.strip():
            if line.lstrip().startswith("# ") and not line.lstrip().startswith("## "):
                start = i + 1
                # Also skip the blank line right after the title, if any
                if start < len(lines) and lines[start].strip() == "":
                    start += 1
            break

    body = "\n".join(lines[start:]).strip()

    # --- Down-shift headings by 2 levels --------------------------------------
    def _shift(match: re.Match) -> str:
        hashes = match.group(1)
        new_level = min(len(hashes) + 2, 6)
        return "#" * new_level + " "

    body = _HEADING_RE.sub(_shift, body)
    return body


# ---------------------------------------------------------------------------
# SkillsLoader
# ---------------------------------------------------------------------------


class SkillsLoader:
    """Loads .md skill files and builds system prompts."""

    @staticmethod
    def load_skills(skill_paths: List[str]) -> List[Skill]:
        """Load skill files from the given paths.

        Args:
            skill_paths: List of paths to .md or .txt skill files.

        Returns:
            List of Skill objects with name, content, and source path.
        """
        skills: List[Skill] = []
        for path_str in skill_paths:
            path = Path(path_str)
            if not path.exists():
                logger.warning("Skill file not found: %s", path)
                continue
            content = path.read_text(encoding="utf-8").strip()
            skills.append(
                Skill(
                    name=path.stem,
                    content=content,
                    source_path=str(path),
                )
            )
            logger.info("Loaded skill: %s (%d chars)", path.stem, len(content))
        return skills

    # ------------------------------------------------------------------
    # Build system prompt from base + skills
    # ------------------------------------------------------------------

    @staticmethod
    def build_system_prompt(
        base_prompt: str,
        skill_paths: Optional[List[str]] = None,
    ) -> str:
        """Build a complete system prompt by appending skill documents.

        The skill content is cleaned before injection:
        - The leading ``# Title`` line is stripped (the wrapper header replaces it).
        - Internal headings are down-shifted by 2 levels so the hierarchy is::

            ## Skills
            ### product_search_skill
            #### When to Use search_products   (was ## in the .md file)
            ##### Brand Recognition            (was ### in the .md file)

        Args:
            base_prompt: The base system prompt text.
            skill_paths: Optional list of paths to skill .md files.

        Returns:
            Full system prompt with skills appended under a ``## Skills`` section.
        """
        if not skill_paths:
            return base_prompt

        skills = SkillsLoader.load_skills(skill_paths)
        if not skills:
            return base_prompt

        sections = [base_prompt.rstrip(), "", "## Skills", ""]
        for skill in skills:
            clean = _clean_skill_content(skill.content)
            sections.append(f"### {skill.name}")
            sections.append("")
            sections.append(clean)
            sections.append("")

        return "\n".join(sections)
