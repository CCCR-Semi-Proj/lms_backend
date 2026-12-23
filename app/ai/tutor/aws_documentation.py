"""Read course-scoped AWS documentation through the official MCP server."""

import asyncio
import json
import logging
import os
import re
import sys
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.shared.exceptions import MCPError
from mcp.types import CallToolResult, TextContent

from app.ai.tutor.ports import Chunk, make_chunk_id
from app.safety.harness.context import Feature
from app.safety.harness.hooks import ToolPolicy
from app.safety.harness.input_checks import mask_pii
from app.safety.harness.output_checks import mask_secrets

AWS_DOCUMENTATION_POLICY = ToolPolicy(
    "aws_documentation",
    features={Feature.TUTOR},
    allowed_args={"course_id", "unit_ids"},
    course_arg="course_id",
    unit_arg="unit_ids",
    allowed_in_exam=True,
)
_HOST = "https://docs.aws.amazon.com"
_PAGE_PATH = re.compile(r"/(?:[A-Za-z0-9_-]+/){2,}[A-Za-z0-9_.-]+\.(?:html|md)")
_TERM = re.compile(r"[A-Za-z0-9][A-Za-z0-9 -]{0,59}")
_TIMEOUT = 12
_MAX_TOPICS = 2
_SEARCH_LIMIT = 8
_READ_CHARS = 2400
_LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Topic:
    unit_id: str
    term: str
    path: str

    def permits(self, url: str) -> bool:
        path = url.removeprefix(_HOST)
        guide = self.path.rsplit("/", 1)[0] + "/"
        return url.startswith(_HOST) and bool(_PAGE_PATH.fullmatch(path)) and path.startswith(guide)


def load_aws_documentation() -> "AwsDocumentation | None":
    filename = os.environ.get("LMS_AWS_DOCS_SCOPE_FILE", "").strip()
    source = "LMS_AWS_DOCS_SCOPE_FILE" if filename else "LMS_AWS_DOCS_SCOPE"
    if filename:
        try:
            raw = Path(filename).read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError, ValueError):
            raise ValueError("LMS_AWS_DOCS_SCOPE_FILE must point to a readable UTF-8 JSON file") from None
    else:
        raw = os.environ.get("LMS_AWS_DOCS_SCOPE", "").strip()
        if not raw:
            return None
    try:
        scope = json.loads(raw)
        if not isinstance(scope, dict):
            raise ValueError
        courses: dict[str, list[Topic]] = {}
        for course_id, units in scope.items():
            if not course_id.strip() or not isinstance(units, dict):
                raise ValueError
            topics = courses.setdefault(course_id, [])
            for unit_id, entries in units.items():
                if not unit_id.strip() or not isinstance(entries, dict):
                    raise ValueError
                for term, path in entries.items():
                    if not _TERM.fullmatch(term) or not isinstance(path, str) or not _PAGE_PATH.fullmatch(path):
                        raise ValueError
                    topics.append(Topic(unit_id, term, path))
    except ValueError:
        raise ValueError(f"{source} must map course IDs to unit IDs to AWS topics and document paths") from None
    return AwsDocumentation(courses)


class AwsDocumentation:
    def __init__(self, courses: dict[str, list[Topic]]) -> None:
        self._courses = courses

    def topics_for(self, question: str, course_id: str, unit_ids: list[str]) -> list[Topic]:
        matches: dict[str, Topic] = {}
        for topic in self._courses.get(course_id, ()):
            if topic.unit_id in unit_ids and re.search(
                rf"(?<![A-Za-z0-9]){re.escape(topic.term)}(?![A-Za-z0-9])", question, re.IGNORECASE,
            ):
                matches.setdefault(topic.path, topic)
        return list(matches.values())[:_MAX_TOPICS]

    def search(self, topics: list[Topic], names: tuple[str, ...]) -> list[Chunk]:
        chunks: list[Chunk] = []
        try:
            asyncio.run(self._retrieve(topics, names, chunks))
        except (MCPError, OSError, TimeoutError, ExceptionGroup) as exc:
            _LOG.warning("AWS documentation MCP unavailable: %s", type(exc).__name__)
        return chunks

    async def _retrieve(self, topics: list[Topic], names: tuple[str, ...], chunks: list[Chunk]) -> None:
        server = StdioServerParameters(
            command=sys.executable,
            args=["-m", "awslabs.aws_documentation_mcp_server.server"],
            env={"AWS_DOCUMENTATION_PARTITION": "aws", "FASTMCP_LOG_LEVEL": "ERROR"},
        )
        async with asyncio.timeout(_TIMEOUT):
            async with stdio_client(server) as (reader, writer):
                async with ClientSession(reader, writer) as session:
                    await session.initialize()
                    for topic in topics:
                        chunk = await self._read_topic(session, topic, names)
                        if chunk is not None and all(c["chunk_id"] != chunk["chunk_id"] for c in chunks):
                            chunks.append(chunk)

    async def _read_topic(self, session: ClientSession, topic: Topic, names: tuple[str, ...]) -> Chunk | None:
        # The query consists only of configured course terms. Learner text and context stay in LMS.
        try:
            search = await session.call_tool(
                "search_documentation",
                {"search_phrase": f"What is Amazon {topic.term}?", "limit": _SEARCH_LIMIT},
                read_timeout_seconds=3,
            )
        except MCPError:
            search = None
        url, title = _pick_page(search, topic)
        try:
            page = await session.call_tool(
                "read_documentation", {"url": url, "max_length": _READ_CHARS}, read_timeout_seconds=4,
            )
        except MCPError:
            return None
        if page.is_error:
            return None
        body = "\n".join(item.text for item in page.content if isinstance(item, TextContent))
        if body.startswith("<e>"):
            _, _, body = body.partition("</e>\n\n")
        header, _, excerpt = body.partition("\n\n")
        if not header.startswith("AWS Documentation from ") or not excerpt.strip() or excerpt.lstrip().startswith("<e>"):
            return None
        served_url = header.removeprefix("AWS Documentation from ").removesuffix(":")
        if not topic.permits(served_url):
            return None
        # Search result titles can describe a different page; the returned page's H1 is authoritative.
        heading = re.search(r"(?m)^#[ \t]+([^\r\n]+)", excerpt)
        if heading and heading.group(1).strip():
            title = heading.group(1).strip()[:200]
        doc_id = "aws-doc-" + sha256(served_url.encode()).hexdigest()[:20]
        return Chunk(
            chunk_id=make_chunk_id(doc_id, 1, 0), doc_id=doc_id, doc_version=1, chunk_no=0,
            unit_id=topic.unit_id, source_url=served_url, title=mask_secrets(mask_pii(title, names).text)[0],
            text=mask_secrets(mask_pii(excerpt[:_READ_CHARS], names).text)[0], score=0.0,
        )


def _pick_page(search: CallToolResult | None, topic: Topic) -> tuple[str, str]:
    if isinstance(search, CallToolResult) and not search.is_error and search.structured_content:
        results = search.structured_content.get("search_results")
        if isinstance(results, list):
            for entry in results[:_SEARCH_LIMIT]:
                if not isinstance(entry, dict):
                    continue
                url, title = entry.get("url"), entry.get("title")
                if isinstance(url, str) and topic.permits(url) and isinstance(title, str) and title.strip():
                    return url, title.strip()[:200]
    return _HOST + topic.path, f"AWS {topic.term}"
