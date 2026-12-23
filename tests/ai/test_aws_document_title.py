import asyncio
from unittest.mock import AsyncMock

import pytest
from mcp.types import CallToolResult, TextContent

from app.ai.tutor.aws_documentation import AwsDocumentation, Topic


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("\n\n# What is Amazon VPC?\n\nVPC documentation.", "What is Amazon VPC?"),
        ("\n\nDocument text without a heading.", "internet gateway"),
    ],
)
def test_document_title_prefers_page_heading_over_search_result(body, expected):
    url = "https://docs.aws.amazon.com/vpc/latest/userguide/what-is-amazon-vpc.html"
    topic = Topic("unit-1", "VPC", "/vpc/latest/userguide/what-is-amazon-vpc.html")
    session = type("Session", (), {})()
    session.call_tool = AsyncMock(side_effect=[
        CallToolResult(content=[], structured_content={"search_results": [{"url": url, "title": "internet gateway"}]}),
        CallToolResult(content=[TextContent(type="text", text=f"AWS Documentation from {url}:\n\n{body}")]),
    ])

    result = asyncio.run(AwsDocumentation({})._read_topic(session, topic, ()))

    assert result is not None
    assert result["title"] == expected
    assert result["source_url"] == url
