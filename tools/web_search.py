"""
tools/web_search.py
Responsibility: Perform web searches via Tavily for real-time insurance information.
Functions only — each call is a stateless API request.
"""

import os
from typing import List, Dict, Any, Optional
from loguru import logger

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")


def search_web(
    query: str,
    max_results: int = 5,
    search_depth: str = "basic",
    include_domains: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """
    Search the web using Tavily and return a list of result dicts.
    Each result contains: title, url, content, score.
    Falls back to empty list if no API key is set.
    """
    from typing import Optional  # noqa — re-import inside function for clarity

    if not TAVILY_API_KEY:
        logger.warning("TAVILY_API_KEY not set — web search disabled. Returning [].")
        return []

    try:
        from tavily import TavilyClient

        client = TavilyClient(api_key=TAVILY_API_KEY)
        response = client.search(
            query=query,
            max_results=max_results,
            search_depth=search_depth,
            include_domains=include_domains or [],
        )
        results = response.get("results", [])
        logger.info(f"Tavily returned {len(results)} results for: '{query[:60]}…'")
        return [
            {
                "title": r.get("title", ""),
                "url": r.get("url", ""),
                "content": r.get("content", ""),
                "score": r.get("score", 0.0),
            }
            for r in results
        ]
    except Exception as exc:
        logger.error(f"Web search failed: {exc}")
        return []


def format_search_results(results: List[Dict[str, Any]]) -> str:
    """
    Format Tavily search results into a readable context string
    that can be passed directly to the LLM.
    """
    if not results:
        return "No web search results available."

    lines = []
    for i, r in enumerate(results, 1):
        lines.append(f"[{i}] {r['title']}")
        lines.append(f"    URL: {r['url']}")
        lines.append(f"    {r['content'][:400]}")
        lines.append("")

    return "\n".join(lines)
