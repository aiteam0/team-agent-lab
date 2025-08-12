"""
Tavily web search tool - LangServe agent용
독립적인 구현으로 외부 의존성 없음 (LangGraph와 동일하지만 독립 유지)
"""
import os
import json
from typing import Optional
from langchain_core.tools import tool
from tavily import TavilyClient
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

@tool
def tavily_search(
    query: str,
    max_results: Optional[int] = None,
    search_depth: Optional[str] = None
) -> str:
    """
    Search the web using Tavily AI-optimized search.
    
    Args:
        query: Search query string
        max_results: Maximum number of results (default from env)
        search_depth: 'basic' or 'advanced' (default from env)
    
    Returns:
        Formatted search results
    """
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        return "Error: TAVILY_API_KEY not configured. Please set it in your .env file."
    
    # Get defaults from environment variables
    max_results = max_results or int(os.getenv("TAVILY_MAX_RESULTS", "5"))
    search_depth = search_depth or os.getenv("TAVILY_SEARCH_DEPTH", "advanced")
    
    try:
        client = TavilyClient(api_key=api_key)
        
        # Execute search
        response = client.search(
            query=query,
            search_depth=search_depth,
            max_results=max_results,
            include_answer=True,
            include_raw_content=False,
            include_images=False
        )
        
        # Format results based on environment setting
        output_format = os.getenv("TAVILY_OUTPUT_FORMAT", "markdown")
        
        if output_format == "json":
            return json.dumps(response, indent=2, ensure_ascii=False)
        
        # Markdown format (default)
        results = []
        
        # Add AI-generated answer if available
        if response.get("answer"):
            results.append(f"## 📊 AI Summary\n\n{response['answer']}\n")
        
        # Add search results
        if response.get("results"):
            results.append("## 🔍 Search Results")
            for idx, result in enumerate(response.get("results", []), 1):
                title = result.get("title", "No title")
                content = result.get("content", "No content available")
                url = result.get("url", "")
                score = result.get("score", 0.0)
                
                # Truncate content if too long
                if len(content) > 300:
                    content = content[:300] + "..."
                
                results.append(
                    f"\n### {idx}. {title}\n"
                    f"**Relevance Score**: {score:.2f}\n\n"
                    f"{content}\n\n"
                    f"🔗 [Read more]({url})"
                )
        
        if not results:
            return f"No results found for: {query}"
        
        return "\n".join(results)
        
    except Exception as e:
        return f"Search error: {str(e)}. Please check your API key and network connection."