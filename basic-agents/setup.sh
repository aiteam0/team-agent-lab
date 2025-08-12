#!/bin/bash

# Setup script for basic-agents
echo "🚀 Setting up Multi-LLM Agents with Tavily Search"
echo "================================================"

# Check for uv
if ! command -v uv &> /dev/null; then
    echo "❌ uv is not installed. Please install it first:"
    echo "   curl -LsSf https://astral.sh/uv/install.sh | sh"
    exit 1
fi

# Check for .env file
if [ ! -f .env ]; then
    echo "📝 Creating .env file from template..."
    cp .env.example .env
    echo "⚠️  Please edit .env file with your API keys before running agents"
else
    echo "✅ .env file found"
fi

# Install dependencies for both agents
echo ""
echo "📦 Installing LangGraph agent dependencies..."
cd langgraph_agent
uv sync
cd ..

echo ""
echo "📦 Installing LangServe agent dependencies..."
cd langserve_agent
uv sync
cd ..

echo ""
echo "✅ Setup complete!"
echo ""
echo "Next steps:"
echo "1. Edit .env file with your API keys (if not already done)"
echo "2. Run LangGraph agent: cd langgraph_agent && uv run python graph.py"
echo "3. Run LangServe agent: cd langserve_agent && uv run python server.py"
echo ""
echo "For more information, see README.md"