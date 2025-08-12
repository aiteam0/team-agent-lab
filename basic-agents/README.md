# Multi-LLM Agents with Tavily Search

Two production-ready AI agents with multi-LLM support (OpenAI, Azure OpenAI, Anthropic) and Tavily web search capabilities.

## 🎯 Overview

This project provides two independent agent implementations:
1. **LangGraph Agent** - For LangGraph Platform deployment
2. **LangServe Agent** - FastAPI-based REST API server

Both agents support:
- ✅ Multiple LLM providers (OpenAI, Azure OpenAI, Anthropic)
- ✅ Tavily AI-optimized web search
- ✅ Environment variable configuration
- ✅ Streaming responses
- ✅ Production-ready error handling

## 📁 Project Structure

```
basic-agents/
├── langgraph_agent/          # LangGraph Platform agent
│   ├── graph.py              # Main agent implementation
│   ├── tools.py              # Tavily search tool
│   ├── langgraph.json        # Deployment configuration
│   └── pyproject.toml        # Dependencies
│
├── langserve_agent/          # LangServe FastAPI agent
│   ├── server.py             # FastAPI server
│   ├── tools.py              # Tavily search tool
│   └── pyproject.toml        # Dependencies
│
├── .env.example              # Environment variables template
└── README.md                 # This file
```

## 🚀 Quick Start

### Prerequisites

- Python 3.12+
- [uv](https://github.com/astral-sh/uv) package manager
- API keys for your chosen LLM provider
- Tavily API key for web search

### 1. Clone and Setup

```bash
# Clone the repository
git clone <your-repo>
cd basic-agents

# Copy environment template
cp .env.example .env

# Edit .env with your API keys
nano .env  # or use your preferred editor
```

### 2. Configure Environment Variables

Edit `.env` file with your credentials:

```bash
# Choose your LLM provider: openai, azure, anthropic
LLM_PROVIDER=openai

# OpenAI Configuration
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4

# OR Azure OpenAI Configuration
AZURE_OPENAI_API_KEY=...
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com
AZURE_OPENAI_DEPLOYMENT=gpt-4

# OR Anthropic Configuration
ANTHROPIC_API_KEY=sk-ant-...
ANTHROPIC_MODEL=claude-3-opus-20240229

# Tavily Search (Required)
TAVILY_API_KEY=tvly-...
```

## 🎮 Running the Agents

### LangGraph Agent

```bash
cd langgraph_agent

# Install dependencies
uv sync

# Test locally
uv run python graph.py

# Run development server
uv run langgraph dev

# Deploy to LangGraph Platform
langgraph deploy --config langgraph.json
```

### LangServe Agent

```bash
cd langserve_agent

# Install dependencies
uv sync

# Run the server
uv run python server.py

# Server will be available at:
# - API: http://localhost:8000
# - Docs: http://localhost:8000/docs
# - Playground: http://localhost:8000/agent/playground
```

## 🔧 Configuration Guide

### LLM Provider Selection

The agents support three LLM providers. Set `LLM_PROVIDER` in your `.env`:

#### OpenAI
```bash
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4  # or gpt-3.5-turbo, gpt-4-turbo-preview
```

#### Azure OpenAI
```bash
LLM_PROVIDER=azure
AZURE_OPENAI_API_KEY=...
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com
AZURE_OPENAI_DEPLOYMENT=your-deployment-name
AZURE_OPENAI_API_VERSION=2024-02-01
```

#### Anthropic
```bash
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=sk-ant-...
ANTHROPIC_MODEL=claude-3-opus-20240229  # or claude-3-sonnet-20240229
```

### Tavily Search Configuration

```bash
TAVILY_API_KEY=tvly-...          # Required
TAVILY_SEARCH_DEPTH=advanced     # 'basic' or 'advanced'
TAVILY_MAX_RESULTS=5              # Number of search results
TAVILY_OUTPUT_FORMAT=markdown    # 'markdown' or 'json'
```

### Agent Behavior

```bash
# LLM behavior
LLM_TEMPERATURE=0.7               # 0.0 (deterministic) to 1.0 (creative)
LLM_MAX_TOKENS=2000               # Maximum response length
LLM_STREAMING=true                # Enable streaming responses

# System prompt
AGENT_SYSTEM_PROMPT="You are a helpful AI assistant..."
```

### Server Configuration (LangServe only)

```bash
SERVER_HOST=0.0.0.0
SERVER_PORT=8000
SERVER_RELOAD=true                # Auto-reload on code changes
CORS_ORIGINS=*                    # Comma-separated list
LOG_LEVEL=INFO                    # DEBUG, INFO, WARNING, ERROR
```

## 📝 API Usage Examples

### LangServe REST API

#### Using curl
```bash
# Test endpoint
curl -X POST http://localhost:8000/test \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the latest AI developments?"}'

# Main agent endpoint
curl -X POST http://localhost:8000/agent/invoke \
  -H "Content-Type: application/json" \
  -d '{
    "input": {
      "messages": [
        {"role": "user", "content": "Search for Python best practices 2024"}
      ]
    }
  }'
```

#### Using Python
```python
import requests

# Using the test endpoint
response = requests.post(
    "http://localhost:8000/test",
    json={"query": "What is LangGraph?"}
)
print(response.json())

# Using LangServe client
from langserve import RemoteRunnable

agent = RemoteRunnable("http://localhost:8000/agent")
result = agent.invoke({
    "messages": [
        {"role": "user", "content": "Find information about AI safety"}
    ]
})
print(result["messages"][-1].content)
```

### LangGraph API

```python
# After deployment to LangGraph Platform
from langgraph_sdk import get_client

client = get_client(url="your-deployment-url")
assistant_id = "agent"

# Create a thread
thread = await client.threads.create()

# Send a message
await client.runs.create(
    thread_id=thread["thread_id"],
    assistant_id=assistant_id,
    input={"messages": [{"role": "user", "content": "Search for latest AI news"}]}
)
```

## 🧪 Testing

### Test All LLM Providers

```bash
# Test with OpenAI
cd langgraph_agent
LLM_PROVIDER=openai uv run python graph.py

# Test with Azure OpenAI
LLM_PROVIDER=azure uv run python graph.py

# Test with Anthropic
LLM_PROVIDER=anthropic uv run python graph.py
```

### Test LangServe Endpoints

```bash
# Health check
curl http://localhost:8000/health

# Configuration check
curl http://localhost:8000/config

# Quick test
curl -X POST http://localhost:8000/test
```

## 🐳 Docker Deployment

### LangGraph Agent

Create `langgraph_agent/Dockerfile`:
```dockerfile
FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml .
RUN pip install uv && uv sync
COPY . .
CMD ["uv", "run", "langgraph", "dev"]
```

### LangServe Agent

Create `langserve_agent/Dockerfile`:
```dockerfile
FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml .
RUN pip install uv && uv sync
COPY . .
CMD ["uv", "run", "python", "server.py"]
```

Build and run:
```bash
# Build
docker build -t langserve-agent ./langserve_agent

# Run
docker run --env-file .env -p 8000:8000 langserve-agent
```

## 🔍 Troubleshooting

### Common Issues

1. **"API key not found"**
   - Ensure your `.env` file is in the correct location
   - Check that API keys are properly set
   - Verify environment variables are loaded

2. **"Unsupported LLM provider"**
   - Check `LLM_PROVIDER` is set to `openai`, `azure`, or `anthropic`
   - Ensure provider-specific variables are configured

3. **Tavily search not working**
   - Verify `TAVILY_API_KEY` is valid
   - Check network connectivity
   - Ensure search depth and max results are properly set

4. **Server not starting**
   - Check port availability (default 8000)
   - Verify all dependencies are installed (`uv sync`)
   - Check logs for detailed error messages

### Debug Mode

Enable detailed logging:
```bash
LOG_LEVEL=DEBUG uv run python server.py
```

## 📊 Performance Tips

1. **Use streaming** for better user experience:
   ```bash
   LLM_STREAMING=true
   ```

2. **Adjust temperature** based on use case:
   - `0.0-0.3`: Factual, deterministic responses
   - `0.4-0.7`: Balanced creativity (default)
   - `0.8-1.0`: Creative, varied responses

3. **Optimize search results**:
   - Use `basic` search depth for faster responses
   - Limit max results for quicker processing

4. **Cache considerations**:
   - Results are not cached by default
   - Implement caching layer if needed for production

## 🛡️ Security Best Practices

1. **Never commit `.env` files** to version control
2. **Use environment-specific configurations** for production
3. **Implement rate limiting** for production deployments
4. **Use HTTPS** in production environments
5. **Restrict CORS origins** to specific domains
6. **Rotate API keys** regularly
7. **Monitor usage** and set up alerts for anomalies

## 📚 Additional Resources

- [LangGraph Documentation](https://langchain-ai.github.io/langgraph/)
- [LangServe Documentation](https://github.com/langchain-ai/langserve)
- [Tavily API Documentation](https://docs.tavily.com/)
- [OpenAI API Reference](https://platform.openai.com/docs)
- [Anthropic API Reference](https://docs.anthropic.com/)
- [Azure OpenAI Documentation](https://learn.microsoft.com/azure/ai-services/openai/)

## 📄 License

MIT License - See LICENSE file for details

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

---

Built with ❤️ using LangGraph, LangServe, and Tavily