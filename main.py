"""Adaptive, evidence-first person briefs for inbound marketing teams."""

import os

from agentfield import Agent, AIConfig

from reasoners import entry_router, identity_router, synthesis_router, themes_router

app = Agent(
    node_id=os.getenv("AGENT_NODE_ID", "person-to-brief-af"),
    agentfield_server=os.getenv("AGENTFIELD_SERVER", "http://localhost:8080"),
    callback_url=os.getenv("AGENT_CALLBACK_URL"),
    version="0.1.0",
    ai_config=AIConfig(
        # LiteLLM auto-detects provider from the model string.
        # Override per-request by passing model="..." to your entry reasoner.
        model=os.getenv("AI_MODEL", "openrouter/minimax/minimax-m2.7"),
    ),
    dev_mode=True,
)

app.include_router(identity_router)
app.include_router(themes_router)
app.include_router(synthesis_router)
app.include_router(entry_router)

if __name__ == "__main__":
    # auto_port=False keeps the port deterministic so the README curl works.
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "8001")), auto_port=False)
