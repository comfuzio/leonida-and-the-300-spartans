from types import SimpleNamespace as NS

from agent_base import provider_label
from test_agent_targets import decision, feed, make_agent


def test_labels_name_the_provider():
    assert provider_label(NS()) == "Claude"  # ClaudeBrain has no provider attribute
    assert provider_label(NS(provider="openai")) == "OpenAI"
    assert provider_label(NS(provider="ollama")) == "Ollama"
    assert provider_label(NS(provider="something-new")) == "AI"


def test_agent_log_uses_the_answering_provider(tmp_path):
    a, logs, *_ = make_agent(tmp_path)
    a.brain.provider = "lmstudio"
    feed(a, decision(action="follow_gps"))
    assert any(m.startswith("[LM Studio]") for m in logs) and not any("[Claude" in m for m in logs)
