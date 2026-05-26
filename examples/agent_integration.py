"""Agent integration example — using CogMem with a custom agent."""

from cogmem import CogMem, MemoryType


class SimpleAgent:
    """Example agent with CogMem cognitive memory."""

    def __init__(self, name: str = "Assistant") -> None:
        self.name = name
        self.memory = CogMem(storage_path=f"~/.cogmem/agents/{name}")

    def process_message(self, user_input: str) -> str:
        """Process a user message with memory-augmented context."""
        # 1. Recall relevant context
        context = self._get_relevant_context(user_input)

        # 2. Extract and encode new information from user input
        self._extract_and_encode(user_input)

        # 3. Generate response (simplified — in production, use LLM)
        response = self._generate_response(user_input, context)

        # 4. Periodic maintenance
        self._maybe_maintain()

        return response

    def _get_relevant_context(self, query: str) -> str:
        """Retrieve relevant memories for context."""
        results = self.memory.recall(query, top_k=3)
        if not results:
            return ""

        lines = []
        for r in results:
            confidence_tag = "high" if r.confidence > 0.7 else "low"
            stale_tag = " (outdated)" if r.is_stale else ""
            lines.append(f"- [{confidence_tag}]{stale_tag} {r.memory.content}")

        return "\n".join(lines)

    def _extract_and_encode(self, user_input: str) -> None:
        """Extract factual claims from user input and encode them.

        In production, this would use an LLM to extract claims.
        This simplified version encodes the full input.
        """
        # Heuristic: if the input contains preference or fact indicators, encode it
        encode_triggers = [
            "i prefer", "i like", "i use", "we use", "my project",
            "always", "never", "the project is", "we switched to",
        ]
        if any(trigger in user_input.lower() for trigger in encode_triggers):
            self.memory.encode(user_input)

    def _generate_response(self, user_input: str, context: str) -> str:
        """Generate response using recalled context."""
        if context:
            return f"Based on what I remember:\n{context}\n\nHow can I help further?"
        return f"I don't have relevant context for that yet. Can you tell me more?"

    def _maybe_maintain(self) -> None:
        """Periodically run memory maintenance."""
        # In production, this runs on a schedule, not every message
        # For demo purposes, we skip auto-maintenance
        pass

    def daily_maintenance(self) -> None:
        """Run daily memory maintenance tasks."""
        self.memory.consolidate()
        self.memory.forget()
        report = self.memory.reflect()

        if report.recommendations:
            print(f"[{self.name}] Memory maintenance recommendations:")
            for rec in report.recommendations:
                print(f"  - {rec}")


# ── Usage Example ──────────────────────────────────────────

if __name__ == "__main__":
    agent = SimpleAgent("DevAssistant")

    # First conversation
    print(agent.process_message("My project uses Python with FastAPI"))
    print(agent.process_message("We use PostgreSQL for the database"))
    print(agent.process_message("I prefer concise code without too many comments"))

    # Later conversation — agent remembers
    print(agent.process_message("What database should I use for the new microservice?"))

    # Contradiction — agent detects and resolves
    print(agent.process_message("We switched to MySQL from PostgreSQL"))

    # Daily maintenance
    agent.daily_maintenance()
