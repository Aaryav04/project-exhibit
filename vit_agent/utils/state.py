
"""State management for the retrieval graph.

This module defines the state structures used in the retrieval graph. It includes
definitions for agent state, input state, and router classification schema.
"""

from dataclasses import dataclass, field
from typing import Annotated, Literal

from langchain_core.documents import Document
from langchain_core.messages import AnyMessage
from langgraph.graph import add_messages


# InputState is a restricted version of the State that is used to
# define a narrower interface to the outside world vs. what is maintained
# internally.
@dataclass(kw_only=True)
class InputState:
    """Represents the input state for the agent."""
    messages: Annotated[list[AnyMessage], add_messages]

# This is the primary state of your agent, where you can store any information
@dataclass(kw_only=True)
class AgentState(InputState):
    """State of the retrieval graph / agent."""
    steps: list[str] = field(default_factory=list)
    documents: list[Document] = field(default_factory=list)
    answer: str = ""
