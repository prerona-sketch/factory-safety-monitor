"""LangGraph human review: the graph pauses until a person decides."""
from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt


class State(TypedDict):
    incident_id: int
    status: str


def human_review(state: State):
    decision = interrupt({"incident_id": state["incident_id"]})
    if decision not in ("approved", "rejected"):
        raise ValueError("decision must be approved or rejected")
    return {"status": decision}


builder = StateGraph(State)
builder.add_node("human_review", human_review)
builder.add_edge(START, "human_review")
builder.add_edge("human_review", END)
graph = builder.compile(checkpointer=InMemorySaver())


def review(incident_id, decision):
    config = {"configurable": {"thread_id": str(incident_id)}}
    graph.invoke({"incident_id": int(incident_id), "status": "pending"}, config)
    return graph.invoke(Command(resume=decision), config)["status"]
