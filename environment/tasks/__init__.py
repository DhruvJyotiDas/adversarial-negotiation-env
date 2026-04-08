from environment.tasks.task1_resource import ResourceAllocationTask
from environment.tasks.task2_consensus import ByzantineConsensusTask
from environment.tasks.task3_negotiate import AdversarialNegotiationTask

TASK_REGISTRY = {
    "resource_allocation": ResourceAllocationTask,
    "byzantine_consensus": ByzantineConsensusTask,
    "adversarial_negotiation": AdversarialNegotiationTask,
}

__all__ = [
    "ResourceAllocationTask",
    "ByzantineConsensusTask",
    "AdversarialNegotiationTask",
    "TASK_REGISTRY",
]
