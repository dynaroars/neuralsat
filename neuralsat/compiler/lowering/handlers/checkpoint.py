from beartype import beartype
from ..network import source_graph
from ....language.models.network import Network
from ....model.checkpoint import Checkpoint
from ....model.graph import LoadedModel
from ....settings import Settings


@source_graph.register(Checkpoint)
@beartype
def checkpoint(source: Checkpoint, network: Network, settings: Settings) -> LoadedModel:
    # Load checkpoint-backed model structure through the shared network-source registry.
    return source_graph(source.model, network, settings)
