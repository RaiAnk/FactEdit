"""factedit - put facts into a language model by editing its weights. See ../README.md."""

from .editor import add_cells, edit_one_by_one, write_batch
from .facts import Fact, load_facts
from .model import Model
from .patch import Patch

__all__ = ["Model", "Fact", "load_facts", "Patch", "edit_one_by_one", "write_batch", "add_cells"]
