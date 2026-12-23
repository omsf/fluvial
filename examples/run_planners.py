import logging
import tomllib
from pathlib import Path

from fluvial.core.assembly.planner import Planner
from fluvial.core.loader import _build_plugin
from fluvial.core.structure import StructureSeries

logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger("FLV-RUN-PLANNER")

TOML_CONFIG = Path(__file__).parents[1] / "config.toml"

if __name__ == "__main__":

    if not TOML_CONFIG.exists():
        raise FileNotFoundError(f"Could not find {TOML_CONFIG}")
    config = tomllib.loads(TOML_CONFIG.read_text())

    # use the plugin builder machinery to simplify planner creation
    planner: Planner = _build_plugin(config["assembly"]["planning"])
    logger.info("Created plugin instance, %s", planner)

    post_transformation_structures: StructureSeries = StructureSeries.from_json(
        Path("post_transformation_structures.json")
    )

    logger.info(
        "Read post-transformation structures from disk: %d structures found", len(post_transformation_structures)
    )

    network = planner.map(post_transformation_structures)
    network.to_json("network.json")
