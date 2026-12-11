import logging
from abc import ABC, abstractmethod

from fluvial.core.configuration import ConfigBase
from fluvial.core.interface import Module
from fluvial.core.structure import StructureSeries

logger = logging.getLogger(__name__)


class ManipulationConfigBase(ConfigBase): ...


class Manipulator(Module, ABC):

    @abstractmethod
    def _manipulate(self, structures: StructureSeries) -> StructureSeries:
        raise NotImplementedError

    def manipulate(self, structures: StructureSeries) -> StructureSeries:
        if len(structures) == 0:
            logger.error("%s received an empty list of structures", self.__class__.__name__)
            raise ValueError("no structures provided to manipulator")
        logger.info("manipulating structures using %s", self.__class__.__name__)
        return self._manipulate(structures)
