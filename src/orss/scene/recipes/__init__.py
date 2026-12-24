"""Recipes: plain functions that write ordinary scene documents from a few numbers (ADR-0002)."""

from orss.scene.recipes._parking import CarParkParams
from orss.scene.recipes._place import NO_LIBRARY
from orss.scene.recipes.car_park import car_park
from orss.scene.recipes.lawn import LawnParams, lawn
from orss.scene.recipes.pool import PoolParams, pool
from orss.scene.recipes.terminal import ContainerTerminalParams, container_terminal

__all__ = [
    "NO_LIBRARY",
    "CarParkParams",
    "ContainerTerminalParams",
    "LawnParams",
    "PoolParams",
    "car_park",
    "container_terminal",
    "lawn",
    "pool",
]
