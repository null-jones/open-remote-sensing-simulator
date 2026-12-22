"""Recipes: plain functions that write ordinary scene documents from a few numbers (ADR-0002)."""

from orss.scene.recipes._parking import CarParkParams
from orss.scene.recipes.car_park import car_park
from orss.scene.recipes.lawn import LawnParams, lawn

__all__ = ["CarParkParams", "LawnParams", "car_park", "lawn"]
