"""Built-in 100% synthetic demos for OntoFly."""

from .ecommerce_demo import get_ecommerce_demo
from .expense_demo import get_expense_demo
from .workorder_demo import get_workorder_demo

__all__ = ["get_ecommerce_demo", "get_expense_demo", "get_workorder_demo"]
