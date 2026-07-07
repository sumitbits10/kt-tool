"""Sample Python module for testing."""

from dataclasses import dataclass


@dataclass
class Item:
    """Represents an inventory item."""

    name: str
    quantity: int
    price: float

    def total_value(self) -> float:
        return self.quantity * self.price


def calculate_discount(price: float, percent: float) -> float:
    """Apply a percentage discount to a price."""
    if percent < 0 or percent > 100:
        raise ValueError("Discount percent must be between 0 and 100")
    return price * (1 - percent / 100)


def format_currency(amount: float) -> str:
    """Format a float as a currency string."""
    return f"${amount:,.2f}"
