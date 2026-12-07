
"""Demonstrated Pydantic validation for structured support ticket records."""

from typing import Literal, Optional

from pydantic import BaseModel, Field, ValidationError


class TicketRecord(BaseModel):
    """Validated structure for an extracted support ticket."""

    subscriber_id: Optional[str] = None
    category: Literal[
        "billing",
        "signal",
        "plan_change",
        "cancellation",
        "other",
    ]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def demonstrate_validation():
    """Show successful type conversion and two validation failures."""

    print("=" * 65)
    print("PYDANTIC TICKET RECORD VALIDATION")
    print("=" * 65)

    # Test 1: Pydantic converts the string "3" into integer 3.
    print("\nTEST 1: STRING TO INTEGER CONVERSION")

    record = TicketRecord(
        subscriber_id="TP01253",
        category="billing",
        urgency="3",
        wants_refund=True,
    )

    print("Input urgency:", "3")
    print("Output urgency:", record.urgency)
    print("Output urgency type:", type(record.urgency).__name__)

    # Test 2: Urgency must be between 1 and 5.
    print("\nTEST 2: INVALID URGENCY")

    try:
        TicketRecord(
            subscriber_id="TP01253",
            category="billing",
            urgency=9,
            wants_refund=True,
        )
    except ValidationError as error:
        for issue in error.errors():
            print("Field:", issue["loc"][0])
            print("Error type:", issue["type"])
            print("Message:", issue["msg"])

    # Test 3: Category must be one of the five permitted values.
    print("\nTEST 3: INVALID CATEGORY")

    try:
        TicketRecord(
            subscriber_id="TP01253",
            category="refund",
            urgency=3,
            wants_refund=True,
        )
    except ValidationError as error:
        for issue in error.errors():
            print("Field:", issue["loc"][0])
            print("Error type:", issue["type"])
            print("Message:", issue["msg"])


if __name__ == "__main__":
    demonstrate_validation()
