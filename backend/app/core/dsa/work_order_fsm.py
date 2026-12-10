from typing import Final


class InvalidStateTransitionError(ValueError):
    """Raised when an operation violates the WorkOrder Finite State Machine."""


class WorkOrderFSM:
    """
    Strict Directed Finite State Machine for Dispatch Work Orders.
    Ensures offline-first mobile sync retries or out-of-order requests
    cannot corrupt lifecycle invariants.
    """

    ALLOWED_TRANSITIONS: Final[dict[str, set[str]]] = {
        "OPEN": {"DISPATCHED", "IN_PROGRESS", "CANCELLED"},
        "DISPATCHED": {"IN_PROGRESS", "VERIFIED_CLOSED", "FALSE_ALARM_CLOSED", "CANCELLED"},
        "IN_PROGRESS": {"VERIFIED_CLOSED", "FALSE_ALARM_CLOSED", "CANCELLED"},
        "VERIFIED_CLOSED": set(),       # Terminal state
        "FALSE_ALARM_CLOSED": set(),    # Terminal state
        "CANCELLED": set(),             # Terminal state
    }

    TERMINAL_STATES: Final[set[str]] = {"VERIFIED_CLOSED", "FALSE_ALARM_CLOSED", "CANCELLED"}

    @classmethod
    def validate_transition(
        cls,
        current_status: str,
        target_status: str,
        *,
        assigned_crew_id: object | None = None,
        field_outcome: str | None = None,
    ) -> None:
        if current_status == target_status:
            return  # Idempotent re-application

        allowed = cls.ALLOWED_TRANSITIONS.get(current_status)
        if allowed is None:
            raise InvalidStateTransitionError(f"Unknown current status: {current_status}")
        if target_status not in allowed:
            raise InvalidStateTransitionError(
                f"Illegal work order transition: {current_status} -> {target_status}"
            )
        if target_status == "DISPATCHED" and assigned_crew_id is None:
            raise InvalidStateTransitionError("Cannot transition to DISPATCHED without assigned_crew_id")
        if target_status in {"VERIFIED_CLOSED", "FALSE_ALARM_CLOSED"} and not field_outcome:
            raise InvalidStateTransitionError("Closing a work order requires field_outcome ground truth")

    @classmethod
    def target_status_from_outcome(cls, field_outcome: str) -> str:
        if field_outcome == "FALSE_ALARM":
            return "FALSE_ALARM_CLOSED"
        return "VERIFIED_CLOSED"
