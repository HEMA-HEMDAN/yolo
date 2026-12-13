"""First-person procedural house experiment."""

from .tracking import AsyncHandTracker


def create_virtual_house():
    from .house import VirtualHouse

    return VirtualHouse()


def __getattr__(name: str):
    if name == "VirtualHouse":
        from .house import VirtualHouse

        return VirtualHouse
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["AsyncHandTracker", "VirtualHouse", "create_virtual_house"]
