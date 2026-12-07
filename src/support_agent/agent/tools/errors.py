"""Errors internal to the tools package.

`ToolRefusal` is how a tool says "no" for a business reason. The gateway turns it
into a `denied` observation. It is never an HTTP error; `core.errors.AppError` is
for the HTTP layer and is not used here.
"""


class ToolRefusal(Exception):
    """Raised inside a tool (or its precheck) to deny the call with a safe message."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


class ToolContractError(Exception):
    """A Tool subclass violates the safety contract. Raised at registration time."""
