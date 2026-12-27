"""The two error codes used by the private release receipt store."""
CATALOG = frozenset(("unsafe_path", "contract_violation"))


class ContractError(ValueError):
    def __init__(self, message, code="contract_violation"):
        if code not in CATALOG:
            raise RuntimeError("unregistered public error code")
        self.code = code
        super().__init__(message)
