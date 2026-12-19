"""Expected failures. Messages are shown to the user, so they must not contain secrets."""


class SkyPulseError(Exception):
    """Base class for failures that end a run cleanly."""


class EmergencyStopError(SkyPulseError):
    pass


class StageTimeoutError(SkyPulseError):
    pass


class ProviderError(SkyPulseError):
    """A screen or desktop provider could not do its job."""


class ModelError(SkyPulseError):
    """The model request failed."""

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable  # A temporary problem, so asking again may work.


class InvalidResponseError(SkyPulseError):
    """The model answered, but not with one valid action."""


class SupersededError(SkyPulseError):
    """The user replaced or cancelled the instruction."""


class PolicyError(SkyPulseError):
    """A safety rule blocked the run."""
