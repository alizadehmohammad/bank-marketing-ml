"""Custom exception hierarchy."""


class BankMLError(Exception):
    """Base class for all errors raised by this package."""


class ConfigurationError(BankMLError):
    """Invalid or missing configuration."""


class DataValidationError(BankMLError):
    """Input data violates the expected schema."""


class ModelNotFoundError(BankMLError):
    """No trained model artifact could be loaded."""


class DataIngestionError(BankMLError):
    """The dataset could not be downloaded, verified, extracted or read."""
