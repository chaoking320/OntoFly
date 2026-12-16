"""Pluggable Service Provider Interfaces (5 SPI Ports) for OntoFly."""

from .interfaces import LLMPort, LockPort, ParserPort, SearchPort, StoragePort

__all__ = [
    "LLMPort",
    "LockPort",
    "ParserPort",
    "SearchPort",
    "StoragePort",
]
