"""Offline tests. Silence the ResourceWarning from deliberately-unclosed fake responses."""
import warnings

warnings.filterwarnings("ignore", category=ResourceWarning)
