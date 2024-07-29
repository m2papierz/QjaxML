"""
Module providing utilities for logging.
"""
import os
import logging

from termcolor import colored


class Logger:
    """
    Simple console logger for QIML models training.
    """
    def __init__(self, name: str = "runtime"):
        self.console_logger = logging.getLogger(f"{name}")
        self.file_logger = logging.getLogger(f"_{name}")

        self._console_formatter = logging.Formatter(
            "[%(asctime)s - %(name)s - %(levelname)s] %(message)s",
            datefmt="%H:%M:%S")
        self._file_formatter = logging.Formatter(
            "[%(asctime)s - %(name)s - %(levelname)s] %(message)s",
            datefmt="%H:%M:%S")

        self._setup_console_logger()
        self._setup_file_logger()

        self._log_to_file = False

    def _setup_console_logger(self):
        self.console_logger.handlers.clear()
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(self._console_formatter)
        stream_handler.setLevel(logging.INFO)
        self.console_logger.addHandler(stream_handler)
        self.console_logger.setLevel(logging.DEBUG)
        self.console_logger.propagate = False

    def _setup_file_logger(self):
        self.file_logger.handlers.clear()
        self.file_logger.setLevel(logging.DEBUG)
        self.file_logger.propagate = False

    def file_logging(self, file_name: str = "runtime.log"):
        """
        Enable logging to a file.

        Parameters
        ----------
        file_name : str, optional
            Name of the log file, default is "runtime.log".
        """
        self._log_to_file = True

        if os.path.exists(file_name):
            try:
                os.remove(file_name)
            except FileNotFoundError:
                pass

        file_handler = logging.FileHandler(file_name)
        file_handler.setFormatter(self._file_formatter)
        file_handler.setLevel(logging.DEBUG)
        self.file_logger.addHandler(file_handler)

    def log(self, message: str):
        """Log a message."""
        self.console_logger.info(message)
        self.file_logger.info(message)

    def info(self, message: str):
        """Log an informational message."""
        self._log_with_color(message, "INFO", "light_blue")

    def success(self, message: str):
        """Log a success message."""
        self._log_with_color(message, "INFO", "light_green")

    def warning(self, message: str):
        """Log a warning message."""
        self._log_with_color(message, "WARNING", "light_yellow")

    def error(self, message: str):
        """Log an error message"""
        self._log_with_color(message, "ERROR", "light_red")

    def _log_with_color(self, message: str, level: str, color: str):
        """
        Log a message with optional color.

        Parameters
        ----------
        message : str
            The message to log.
        level : str
            The log level (INFO, WARNING, ERROR).
        color : str
            The color to use for the message.
        """
        colored_message = colored(message, color)
        if level == "INFO":
            self.console_logger.info(colored_message)
            if self._log_to_file:
                self.file_logger.info(message)
        elif level == "WARNING":
            self.console_logger.warning(colored_message)
            if self._log_to_file:
                self.file_logger.warning(message)
        elif level == "ERROR":
            self.console_logger.error(colored_message)
            if self._log_to_file:
                self.file_logger.warning(message)
