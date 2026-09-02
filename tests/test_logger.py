import logging
import os
from lumipet.utils.logger import LOGGER, set_logging

def test_logger_instance():
    assert isinstance(LOGGER, logging.Logger)
    assert LOGGER.name == "lumipet-reid"

def test_set_logging_levels():
    set_logging(verbose="DEBUG")
    assert LOGGER.level == logging.DEBUG
    
    set_logging(verbose="INFO")
    assert LOGGER.level == logging.INFO
    
    set_logging(verbose="WARNING")
    assert LOGGER.level == logging.WARNING
    
    set_logging(verbose=True)
    assert LOGGER.level == logging.INFO
    
    set_logging(verbose=False)
    assert LOGGER.level == logging.WARNING

def test_set_logging_file_handler(tmp_path):
    log_file = tmp_path / "test.log"
    set_logging(verbose="INFO", log_file=str(log_file))
    LOGGER.info("Test log line")
    
    assert log_file.exists()
    content = log_file.read_text()
    assert "Test log line" in content
